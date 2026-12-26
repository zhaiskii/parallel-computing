// PHYS 421 assignment 6: the diffusion problem of assignment 4 on one GPU.
// Build (your own GPU):         nvcc -O3 -arch=native diffusion.cu -o diffusion
// Build (Irgetas H100):         nvcc -O3 -arch=sm_90  diffusion.cu -o diffusion
// Add -fmad=false to either build for question 6.
// Run:   ./diffusion validate                       questions 4-7 (exact test, CPU comparison, equilibration)
//        ./diffusion bench <N> <naive|tiled> <bx> <by>   questions 9-12 (prints double and float timings)
//        ./diffusion info                           question 1 (GPU table)
//        ./diffusion checks <N>                     question 8 (cost of the conservation/convergence check)
//        ./diffusion copy <N>                       question 13 (host <-> device copy of one field)
//        ./diffusion floatmode                      question 12 (the exact mode test in float)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CE(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error \"%s\" at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int SB = 240;     // number of blocks of the statistics kernel (256 threads each)

// ---------------------------------------------------------------- provided: initial conditions and CPU reference
// The same definitions as in assignment 4, through global indices (i = row, j = column).
static void init(std::vector<double>& u, int N, bool mode) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            double v = 0.0;
            if (mode) v = 0.5 + 0.25 * (cos(2 * M_PI * i / N) + cos(2 * M_PI * j / N));
            else {
                if (i >= N / 8 && i < 3 * N / 8 && j >= N / 8 && j < 3 * N / 8) v = 1.0;
                if (i >= 5 * N / 8 && i < 7 * N / 8 && j >= 5 * N / 8 && j < 7 * N / 8) v = 0.5;
            }
            u[(size_t)i * N + j] = v;
        }
}

// One explicit step on the CPU. Keep the order of the additions in your kernels the same as here:
// up, down, left, right, then -4c.
static void cpu_step(const double* u, double* v, int N, double D) {
    for (int i = 0; i < N; ++i) {
        int im = i == 0 ? N - 1 : i - 1, ip = i == N - 1 ? 0 : i + 1;
        for (int j = 0; j < N; ++j) {
            int jm = j == 0 ? N - 1 : j - 1, jp = j == N - 1 ? 0 : j + 1;
            double c = u[i * N + j];
            v[i * N + j] = c + D * (u[im * N + j] + u[ip * N + j] + u[i * N + jm] + u[i * N + jp] - 4 * c);
        }
    }
}

// ---------------------------------------------------------------- kernels
// One thread per cell. u = old field, v = new field, both N x N, row-major, periodic.
// The literal 4 is an int, so for T = float the whole update stays in float (4.0 would promote it to double).
template <class T> __global__ void step_naive(const T* __restrict__ u, T* __restrict__ v, int N, T D) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;   // column: the threads of a warp read neighbouring addresses
    int i = blockIdx.y * blockDim.y + threadIdx.y;   // row
    if (i >= N || j >= N) return;                    // the grid covers a little more than N x N
    int im = i == 0 ? N - 1 : i - 1, ip = i == N - 1 ? 0 : i + 1;
    int jm = j == 0 ? N - 1 : j - 1, jp = j == N - 1 ? 0 : j + 1;
    T c = u[i * N + j];
    v[i * N + j] = c + D * (u[im * N + j] + u[ip * N + j] + u[i * N + jm] + u[i * N + jp] - 4 * c);
}

// The same update, but each block first copies its tile of (blockDim.y + 2) x (blockDim.x + 2) values,
// halo included, from global into shared memory, then computes from shared memory.
// The launch gives the size of the shared array in bytes (third launch parameter).
template <class T> __global__ void step_tiled(const T* __restrict__ u, T* __restrict__ v, int N, T D) {
    extern __shared__ unsigned char smem[];
    T* s = (T*)smem;
    const int W = blockDim.x + 2, H = blockDim.y + 2;                    // tile width and height, halo included
    const int i0 = (int)(blockIdx.y * blockDim.y) - 1;                   // global row and column of s[0]
    const int j0 = (int)(blockIdx.x * blockDim.x) - 1;
    // A strided loop over the tile works for any block size. With 32 x 8 threads and a 34 x 10 tile, rows 8-9 are
    // loaded by a second pass of thread rows 0-1 and columns 32-33 by thread columns 0-1. Threads outside the grid
    // load too, and all of them must reach __syncthreads(). Indices past the edge wrap around; the % is needed
    // only in the last block row and column (and handles N smaller than the block).
    for (int ti = threadIdx.y; ti < H; ti += blockDim.y) {
        int gi = i0 + ti;
        gi = gi < 0 ? gi + N : (gi >= N ? gi % N : gi);
        for (int tj = threadIdx.x; tj < W; tj += blockDim.x) {
            int gj = j0 + tj;
            gj = gj < 0 ? gj + N : (gj >= N ? gj % N : gj);
            s[ti * W + tj] = u[gi * N + gj];
        }
    }
    __syncthreads();
    int i = i0 + 1 + threadIdx.y, j = j0 + 1 + threadIdx.x;
    if (i >= N || j >= N) return;                                         // only after the barrier
    int k = (threadIdx.y + 1) * W + threadIdx.x + 1;                     // this cell in the tile
    T c = s[k];
    v[i * N + j] = c + D * (s[k - W] + s[k + W] + s[k - 1] + s[k + 1] - 4 * c);
}

// Each block writes the sum of its values and the largest |u - ubar| to bsum[blockIdx.x], bmax[blockIdx.x].
// Use a grid-stride loop over all n cells, then a tree in shared memory as in lecture 3. Accumulate in double.
// Assumes blockDim.x = 256 (a power of two), as launched by Sim::stats.
template <class T> __global__ void block_stats(const T* u, size_t n, double ubar, double* bsum, double* bmax) {
    __shared__ double ss[256], sm[256];
    double sum = 0, mx = 0;
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < n; k += (size_t)gridDim.x * blockDim.x) {
        double x = u[k];
        sum += x;
        mx = fmax(mx, fabs(x - ubar));
    }
    ss[threadIdx.x] = sum; sm[threadIdx.x] = mx;
    __syncthreads();
    for (unsigned h = blockDim.x / 2; h > 0; h /= 2) {                   // 128, 64, ..., 1
        if (threadIdx.x < h) {
            ss[threadIdx.x] += ss[threadIdx.x + h];
            sm[threadIdx.x] = fmax(sm[threadIdx.x], sm[threadIdx.x + h]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { bsum[blockIdx.x] = ss[0]; bmax[blockIdx.x] = sm[0]; }
}

// ---------------------------------------------------------------- provided: the driver
template <class T> struct Sim {
    int N; T D; T *a, *b; double *bs, *bm;
    Sim(int N_, double D_, const std::vector<double>& u0) : N(N_), D((T)D_) {
        size_t n = (size_t)N * N;
        CE(cudaMalloc(&a, n * sizeof(T))); CE(cudaMalloc(&b, n * sizeof(T)));
        CE(cudaMalloc(&bs, SB * sizeof(double))); CE(cudaMalloc(&bm, SB * sizeof(double)));
        std::vector<T> h(u0.begin(), u0.end());
        CE(cudaMemcpy(a, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Sim() { cudaFree(a); cudaFree(b); cudaFree(bs); cudaFree(bm); }
    void steps(int k, bool tiled, int bx, int by) {
        dim3 blk(bx, by), grd((N + bx - 1) / bx, (N + by - 1) / by);
        size_t sh = tiled ? (size_t)(bx + 2) * (by + 2) * sizeof(T) : 0;
        for (int s = 0; s < k; ++s) {
            if (tiled) step_tiled<T><<<grd, blk, sh>>>(a, b, N, D);
            else       step_naive<T><<<grd, blk>>>(a, b, N, D);
            std::swap(a, b);                       // swap the pointers, never copy the field
        }
        CE(cudaGetLastError());
    }
    void stats(double ubar, double& sum, double& mx) {
        block_stats<T><<<SB, 256>>>(a, (size_t)N * N, ubar, bs, bm);
        CE(cudaGetLastError());
        std::vector<double> hs(SB), hm(SB);
        CE(cudaMemcpy(hs.data(), bs, SB * sizeof(double), cudaMemcpyDeviceToHost));
        CE(cudaMemcpy(hm.data(), bm, SB * sizeof(double), cudaMemcpyDeviceToHost));
        sum = 0; mx = 0; for (int k = 0; k < SB; ++k) { sum += hs[k]; mx = std::max(mx, hm[k]); }
    }
    std::vector<double> get() {
        size_t n = (size_t)N * N; std::vector<T> h(n);
        CE(cudaMemcpy(h.data(), a, n * sizeof(T), cudaMemcpyDeviceToHost));
        return std::vector<double>(h.begin(), h.end());
    }
};

static void validate() {
    // exact mode test (question 4): N = 100 is not a multiple of the block size on purpose
    {
        int N = 100, T = 5000; double D = 0.1, g = 1 - 4 * D * pow(sin(M_PI / N), 2), gt = pow(g, T);
        std::vector<double> u0((size_t)N * N); init(u0, N, true);
        for (int tiled = 0; tiled < 2; ++tiled) {
            Sim<double> s(N, D, u0); s.steps(T, tiled, 32, 8); auto u = s.get(); double err = 0;
            for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j)
                err = std::max(err, fabs(u[i * N + j] - (0.5 + 0.25 * gt * (cos(2 * M_PI * i / N) + cos(2 * M_PI * j / N)))));
            printf("mode N=100, 5000 steps, %s: max |u - exact| = %.3e\n", tiled ? "tiled" : "naive", err);
        }
    }
    // comparison with the CPU (questions 5-6): squares, N = 250, D = 0.1, 10^4 steps
    {
        int N = 250, T = 10000; double D = 0.1;
        std::vector<double> u((size_t)N * N), v((size_t)N * N); init(u, N, false);
        std::vector<double> u0 = u;
        for (int t = 0; t < T; ++t) { cpu_step(u.data(), v.data(), N, D); std::swap(u, v); }
        double cs = 0; for (double x : u) cs += x;
        printf("squares N=250, 10^4 steps: CPU sum = %.17g\n", cs);
        for (int tiled = 0; tiled < 2; ++tiled) {
            Sim<double> s(N, D, u0); s.steps(T, tiled, 32, 8); auto g = s.get();
            long nd = 0; double md = 0, gs = 0;
            for (size_t k = 0; k < g.size(); ++k) { if (g[k] != u[k]) ++nd; md = std::max(md, fabs(g[k] - u[k])); gs += g[k]; }
            printf("  GPU %s: cells different from the CPU = %ld of %d, max difference = %.3e, GPU sum = %.17g\n",
                   tiled ? "tiled" : "naive", nd, N * N, md, gs);
        }
    }
    // equilibration (question 7): check every 20 steps, stop when max |u - ubar| < 1e-4
    for (int N : {32, 64, 128, 256}) {
        double D = 0.1, ubar = 3.0 / 32;
        std::vector<double> u0((size_t)N * N); init(u0, N, false);
        Sim<double> s(N, D, u0); double M0, e, M, drift = 0; s.stats(ubar, M0, e);
        if (!(M0 > 0)) { printf("equilibration: block_stats returns M(0) = %g, not implemented yet?\n", M0); return; }
        int t = 0;
        while (e >= 1e-4 && t < 10 * N * N) {
            s.steps(20, false, 32, 8); t += 20; s.stats(ubar, M, e);
            drift = std::max(drift, fabs(M - M0) / M0);
        }
        printf("equilibration N=%3d: t_eq = %6d%s, t_eq/N^2 = %.4f, max |M(t)-M(0)|/M(0) = %.2e\n",
               N, t, e >= 1e-4 ? " (NOT converged)" : "", (double)t / N / N, drift);
    }
}

// Times `steps` time steps 5 times after 10 warm-up steps; prints mean +- std per step.
template <class T> static void bench(int N, bool tiled, int bx, int by) {
    std::vector<double> u0((size_t)N * N); init(u0, N, false);
    Sim<T> s(N, 0.1, u0);
    int k = std::min(2000, std::max(20, (int)(4e9 / (2.0 * sizeof(T) * N * N))));
    cudaEvent_t t0, t1; CE(cudaEventCreate(&t0)); CE(cudaEventCreate(&t1));
    s.steps(10, tiled, bx, by); CE(cudaDeviceSynchronize());
    double m = 0, m2 = 0; const int R = 5;
    for (int r = 0; r < R; ++r) {
        CE(cudaEventRecord(t0)); s.steps(k, tiled, bx, by); CE(cudaEventRecord(t1)); CE(cudaEventSynchronize(t1));
        float ms; CE(cudaEventElapsedTime(&ms, t0, t1)); double per = ms / k; m += per; m2 += per * per;
    }
    m /= R; double sd = sqrt(std::max(0.0, m2 / R - m * m));
    printf("N=%d %s %s %dx%d: %.6f +- %.6f ms/step (%d steps x %d runs)\n",
           N, sizeof(T) == 8 ? "double" : "float", tiled ? "tiled" : "naive", bx, by, m, sd, k, R);
    // question 11: one read and one write of every cell per step
    double cells = (double)N * N, sec = m * 1e-3;
    printf("    effective bandwidth = %.1f GB/s, %.3f Gcell updates/s\n",
           2 * cells * sizeof(T) / sec / 1e9, cells / sec / 1e9);
    CE(cudaEventDestroy(t0)); CE(cudaEventDestroy(t1));
}

// ---------------------------------------------------------------- additions for questions 1, 8, 12 and 13

// Question 1: the numbers of the GPU table. The peak bandwidth from the memory clock (double data rate) and the
// bus width is printed next to the data-sheet value for comparison.
static void info() {
    cudaDeviceProp p; CE(cudaGetDeviceProperties(&p, 0));
    int drv, rt, memclk, bus, smclk;
    CE(cudaDriverGetVersion(&drv)); CE(cudaRuntimeGetVersion(&rt));
    CE(cudaDeviceGetAttribute(&memclk, cudaDevAttrMemoryClockRate, 0));   // kHz
    CE(cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, 0));  // bits
    CE(cudaDeviceGetAttribute(&smclk, cudaDevAttrClockRate, 0));           // kHz
    printf("name %s\nSMs %d\nglobal memory %.2f GiB\nL2 cache %.1f MiB\n", p.name, p.multiProcessorCount,
           p.totalGlobalMem / 1073741824.0, p.l2CacheSize / 1048576.0);
    printf("shared memory per SM %zu KiB, per block %zu KiB\n", p.sharedMemPerMultiprocessor / 1024,
           p.sharedMemPerBlock / 1024);
    printf("max SM clock %.0f MHz, memory clock %.0f MHz, bus %d bit -> 2 x clock x bus = %.1f GB/s\n",
           smclk / 1e3, memclk / 1e3, bus, 2.0 * memclk * 1e3 * bus / 8 / 1e9);
    printf("driver API %d.%d, runtime %d.%d\n", drv / 1000, drv % 1000 / 10, rt / 1000, rt % 1000 / 10);
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Question 8: 2000 steps of squares (double, naive, 32 x 8) without checks, with a check every 20 steps and with a
// check every step. A check waits for the GPU (the copy of the block results), so the time is taken on the host.
static void checks(int N) {
    const int K = 2000, R = 5; const double ubar = 3.0 / 32;
    std::vector<double> u0((size_t)N * N); init(u0, N, false);
    Sim<double> s(N, 0.1, u0); double M, e;
    s.steps(10, false, 32, 8); s.stats(ubar, M, e); CE(cudaDeviceSynchronize());   // warm-up of both kernels
    double base = 0;
    for (int every : {0, 20, 1}) {
        double m = 0, m2 = 0;
        for (int r = 0; r < R; ++r) {
            CE(cudaDeviceSynchronize()); double t0 = now_ms();
            if (every == 0) s.steps(K, false, 32, 8);
            else for (int t = 0; t < K; t += every) { s.steps(every, false, 32, 8); s.stats(ubar, M, e); }
            CE(cudaDeviceSynchronize()); double ms = now_ms() - t0; m += ms; m2 += ms * ms;
        }
        m /= R; double sd = sqrt(std::max(0.0, m2 / R - m * m));
        if (every == 0) base = m;
        int nc = every ? K / every : 0;
        printf("checks N=%d, %d steps, %s: %.3f +- %.3f ms total, %.6f ms/step", N, K,
               every == 0 ? "no checks      " : every == 20 ? "check every 20 " : "check every 1  ", m, sd, m / K);
        if (nc) printf(", %d checks, +%.1f%%, %.6f ms per check", nc, 100 * (m - base) / base, (m - base) / nc);
        printf("\n");
    }
}

// Question 13: one field of N x N doubles from the host to the device and back, from ordinary (pageable) memory as in
// Sim and from pinned memory, compared with one naive 32 x 8 time step measured in the same run.
static void copies(int N) {
    size_t n = (size_t)N * N, bytes = n * sizeof(double);
    std::vector<double> u0(n); init(u0, N, false);
    Sim<double> s(N, 0.1, u0);
    cudaEvent_t t0, t1; CE(cudaEventCreate(&t0)); CE(cudaEventCreate(&t1));
    const int K = 200, R = 10; float ms;
    s.steps(10, false, 32, 8);
    CE(cudaEventRecord(t0)); s.steps(K, false, 32, 8); CE(cudaEventRecord(t1)); CE(cudaEventSynchronize(t1));
    CE(cudaEventElapsedTime(&ms, t0, t1)); double step = ms / K;
    printf("copy N=%d (%.1f MB): one naive 32x8 double step = %.6f ms\n", N, bytes / 1e6, step);
    double* pinned; CE(cudaMallocHost(&pinned, bytes)); memcpy(pinned, u0.data(), bytes);
    for (int pin = 0; pin < 2; ++pin) {
        double* h = pin ? pinned : u0.data();
        for (int dir = 0; dir < 2; ++dir) {
            double m = 0, m2 = 0;
            for (int r = -1; r < R; ++r) {                                     // r = -1 is an untimed warm-up
                CE(cudaEventRecord(t0));
                if (dir == 0) CE(cudaMemcpy(s.a, h, bytes, cudaMemcpyHostToDevice));
                else          CE(cudaMemcpy(h, s.a, bytes, cudaMemcpyDeviceToHost));
                CE(cudaEventRecord(t1)); CE(cudaEventSynchronize(t1)); CE(cudaEventElapsedTime(&ms, t0, t1));
                if (r >= 0) { m += ms; m2 += (double)ms * ms; }
            }
            m /= R; double sd = sqrt(std::max(0.0, m2 / R - m * m));
            printf("  %s %s: %.3f +- %.3f ms, %.2f GB/s, = %.0f time steps\n", pin ? "pinned  " : "pageable",
                   dir ? "device -> host" : "host -> device", m, sd, bytes / (m * 1e-3) / 1e9, m / step);
        }
    }
    CE(cudaFreeHost(pinned)); CE(cudaEventDestroy(t0)); CE(cudaEventDestroy(t1));
}

// Question 12: the exact mode test of question 4 in float, to check the estimate of the float error.
static void floatmode() {
    int N = 100; double D = 0.1, g = 1 - 4 * D * pow(sin(M_PI / N), 2);
    std::vector<double> u0((size_t)N * N); init(u0, N, true);
    for (int T : {100, 1000, 5000}) {
        double gt = pow(g, T);
        Sim<float> s(N, D, u0); s.steps(T, false, 32, 8); auto u = s.get(); double err = 0, M = 0;
        for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) {
            err = std::max(err, fabs(u[i * N + j] - (0.5 + 0.25 * gt * (cos(2 * M_PI * i / N) + cos(2 * M_PI * j / N)))));
            M += u[i * N + j];
        }
        printf("mode N=100 float naive, %4d steps: max |u - exact| = %.3e, mode amplitude 0.25 g^t = %.3e, "
               "sum u = %.9g (exact 5000)\n", T, err, 0.25 * gt, M);
    }
}

int main(int argc, char** argv) {
    cudaDeviceProp p; CE(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s, %d SMs, %.1f GB, compute capability %d.%d\n",
           p.name, p.multiProcessorCount, p.totalGlobalMem / 1e9, p.major, p.minor);
    if (argc >= 2 && !strcmp(argv[1], "validate")) { validate(); return 0; }
    if (argc == 6 && !strcmp(argv[1], "bench")) {
        int N = atoi(argv[2]), bx = atoi(argv[4]), by = atoi(argv[5]);
        bool tiled = !strcmp(argv[3], "tiled");
        if (N < 8 || bx < 1 || by < 1 || bx * by > 1024 || (!tiled && strcmp(argv[3], "naive"))) {
            fprintf(stderr, "bad arguments\n"); return 1;
        }
        bench<double>(N, tiled, bx, by); bench<float>(N, tiled, bx, by);
        return 0;
    }
    if (argc == 2 && !strcmp(argv[1], "info")) { info(); return 0; }
    if (argc == 3 && !strcmp(argv[1], "checks") && atoi(argv[2]) >= 8) { checks(atoi(argv[2])); return 0; }
    if (argc == 3 && !strcmp(argv[1], "copy") && atoi(argv[2]) >= 8) { copies(atoi(argv[2])); return 0; }
    if (argc == 2 && !strcmp(argv[1], "floatmode")) { floatmode(); return 0; }
    fprintf(stderr, "usage: %s validate | bench <N> <naive|tiled> <bx> <by> | info | checks <N> | copy <N> | floatmode\n",
            argv[0]);
    return 1;
}
