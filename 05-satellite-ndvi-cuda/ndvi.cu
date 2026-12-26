// PHYS 421 assignment 5 — NDVI on the GPU. Sanzhar Mars. Grown from the course starter ndvi_starter.cu.
// Build (Colab, your own GPU):    nvcc -O3 -arch=native ndvi.cu -o ndvi
// Build (Irgetas H100):           nvcc -O3 -arch=sm_90  ndvi.cu -o ndvi
//
// One date, Parts B-E:
//   ./ndvi data/41UQQ/20260713_B04.u16 data/41UQQ/20260713_B08.u16 10980 10980 1000 results.csv [block [bc]]
//   block: threads per block of the NDVI kernel (default 256). "bc": Parts B and C only (block-size study).
//   Appends to results.csv (B, C) and, unless "bc", to stats.csv, hist.csv, precision.csv (D, E).
//   Writes ndvi_preview.pgm (colour it with to_png.py), and ndvi_preview_f16.pgm, ndvi_preview_i8.pgm.
// Change map, Part F:
//   ./ndvi --change spring_B04.u16 spring_B08.u16 summer_B04.u16 summer_B08.u16 10980 10980 1000 [change.csv]
//   Appends to change.csv, writes delta_preview.pgm (colour it with delta_png.py).
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <ctime>
#include <vector>
#include <string>
#include <chrono>
#include <functional>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define CE(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error \"%s\" at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int NBINS = 20;          // histogram of NDVI on [-1, 1], bin width 0.1
constexpr float VEG = 0.4f;        // "vegetated": NDVI > 0.4
constexpr float CHANGE = 0.2f;     // Part F: greening dNDVI > 0.2, drying dNDVI < -0.2
constexpr int RED_BLOCK = 256;     // block size of the reduction and histogram kernels (a power of two)

// ---------------------------------------------------------------- provided helpers
static std::vector<uint16_t> read_u16(const char* f, size_t n) {
    std::vector<uint16_t> v(n);
    FILE* fp = fopen(f, "rb"); if (!fp) { perror(f); exit(1); }
    if (fread(v.data(), 2, n, fp) != n) { fprintf(stderr, "%s: file shorter than W*H\n", f); exit(1); }
    fclose(fp); return v;
}

// Grey level of one preview pixel: NaN -> 0, value range [lo, hi] -> [g0, 255].
static int grey(float v, float lo, float hi, int g0 = 0) {
    return std::isnan(v) ? 0 : (int)fminf(255.f, fmaxf((float)g0, g0 + (v - lo) / (hi - lo) * (255.f - g0)));
}

// Writes an 8-bit grey image, every `step`-th pixel. NaN -> 0. value range [lo, hi] -> [g0, 255].
static void write_pgm(const char* f, const float* a, size_t W, size_t H, int step, float lo, float hi, int g0 = 0) {
    FILE* fp = fopen(f, "wb"); size_t w = W / step, h = H / step;
    fprintf(fp, "P5\n%zu %zu\n255\n", w, h);
    for (size_t y = 0; y < h; ++y) for (size_t x = 0; x < w; ++x) fputc(grey(a[y * step * W + x * step], lo, hi, g0), fp);
    fclose(fp);
}

struct Stat { double mean, std; };
// Runs `f` 3 times as warm-up, then `reps` timed times. `f` must return elapsed milliseconds.
static Stat repeat(std::function<double()> f, int reps = 10) {
    for (int i = 0; i < 3; ++i) f();
    double s = 0, s2 = 0;
    for (int i = 0; i < reps; ++i) { double t = f(); s += t; s2 += t * t; }
    double m = s / reps; return {m, sqrt(fmax(0.0, s2 / reps - m * m))};
}

// GPU timer: records events around `work` on the default stream, returns ms.
static double gpu_ms(std::function<void()> work) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a); work(); cudaEventRecord(b); CE(cudaEventSynchronize(b));
    float ms; cudaEventElapsedTime(&ms, a, b); cudaEventDestroy(a); cudaEventDestroy(b); return ms;
}
static double cpu_ms(std::function<void()> work) {
    auto t0 = std::chrono::steady_clock::now(); work();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// ---------------------------------------------------------------- bookkeeping helpers
static std::string date_of(const char* path) {          // ".../20260713_B04.u16" -> "20260713"
    std::string s(path); size_t a = s.find_last_of('/'); a = a == std::string::npos ? 0 : a + 1;
    return s.substr(a, s.find('_', a) - a);
}
static std::string utc_now() {
    time_t t = time(nullptr); char b[32]; strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%SZ", gmtime(&t)); return b;
}
// Opens a CSV file for appending; writes the header line if the file is new or empty.
static FILE* open_csv(const char* f, const char* header) {
    FILE* fp = fopen(f, "a"); if (!fp) { perror(f); exit(1); }
    fseek(fp, 0, SEEK_END); if (ftell(fp) == 0) fprintf(fp, "%s\n", header);
    return fp;
}
static uint32_t bits(float v) { uint32_t u; memcpy(&u, &v, 4); return u; }
static double gbps(double bytes, double ms) { return bytes / (ms * 1e6); }

// ---------------------------------------------------------------- pixel functions (host and device)
// NDVI of one pixel. DN 0 means "no data". Reflectance = (DN - offset) * 1e-4, and the pixel is valid only if
// DN > offset in both bands. The scale 1e-4 cancels in the ratio, so we work with DN - offset: these are exact
// integers in float, their sum and difference are exact too, and the only rounding is one IEEE division, which
// is correctly rounded on the CPU and (without --use_fast_math) on the GPU. CPU and GPU therefore agree bit for bit.
__host__ __device__ inline float ndvi_px(uint16_t red, uint16_t nir, float offset) {
    const float r = red - offset, q = nir - offset;
    if (!(r > 0.f && q > 0.f)) return NAN;
    return (q - r) / (q + r);
}

// Bin k holds NDVI in [-1 + 0.1 k, -1 + 0.1 (k + 1)), and edge[k] is the float nearest to -1 + 0.1 k.
// An NDVI (q - r) / (q + r) from integer DNs is either exactly on an edge (e.g. 0.4 for q = 7/3 r) or at least
// 1 / (10 (q + r)) > 7.7e-7 away from it, far more than half a float ulp (6e-8). So `v >= edge[k]` puts every
// pixel into the bin of its exact NDVI, edge values included, and gives the same counts as
// numpy.histogram(ndvi_float32, 20, (-1, 1)). The float estimate (v + 1) * 10 can be one bin off next to an
// edge; one comparison corrects it. The vegetated test v > 0.4f is exact for the same reason.
__host__ __device__ inline int ndvi_bin(float v, const float* edge) {
    int b = (int)((v + 1.0f) * (NBINS / 2.0f));
    b = b < 0 ? 0 : (b > NBINS - 1 ? NBINS - 1 : b);
    if (v < edge[b]) --b;
    else if (b < NBINS - 1 && v >= edge[b + 1]) ++b;
    return b;
}

static float h_edge[NBINS + 1];
// edge[k] = float nearest to (k - 10) / 10. Distances are compared as |10 f - (k - 10)|, exact in double (24 + 4 bits).
static void init_edges() {
    for (int k = 0; k <= NBINS; ++k) {
        const double target = k - NBINS / 2;
        float f = (float)(target / (NBINS / 2));
        for (float g : {nextafterf(f, -INFINITY), nextafterf(f, INFINITY)})
            if (fabs(10.0 * g - target) < fabs(10.0 * f - target)) f = g;
        h_edge[k] = f;
    }
}

// ---------------------------------------------------------------- kernels
__constant__ float c_edge[NBINS + 1];

// Part B: one thread per pixel; the grid is ceil(n / blockDim.x) blocks, so the last block has idle threads.
__global__ void ndvi_kernel(const uint16_t* __restrict__ red, const uint16_t* __restrict__ nir,
                            float* __restrict__ out, size_t n, float offset) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = ndvi_px(red[i], nir[i], offset);
}

// Part D: sum and count of the valid (non-NaN) values, and how many of them are above `hi` and below `lo`.
// Grid-stride loop (each thread accumulates many pixels in registers), a tree reduction in shared memory
// inside each block, then one atomicAdd per block and quantity. Must be launched with RED_BLOCK threads.
struct Acc { double sum; unsigned long long count, n_hi, n_lo; };

__global__ void ndvi_sum_kernel(const float* __restrict__ x, size_t n, float lo, float hi, Acc* acc) {
    __shared__ float s_sum[RED_BLOCK];
    __shared__ unsigned int s_cnt[RED_BLOCK], s_hi[RED_BLOCK], s_lo[RED_BLOCK];
    float sum = 0.f; unsigned int cnt = 0, nhi = 0, nlo = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float v = x[i];
        if (!isnan(v)) { sum += v; ++cnt; nhi += v > hi; nlo += v < lo; }
    }
    const int t = threadIdx.x;
    s_sum[t] = sum; s_cnt[t] = cnt; s_hi[t] = nhi; s_lo[t] = nlo;
    __syncthreads();
    for (int s = RED_BLOCK / 2; s > 0; s >>= 1) {
        if (t < s) { s_sum[t] += s_sum[t + s]; s_cnt[t] += s_cnt[t + s]; s_hi[t] += s_hi[t + s]; s_lo[t] += s_lo[t + s]; }
        __syncthreads();
    }
    if (t == 0) {
        atomicAdd(&acc->sum, (double)s_sum[0]);
        atomicAdd(&acc->count, (unsigned long long)s_cnt[0]);
        atomicAdd(&acc->n_hi, (unsigned long long)s_hi[0]);
        atomicAdd(&acc->n_lo, (unsigned long long)s_lo[0]);
    }
}

// Part D, histogram v1: one atomicAdd to global memory per valid pixel.
__global__ void hist_global_kernel(const float* __restrict__ ndvi, size_t n, unsigned int* hist) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float v = ndvi[i];
        if (!isnan(v)) atomicAdd(&hist[ndvi_bin(v, c_edge)], 1u);
    }
}

// Part D, histogram v2: a private histogram per block in shared memory, added to the global one at the end.
__global__ void hist_shared_kernel(const float* __restrict__ ndvi, size_t n, unsigned int* hist) {
    __shared__ unsigned int h[NBINS];
    for (int k = threadIdx.x; k < NBINS; k += blockDim.x) h[k] = 0;
    __syncthreads();
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float v = ndvi[i];
        if (!isnan(v)) atomicAdd(&h[ndvi_bin(v, c_edge)], 1u);
    }
    __syncthreads();
    for (int k = threadIdx.x; k < NBINS; k += blockDim.x) if (h[k]) atomicAdd(&hist[k], h[k]);
}

// Part E: NDVI stored as half precision and as int8 (q = round(127 * ndvi), invalid -> -128).
__global__ void to_half_kernel(const float* __restrict__ in, __half* __restrict__ out, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(in[i]);
}
__global__ void to_int8_kernel(const float* __restrict__ in, int8_t* __restrict__ out, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) { const float v = in[i]; out[i] = isnan(v) ? (int8_t)-128 : (int8_t)roundf(127.f * v); }
}

// Part F: dNDVI = NDVI(late) - NDVI(early); NaN unless the pixel is valid on both dates.
__global__ void delta_kernel(const float* __restrict__ early, const float* __restrict__ late,
                             float* __restrict__ d, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) { const float a = early[i], b = late[i]; d[i] = isnan(a) || isnan(b) ? NAN : b - a; }
}

// ---------------------------------------------------------------- Part F driver
static int run_change(int argc, char** argv) {      // argv[0] is "--change"
    if (argc < 8) {
        fprintf(stderr, "usage: ndvi --change early_B04 early_B08 late_B04 late_B08 W H offset [change.csv]\n");
        return 1;
    }
    const size_t W = atol(argv[5]), H = atol(argv[6]), n = W * H;
    const float off = atof(argv[7]);
    const std::string early = date_of(argv[1]), late = date_of(argv[3]), run = utc_now();
    cudaDeviceProp p; CE(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s; change %s -> %s\n", p.name, early.c_str(), late.c_str());

    std::vector<uint16_t> band[4];
    uint16_t* d_band[4];
    for (int k = 0; k < 4; ++k) {
        band[k] = read_u16(argv[1 + k], n);
        CE(cudaMalloc(&d_band[k], n * 2));
        CE(cudaMemcpy(d_band[k], band[k].data(), n * 2, cudaMemcpyHostToDevice));
    }
    float *d_a, *d_b, *d_d; Acc* d_acc;
    CE(cudaMalloc(&d_a, n * 4)); CE(cudaMalloc(&d_b, n * 4)); CE(cudaMalloc(&d_d, n * 4)); CE(cudaMalloc(&d_acc, sizeof(Acc)));
    const int block = 256; const size_t grid = (n + block - 1) / block;
    const int grid_r = p.multiProcessorCount * (p.maxThreadsPerMultiProcessor / RED_BLOCK);
    ndvi_kernel<<<grid, block>>>(d_band[0], d_band[1], d_a, n, off);
    ndvi_kernel<<<grid, block>>>(d_band[2], d_band[3], d_b, n, off);
    Stat t_delta = repeat([&] { return gpu_ms([&] { delta_kernel<<<grid, block>>>(d_a, d_b, d_d, n); }); });
    CE(cudaMemsetAsync(d_acc, 0, sizeof(Acc)));
    ndvi_sum_kernel<<<grid_r, RED_BLOCK>>>(d_d, n, -CHANGE, CHANGE, d_acc);
    CE(cudaGetLastError());
    Acc acc; CE(cudaMemcpy(&acc, d_acc, sizeof acc, cudaMemcpyDeviceToHost));
    std::vector<float> delta(n);
    CE(cudaMemcpy(delta.data(), d_d, n * 4, cudaMemcpyDeviceToHost));

    // CPU check of the same quantities, and of every pixel of the change map.
    double sum = 0; unsigned long long cnt = 0, nhi = 0, nlo = 0; size_t bitdiff = 0;
    for (size_t i = 0; i < n; ++i) {
        const float a = ndvi_px(band[0][i], band[1][i], off), b = ndvi_px(band[2][i], band[3][i], off);
        const float d = std::isnan(a) || std::isnan(b) ? NAN : b - a;
        if (std::isnan(d) != std::isnan(delta[i]) || (!std::isnan(d) && bits(d) != bits(delta[i]))) ++bitdiff;
        if (std::isnan(d)) continue;
        sum += d; ++cnt; nhi += d > CHANGE; nlo += d < -CHANGE;
    }
    const bool ok = bitdiff == 0 && cnt == acc.count && nhi == acc.n_hi && nlo == acc.n_lo;
    printf("delta kernel %.3f +- %.3f ms; map differs from the CPU in %zu pixels; counts %s\n",
           t_delta.mean, t_delta.std, bitdiff, ok ? "agree with the CPU (OK)" : "DISAGREE <-- FIX ME");
    printf("valid on both dates: %llu of %zu (%.4f)\n", acc.count, n, (double)acc.count / n);
    printf("mean dNDVI %+.5f (CPU double %+.5f)\n", acc.sum / acc.count, sum / cnt);
    printf("greening dNDVI > %.1f: %.4f; drying dNDVI < -%.1f: %.4f (fractions of pixels valid on both dates)\n",
           CHANGE, (double)acc.n_hi / acc.count, CHANGE, (double)acc.n_lo / acc.count);

    FILE* csv = open_csv(argc > 8 ? argv[8] : "change.csv",
        "run_utc,gpu,early,late,n,n_valid_both,mean_delta,n_green,frac_green,n_dry,frac_dry,delta_ms,delta_sd,cpu_check");
    fprintf(csv, "%s,%s,%s,%s,%zu,%llu,%.6f,%llu,%.6f,%llu,%.6f,%.4f,%.4f,%s\n", run.c_str(), p.name, early.c_str(),
            late.c_str(), n, acc.count, acc.sum / acc.count, acc.n_hi, (double)acc.n_hi / acc.count, acc.n_lo,
            (double)acc.n_lo / acc.count, t_delta.mean, t_delta.std, ok ? "ok" : "FAIL");
    fclose(csv);
    write_pgm("delta_preview.pgm", delta.data(), W, H, 8, -0.5f, 0.5f, 1);   // colour with delta_png.py

    for (int k = 0; k < 4; ++k) CE(cudaFree(d_band[k]));
    CE(cudaFree(d_a)); CE(cudaFree(d_b)); CE(cudaFree(d_d)); CE(cudaFree(d_acc));
    return ok ? 0 : 2;
}

// ---------------------------------------------------------------- driver, one date
int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--change") return run_change(argc - 1, argv + 1);
    if (argc < 6) { fprintf(stderr, "usage: %s red.u16 nir.u16 W H offset [results.csv [block [bc]]]\n", argv[0]); return 1; }
    const size_t W = atol(argv[3]), H = atol(argv[4]), n = W * H;
    const float off = atof(argv[5]);
    const int block = argc > 7 ? atoi(argv[7]) : 256;          // Part C: block size from the command line
    const bool only_bc = argc > 8 && std::string(argv[8]) == "bc";
    if (block < 1 || block > 1024) { fprintf(stderr, "block size must be 1..1024\n"); return 1; }
    const std::string date = date_of(argv[1]), run = utc_now();

    cudaDeviceProp p; CE(cudaGetDeviceProperties(&p, 0));
    int drv = 0, rt = 0; CE(cudaDriverGetVersion(&drv)); CE(cudaRuntimeGetVersion(&rt));
    printf("GPU: %s, sm_%d%d, %d SMs, %.1f GB, CUDA driver API %d.%d, runtime %d.%d; date %s\n", p.name, p.major,
           p.minor, p.multiProcessorCount, p.totalGlobalMem / 1e9, drv / 1000, drv % 1000 / 10, rt / 1000,
           rt % 1000 / 10, date.c_str());
    auto red = read_u16(argv[1], n), nir = read_u16(argv[2], n);

    // CPU reference (Part B): simple and single-threaded.
    std::vector<float> ref(n);
    Stat t_cpu = repeat([&] { return cpu_ms([&] { for (size_t i = 0; i < n; ++i) ref[i] = ndvi_px(red[i], nir[i], off); }); }, 3);

    uint16_t *d_red, *d_nir; float* d_ndvi;
    CE(cudaMalloc(&d_red, n * 2)); CE(cudaMalloc(&d_nir, n * 2)); CE(cudaMalloc(&d_ndvi, n * 4));
    std::vector<float> out(n);

    // Part C: the two copies and the kernel, each timed on its own, from pageable memory as in the starter.
    Stat t_h2d = repeat([&] { return gpu_ms([&] {
        CE(cudaMemcpy(d_red, red.data(), n * 2, cudaMemcpyHostToDevice));
        CE(cudaMemcpy(d_nir, nir.data(), n * 2, cudaMemcpyHostToDevice)); }); });
    const size_t grid = (n + block - 1) / block;
    Stat t_ker = repeat([&] { return gpu_ms([&] { ndvi_kernel<<<grid, block>>>(d_red, d_nir, d_ndvi, n, off); }); });
    CE(cudaGetLastError());
    Stat t_d2h = repeat([&] { return gpu_ms([&] { CE(cudaMemcpy(out.data(), d_ndvi, n * 4, cudaMemcpyDeviceToHost)); }); });

    // Validation (Part B): GPU must agree with the CPU reference, here even bit for bit.
    size_t bad = 0, bitdiff = 0, valid = 0;
    for (size_t i = 0; i < n; ++i) {
        const bool na = std::isnan(ref[i]), nb = std::isnan(out[i]);
        if (na != nb || (!na && fabsf(ref[i] - out[i]) > 1e-6f)) ++bad;
        if (na != nb || (!na && bits(ref[i]) != bits(out[i]))) ++bitdiff;
        valid += !na;
    }
    printf("validation: %zu of %zu pixels differ from the CPU reference %s; %zu differ in any bit\n",
           bad, n, bad ? "<-- FIX ME" : "(OK)", bitdiff);
    printf("valid pixels: %zu (%.4f of the tile)\n", valid, (double)valid / n);

    // The same copies from pinned (page-locked) memory, which the DMA engine can read directly.
    uint16_t* h_pin; float* h_pin_out;
    CE(cudaMallocHost(&h_pin, n * 4)); CE(cudaMallocHost(&h_pin_out, n * 4));
    memcpy(h_pin, red.data(), n * 2); memcpy(h_pin + n, nir.data(), n * 2);
    Stat t_h2d_pin = repeat([&] { return gpu_ms([&] {
        CE(cudaMemcpy(d_red, h_pin, n * 2, cudaMemcpyHostToDevice));
        CE(cudaMemcpy(d_nir, h_pin + n, n * 2, cudaMemcpyHostToDevice)); }); });
    Stat t_d2h_pin = repeat([&] { return gpu_ms([&] { CE(cudaMemcpy(h_pin_out, d_ndvi, n * 4, cudaMemcpyDeviceToHost)); }); });
    CE(cudaFreeHost(h_pin)); CE(cudaFreeHost(h_pin_out));

    // End to end, as a user of the program sees it: upload, NDVI, download (pageable memory).
    Stat t_e2e = repeat([&] { return gpu_ms([&] {
        CE(cudaMemcpy(d_red, red.data(), n * 2, cudaMemcpyHostToDevice));
        CE(cudaMemcpy(d_nir, nir.data(), n * 2, cudaMemcpyHostToDevice));
        ndvi_kernel<<<grid, block>>>(d_red, d_nir, d_ndvi, n, off);
        CE(cudaMemcpy(out.data(), d_ndvi, n * 4, cudaMemcpyDeviceToHost)); }); });
    CE(cudaGetLastError());

    printf("CPU   %8.2f +- %.2f ms\n", t_cpu.mean, t_cpu.std);
    printf("H2D   %8.2f +- %.2f ms  (%.2f GB/s; pinned %.2f +- %.2f ms, %.2f GB/s)\n", t_h2d.mean, t_h2d.std,
           gbps(n * 4.0, t_h2d.mean), t_h2d_pin.mean, t_h2d_pin.std, gbps(n * 4.0, t_h2d_pin.mean));
    printf("kern  %8.3f +- %.3f ms  (block %d, grid %zu, effective %.1f GB/s)\n", t_ker.mean, t_ker.std, block, grid,
           gbps(n * 8.0, t_ker.mean));
    printf("D2H   %8.2f +- %.2f ms  (%.2f GB/s; pinned %.2f +- %.2f ms, %.2f GB/s)\n", t_d2h.mean, t_d2h.std,
           gbps(n * 4.0, t_d2h.mean), t_d2h_pin.mean, t_d2h_pin.std, gbps(n * 4.0, t_d2h_pin.mean));
    printf("E2E   %8.2f +- %.2f ms  (CPU / kernel = %.0fx, CPU / end to end = %.2fx)\n", t_e2e.mean, t_e2e.std,
           t_cpu.mean / t_ker.mean, t_cpu.mean / t_e2e.mean);
    FILE* csv = open_csv(argc > 6 ? argv[6] : "results.csv",
        "run_utc,date,gpu,cc,sms,mem_gb,cuda_driver,cuda_runtime,file,block,grid,cpu_ms,cpu_sd,h2d_ms,h2d_sd,"
        "kern_ms,kern_sd,d2h_ms,d2h_sd,bad,bitdiff,h2d_pin_ms,h2d_pin_sd,d2h_pin_ms,d2h_pin_sd,e2e_ms,e2e_sd");
    fprintf(csv, "%s,%s,%s,%d.%d,%d,%.2f,%d,%d,%s,%d,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%zu,%zu,"
            "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", run.c_str(), date.c_str(), p.name, p.major, p.minor,
            p.multiProcessorCount, p.totalGlobalMem / 1e9, drv, rt, argv[1], block, grid, t_cpu.mean, t_cpu.std,
            t_h2d.mean, t_h2d.std, t_ker.mean, t_ker.std, t_d2h.mean, t_d2h.std, bad, bitdiff, t_h2d_pin.mean,
            t_h2d_pin.std, t_d2h_pin.mean, t_d2h_pin.std, t_e2e.mean, t_e2e.std);
    fclose(csv);
    write_pgm("ndvi_preview.pgm", out.data(), W, H, 8, -0.2f, 0.9f);   // convert with: python3 to_png.py

    if (only_bc) { CE(cudaFree(d_red)); CE(cudaFree(d_nir)); CE(cudaFree(d_ndvi)); return bad ? 2 : 0; }
    CE(cudaFree(d_red)); CE(cudaFree(d_nir));

    // ------------------------------------------------ Part D: mean NDVI, vegetated fraction, histograms
    init_edges();
    CE(cudaMemcpyToSymbol(c_edge, h_edge, sizeof h_edge));
    const int grid_r = p.multiProcessorCount * (p.maxThreadsPerMultiProcessor / RED_BLOCK);   // all blocks resident
    Acc* d_acc; CE(cudaMalloc(&d_acc, sizeof(Acc)));
    Stat t_sum = repeat([&] { return gpu_ms([&] {
        CE(cudaMemsetAsync(d_acc, 0, sizeof(Acc)));
        ndvi_sum_kernel<<<grid_r, RED_BLOCK>>>(d_ndvi, n, -INFINITY, VEG, d_acc); }); });
    CE(cudaGetLastError());
    Acc acc; CE(cudaMemcpy(&acc, d_acc, sizeof acc, cudaMemcpyDeviceToHost));

    unsigned int* d_hist; CE(cudaMalloc(&d_hist, NBINS * sizeof(unsigned int)));
    std::vector<unsigned int> hist1(NBINS), hist2(NBINS);
    auto time_hist = [&](void (*kernel)(const float*, size_t, unsigned int*), std::vector<unsigned int>& h) {
        Stat t = repeat([&] { return gpu_ms([&] {
            CE(cudaMemsetAsync(d_hist, 0, NBINS * sizeof(unsigned int)));
            kernel<<<grid_r, RED_BLOCK>>>(d_ndvi, n, d_hist); }); });
        CE(cudaGetLastError());
        CE(cudaMemcpy(h.data(), d_hist, NBINS * sizeof(unsigned int), cudaMemcpyDeviceToHost));
        return t;
    };
    Stat t_hist1 = time_hist(hist_global_kernel, hist1), t_hist2 = time_hist(hist_shared_kernel, hist2);

    // CPU: the same statistics, and the Part E accumulation experiment (one loop, float and double accumulators).
    float sum_f = 0.f; double sum_d = 0.0; unsigned long long cnt = 0, veg = 0;
    std::vector<unsigned long long> hist_c(NBINS);
    for (size_t i = 0; i < n; ++i) {
        const float v = ref[i];
        if (std::isnan(v)) continue;
        sum_f += v; sum_d += v; ++cnt; veg += v > VEG; ++hist_c[ndvi_bin(v, h_edge)];
    }
    bool h12 = true, hgc = true;
    for (int k = 0; k < NBINS; ++k) { h12 &= hist1[k] == hist2[k]; hgc &= hist2[k] == hist_c[k]; }
    const bool counts_ok = acc.count == cnt && acc.n_hi == veg;

    printf("-- Part D (reduction and histogram kernels: grid %d x %d threads)\n", grid_r, RED_BLOCK);
    printf("valid %llu, mean NDVI %.6f, vegetated (NDVI > %.1f) %.6f of valid pixels; counts %s\n", acc.count,
           acc.sum / acc.count, VEG, (double)acc.n_hi / acc.count, counts_ok ? "agree with the CPU" : "DISAGREE <-- FIX ME");
    printf("sum   %8.3f +- %.3f ms  (effective %.1f GB/s)\n", t_sum.mean, t_sum.std, gbps(n * 4.0, t_sum.mean));
    printf("hist1 %8.3f +- %.3f ms  (one global atomic per pixel)\n", t_hist1.mean, t_hist1.std);
    printf("hist2 %8.3f +- %.3f ms  (shared-memory histogram per block); v1 == v2: %s, == CPU: %s\n", t_hist2.mean,
           t_hist2.std, h12 ? "yes" : "NO", hgc ? "yes" : "NO");
    for (int k = 0; k < NBINS; ++k)
        printf("  [%+.1f, %+.1f)  %10u  %6.3f%%\n", -1 + 0.1 * k, -0.9 + 0.1 * k, hist2[k], 100.0 * hist2[k] / acc.count);
    printf("-- Part E: sum of valid NDVI\n");
    printf("  CPU float  accumulator %.6f  (mean %.6f, rel. error %.2e)\n", sum_f, sum_f / cnt, (sum_f - sum_d) / sum_d);
    printf("  CPU double accumulator %.6f  (mean %.6f)\n", sum_d, sum_d / cnt);
    printf("  GPU reduction          %.6f  (mean %.6f, rel. error %.2e)\n", acc.sum, acc.sum / acc.count,
           (acc.sum - sum_d) / sum_d);

    FILE* st = open_csv("stats.csv",
        "run_utc,date,gpu,n,n_valid,sum_gpu,sum_cpu_double,sum_cpu_float,mean_gpu,mean_cpu_double,mean_cpu_float,"
        "n_veg,veg_frac,sum_ms,sum_sd,hist1_ms,hist1_sd,hist2_ms,hist2_sd,hist_v1_eq_v2,hist_eq_cpu,counts_eq_cpu,"
        "grid_r,block_r");
    fprintf(st, "%s,%s,%s,%zu,%llu,%.6f,%.6f,%.6f,%.8f,%.8f,%.8f,%llu,%.8f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%d,%d,%d,%d\n",
            run.c_str(), date.c_str(), p.name, n, acc.count, acc.sum, sum_d, (double)sum_f, acc.sum / acc.count,
            sum_d / cnt, (double)sum_f / cnt, acc.n_hi, (double)acc.n_hi / acc.count, t_sum.mean, t_sum.std,
            t_hist1.mean, t_hist1.std, t_hist2.mean, t_hist2.std, h12, hgc, counts_ok, grid_r, RED_BLOCK);
    fclose(st);
    FILE* hc = open_csv("hist.csv", "run_utc,date,gpu,bin,lo,hi,count_v1,count_v2,count_cpu");
    for (int k = 0; k < NBINS; ++k)
        fprintf(hc, "%s,%s,%s,%d,%.1f,%.1f,%u,%u,%llu\n", run.c_str(), date.c_str(), p.name, k, -1 + 0.1 * k,
                -0.9 + 0.1 * k, hist1[k], hist2[k], hist_c[k]);
    fclose(hc);

    // ------------------------------------------------ Part E: storage precision
    __half* d_f16; int8_t* d_i8;
    CE(cudaMalloc(&d_f16, n * 2)); CE(cudaMalloc(&d_i8, n));
    const size_t grid256 = (n + 255) / 256;
    Stat t_cv16 = repeat([&] { return gpu_ms([&] { to_half_kernel<<<grid256, 256>>>(d_ndvi, d_f16, n); }); });
    Stat t_cv8 = repeat([&] { return gpu_ms([&] { to_int8_kernel<<<grid256, 256>>>(d_ndvi, d_i8, n); }); });
    CE(cudaGetLastError());
    std::vector<__half> f16(n); std::vector<int8_t> i8(n);
    Stat t_d16 = repeat([&] { return gpu_ms([&] { CE(cudaMemcpy(f16.data(), d_f16, n * 2, cudaMemcpyDeviceToHost)); }); });
    Stat t_d8 = repeat([&] { return gpu_ms([&] { CE(cudaMemcpy(i8.data(), d_i8, n, cudaMemcpyDeviceToHost)); }); });

    printf("-- Part E: storage precision (errors against float32; preview = 1/8-scale grey map)\n");
    FILE* pc = open_csv("precision.csv",
        "run_utc,date,gpu,type,bytes,conv_ms,conv_sd,d2h_ms,d2h_sd,max_abs_err,invalid_mismatch,preview_px_changed,"
        "preview_max_levels");
    std::vector<float> dec(n);
    auto precision_row = [&](const char* type, size_t bytes, Stat tc, Stat td, auto decode, const char* pgm) {
        float max_err = 0.f; size_t mismatch = 0;
        for (size_t i = 0; i < n; ++i) {
            dec[i] = decode(i);
            if (std::isnan(dec[i]) != std::isnan(out[i])) ++mismatch;
            else if (!std::isnan(dec[i])) max_err = fmaxf(max_err, fabsf(dec[i] - out[i]));
        }
        size_t changed = 0; int max_levels = 0;
        for (size_t y = 0; y < H / 8; ++y) for (size_t x = 0; x < W / 8; ++x) {
            const size_t i = y * 8 * W + x * 8;
            const int dl = abs(grey(dec[i], -0.2f, 0.9f) - grey(out[i], -0.2f, 0.9f));
            changed += dl > 0; max_levels = dl > max_levels ? dl : max_levels;
        }
        printf("  %-7s %10zu B  convert %.3f +- %.3f ms  D2H %7.2f +- %.2f ms  max |error| %.3g  invalid mismatch %zu"
               "  preview pixels changed %zu (max %d grey levels)\n", type, bytes, tc.mean, tc.std, td.mean, td.std,
               max_err, mismatch, changed, max_levels);
        fprintf(pc, "%s,%s,%s,%s,%zu,%.4f,%.4f,%.4f,%.4f,%.6g,%zu,%zu,%d\n", run.c_str(), date.c_str(), p.name, type,
                bytes, tc.mean, tc.std, td.mean, td.std, max_err, mismatch, changed, max_levels);
        if (pgm) write_pgm(pgm, dec.data(), W, H, 8, -0.2f, 0.9f);
    };
    precision_row("float32", n * 4, Stat{0, 0}, t_d2h, [&](size_t i) { return out[i]; }, nullptr);
    precision_row("float16", n * 2, t_cv16, t_d16, [&](size_t i) { return __half2float(f16[i]); }, "ndvi_preview_f16.pgm");
    precision_row("int8", n, t_cv8, t_d8, [&](size_t i) { return i8[i] == -128 ? NAN : i8[i] / 127.f; }, "ndvi_preview_i8.pgm");
    fclose(pc);

    CE(cudaFree(d_ndvi)); CE(cudaFree(d_acc)); CE(cudaFree(d_hist)); CE(cudaFree(d_f16)); CE(cudaFree(d_i8));
    return bad || !counts_ok || !h12 || !hgc ? 2 : 0;
}
