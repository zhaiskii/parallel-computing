// CPU emulation of the CUDA kernels in diffusion.cu: one block at a time, one std::thread per CUDA thread,
// std::barrier for __syncthreads(). Checks the index logic only (no FMA on the host, so results must be bitwise
// identical to cpu_step). Build and run with run_emu.sh, which extracts the kernels into kernels.inc.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <thread>
#include <barrier>
#include <random>
struct dim3 { unsigned x, y, z; dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {} };
thread_local dim3 threadIdx;
dim3 blockIdx, blockDim, gridDim;
std::barrier<>* g_bar;
static void __syncthreads() { g_bar->arrive_and_wait(); }
#define __global__
alignas(16) unsigned char smem[1 << 16];
#include "kernels.inc"

template <class F> static void launch(dim3 g, dim3 b, bool threads, F f) {
    gridDim = g; blockDim = b;
    for (unsigned y = 0; y < g.y; ++y) for (unsigned x = 0; x < g.x; ++x) {
        blockIdx = dim3(x, y);
        if (!threads) { for (unsigned ty = 0; ty < b.y; ++ty) for (unsigned tx = 0; tx < b.x; ++tx) { threadIdx = dim3(tx, ty); f(); } continue; }
        std::barrier<> bar(b.x * b.y); g_bar = &bar;
        std::vector<std::thread> ts;
        for (unsigned ty = 0; ty < b.y; ++ty) for (unsigned tx = 0; tx < b.x; ++tx) ts.emplace_back([=] { threadIdx = dim3(tx, ty); f(); });
        for (auto& t : ts) t.join();
    }
}
template <class T> static std::vector<T> run(std::vector<double> u0, int N, int steps, bool tiled, int bx, int by) {
    std::vector<T> a(u0.begin(), u0.end()), b(a.size(), (T)-99);
    dim3 blk(bx, by), grd((N + bx - 1) / bx, (N + by - 1) / by); T D = (T)0.1;
    for (int s = 0; s < steps; ++s) {
        const T* pa = a.data(); T* pb = b.data();
        if (tiled) launch(grd, blk, true, [=] { step_tiled<T>(pa, pb, N, D); });
        else       launch(grd, blk, false, [=] { step_naive<T>(pa, pb, N, D); });
        std::swap(a, b);
    }
    return a;
}
int main() {
    int fails = 0;
    struct C { int N, steps, bx, by; bool mode; };
    for (bool tiled : {false, true})
        for (C c : std::vector<C>{{100, 6, 32, 8, true}, {250, 3, 32, 8, false}, {37, 6, 7, 5, false}, {8, 6, 32, 8, false},
                                  {64, 6, 16, 16, false}, {33, 6, 32, 8, true}, {40, 6, 1, 1, false}}) {
            std::vector<double> u0((size_t)c.N * c.N), u, v((size_t)c.N * c.N); init(u0, c.N, c.mode); u = u0;
            for (int s = 0; s < c.steps; ++s) { cpu_step(u.data(), v.data(), c.N, 0.1); std::swap(u, v); }
            auto g = run<double>(u0, c.N, c.steps, tiled, c.bx, c.by);
            long nd = 0; for (size_t k = 0; k < g.size(); ++k) nd += g[k] != u[k];
            printf("%-5s N=%3d %2dx%-2d %d steps %-7s: %ld of %zu cells differ from cpu_step\n", tiled ? "tiled" : "naive",
                   c.N, c.bx, c.by, c.steps, c.mode ? "mode" : "squares", nd, g.size());
            fails += nd != 0;
        }
    {   // float: tiled must equal naive bitwise (same order of operations)
        int N = 100; std::vector<double> u0((size_t)N * N); init(u0, N, false);
        auto a = run<float>(u0, N, 5, false, 32, 8), b = run<float>(u0, N, 5, true, 32, 8);
        long nd = 0; for (size_t k = 0; k < a.size(); ++k) nd += a[k] != b[k];
        printf("float N=100 tiled vs naive: %ld cells differ\n", nd); fails += nd != 0;
    }
    {   // block_stats against a direct loop
        int N = 250; size_t n = (size_t)N * N; std::vector<double> u(n); std::mt19937 rng(1);
        std::uniform_real_distribution<double> d(0, 1); for (auto& x : u) x = d(rng);
        std::vector<double> bs(SB), bm(SB); double ubar = 3.0 / 32;
        const double* pu = u.data(); double *pbs = bs.data(), *pbm = bm.data();
        launch(dim3(SB), dim3(256), true, [=] { block_stats<double>(pu, n, ubar, pbs, pbm); });
        double s = 0, m = 0, rs = 0, rm = 0;
        for (int k = 0; k < SB; ++k) { s += bs[k]; m = std::max(m, bm[k]); }
        for (double x : u) { rs += x; rm = std::max(rm, fabs(x - ubar)); }
        printf("block_stats: sum %.17g vs %.17g (rel %.1e), max %.17g vs %.17g\n", s, rs, fabs(s - rs) / rs, m, rm);
        fails += !(fabs(s - rs) / rs < 1e-13 && m == rm);
    }
    printf(fails ? "FAILED: %d\n" : "all checks passed\n", fails);
    return fails != 0;
}
