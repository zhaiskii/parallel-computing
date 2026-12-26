#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

extern "C" {
#include <cblas.h>
}

static void matmul_1(int n, const double* A, const double* B, double* C) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int k = 0; k < n; k++)
                s += A[(size_t)i * n + k] * B[(size_t)k * n + j];
            C[(size_t)i * n + j] = s;
        }
}

static void matmul_2(int n, const double* A, const double* B, double* C) {
    std::fill(C, C + (size_t)n * n, 0.0);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            double x = A[(size_t)i * n + k];
            for (int j = 0; j < n; j++)
                C[(size_t)i * n + j] += x * B[(size_t)k * n + j];
        }
}

static void matmul_3(int n, int nb, const double* A, const double* B, double* C) {
    std::fill(C, C + (size_t)n * n, 0.0);
    for (int ii = 0; ii < n; ii += nb)
        for (int jj = 0; jj < n; jj += nb)
            for (int kk = 0; kk < n; kk += nb) {
                int ilim = std::min(ii + nb, n);
                int jlim = std::min(jj + nb, n);
                int klim = std::min(kk + nb, n);
                for (int i = ii; i < ilim; i++)
                    for (int k = kk; k < klim; k++) {
                        double x = A[(size_t)i * n + k];
                        for (int j = jj; j < jlim; j++)
                            C[(size_t)i * n + j] += x * B[(size_t)k * n + j];
                    }
            }
}

static void matmul_4(int n, const double* A, const double* B, double* C) {
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n,
                1.0, A, n, B, n, 0.0, C, n);
}

static void run_method(int method, int n, int nb, const double* A, const double* B, double* C) {
    switch (method) {
        case 1: matmul_1(n, A, B, C); break;
        case 2: matmul_2(n, A, B, C); break;
        case 3: matmul_3(n, nb, A, B, C); break;
        default: matmul_4(n, A, B, C); break;
    }
}

static double seconds_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void fill_random(double* M, size_t len, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < len; i++) M[i] = dist(rng);
}

static double benchmark(int method, int n, int nb, const double* A, const double* B, double* C,
                        double target_s, long max_reps, long fixed_reps, long* reps_out) {
    run_method(method, n, nb, A, B, C);
    long reps = fixed_reps;
    if (reps <= 0) {
        double t0 = seconds_now();
        run_method(method, n, nb, A, B, C);
        double t_est = seconds_now() - t0;
        if (t_est < 1e-12) t_est = 1e-12;
        reps = (long)(target_s / t_est);
        reps = std::max(1L, std::min(max_reps, reps));
    }
    double t0 = seconds_now();
    for (long r = 0; r < reps; r++) run_method(method, n, nb, A, B, C);
    double total = seconds_now() - t0;
    *reps_out = reps;
    return total / reps;
}

static double gflops(int n, double t) {
    return 2.0 * (double)n * n * n / t / 1e9;
}

static int cmd_verify(int n) {
    size_t len = (size_t)n * n;
    std::vector<double> A(len), B(len), C(len), Cref(len);
    fill_random(A.data(), len, 1001);
    fill_random(B.data(), len, 1002);
    matmul_4(n, A.data(), B.data(), Cref.data());
    double cmax = 0.0;
    for (size_t i = 0; i < len; i++) cmax = std::max(cmax, std::abs(Cref[i]));
    printf("# verification against cblas_dgemm (Method 4), n=%d, max|C_blas|=%.6f\n", n, cmax);
    printf("# method\tepsilon\n");
    for (int m = 1; m <= 4; m++) {
        std::fill(C.begin(), C.end(), std::numeric_limits<double>::quiet_NaN());
        run_method(m, n, 64, A.data(), B.data(), C.data());
        double dmax = 0.0;
        for (size_t i = 0; i < len; i++) dmax = std::max(dmax, std::abs(C[i] - Cref[i]));
        printf("%d\t%.3e\n", m, dmax / cmax);
    }
    return 0;
}

static int cmd_bench(int method, int n_min, int n_max, int n_step, int nb) {
    size_t maxlen = (size_t)n_max * n_max;
    std::vector<double> A(maxlen), B(maxlen), C(maxlen);
    fill_random(A.data(), maxlen, 2001);
    fill_random(B.data(), maxlen, 2002);
    printf("# method=%d nb=%d n=%d..%d step=%d\n", method, nb, n_min, n_max, n_step);
    printf("# n\ttime_s\tgflops\treps\n");
    for (int n = n_min; n <= n_max; n += n_step) {
        long reps = 0;
        double t = benchmark(method, n, nb, A.data(), B.data(), C.data(), 1.0, 100000, 0, &reps);
        printf("%d\t%.6e\t%.3f\t%ld\n", n, t, gflops(n, t), reps);
        fflush(stdout);
    }
    return 0;
}

static int cmd_blocks(int n, int nb_min, int nb_max, int nb_step) {
    size_t len = (size_t)n * n;
    std::vector<double> A(len), B(len), C(len);
    fill_random(A.data(), len, 3001);
    fill_random(B.data(), len, 3002);
    printf("# block-size sweep, method=3, n=%d\n", n);
    printf("# nb\ttime_s\tgflops\treps\n");
    for (int nb = nb_min; nb <= nb_max; nb += nb_step) {
        long reps = 0;
        double t = benchmark(3, n, nb, A.data(), B.data(), C.data(), 1.0, 100000, 0, &reps);
        printf("%d\t%.6e\t%.3f\t%ld\n", nb, t, gflops(n, t), reps);
        fflush(stdout);
    }
    return 0;
}

static int cmd_single(int method, int n, int nb, long fixed_reps) {
    size_t len = (size_t)n * n;
    std::vector<double> A(len), B(len), C(len);
    fill_random(A.data(), len, 4001);
    fill_random(B.data(), len, 4002);
    long reps = 0;
    double t = benchmark(method, n, nb, A.data(), B.data(), C.data(), 1.0, 100000, fixed_reps, &reps);
    printf("# method=%d n=%d nb=%d\n", method, n, nb);
    printf("# n\tnb\ttime_s\tgflops\treps\n");
    printf("%d\t%d\t%.6e\t%.3f\t%ld\n", n, nb, t, gflops(n, t), reps);
    return 0;
}

static int usage(const char* prog) {
    fprintf(stderr,
        "Usage:\n"
        "  %s verify <n>\n"
        "  %s bench <method> <n_min> <n_max> <n_step> [nb]\n"
        "  %s blocks <n> <nb_min> <nb_max> <nb_step>\n"
        "  %s single <method> <n> [nb] [reps]\n"
        "Methods: 1 = naive triple loop, 2 = loop reordering, 3 = cache blocking (needs nb), 4 = cblas_dgemm\n"
        "Set OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1 in the shell before running benchmarks.\n",
        prog, prog, prog, prog);
    return 1;
}

int main(int argc, char** argv) {
    if (argc < 3) return usage(argv[0]);
    std::string cmd = argv[1];

    if (cmd == "verify") {
        if (argc != 3) return usage(argv[0]);
        int n = atoi(argv[2]);
        if (n <= 0) return usage(argv[0]);
        return cmd_verify(n);
    }

    if (cmd == "bench") {
        if (argc < 6 || argc > 7) return usage(argv[0]);
        int method = atoi(argv[2]);
        int n_min = atoi(argv[3]);
        int n_max = atoi(argv[4]);
        int n_step = atoi(argv[5]);
        int nb = (argc == 7) ? atoi(argv[6]) : 64;
        if (method < 1 || method > 4 || n_min <= 0 || n_max < n_min || n_step <= 0 || nb <= 0)
            return usage(argv[0]);
        return cmd_bench(method, n_min, n_max, n_step, nb);
    }

    if (cmd == "blocks") {
        if (argc != 6) return usage(argv[0]);
        int n = atoi(argv[2]);
        int nb_min = atoi(argv[3]);
        int nb_max = atoi(argv[4]);
        int nb_step = atoi(argv[5]);
        if (n <= 0 || nb_min <= 0 || nb_max < nb_min || nb_step <= 0) return usage(argv[0]);
        return cmd_blocks(n, nb_min, nb_max, nb_step);
    }

    if (cmd == "single") {
        if (argc < 4 || argc > 6) return usage(argv[0]);
        int method = atoi(argv[2]);
        int n = atoi(argv[3]);
        int nb = (argc >= 5) ? atoi(argv[4]) : 64;
        long reps = (argc == 6) ? atol(argv[5]) : 0;
        if (method < 1 || method > 4 || n <= 0 || nb <= 0 || reps < 0) return usage(argv[0]);
        return cmd_single(method, n, nb, reps);
    }

    return usage(argv[0]);
}
