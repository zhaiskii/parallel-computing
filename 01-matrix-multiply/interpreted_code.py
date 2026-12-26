import random
import sys
import time

import numpy as np


def matmul_5(n, A, B):
    C = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            s = 0.0
            for k in range(n):
                s += A[i][k] * B[k][j]
            C[i][j] = s
    return C


def matmul_6(A, B):
    return A @ B


def benchmark(fn, target_s, max_reps, fixed_reps=0):
    fn()
    if fixed_reps > 0:
        reps = fixed_reps
    else:
        t0 = time.perf_counter()
        fn()
        t_est = max(time.perf_counter() - t0, 1e-12)
        reps = max(1, min(max_reps, int(target_s / t_est)))
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    total = time.perf_counter() - t0
    return total / reps, reps


def gflops(n, t):
    return 2.0 * n**3 / t / 1e9


def make_matrices(n, method):
    if method == 5:
        random.seed(6001)
        A = [[random.random() for _ in range(n)] for _ in range(n)]
        random.seed(6002)
        B = [[random.random() for _ in range(n)] for _ in range(n)]
        return A, B
    rng = np.random.default_rng(6003)
    return rng.random((n, n)), rng.random((n, n))


def run_fn(method, n, A, B):
    if method == 5:
        return lambda: matmul_5(n, A, B)
    return lambda: matmul_6(A, B)


def method_limits(method):
    if method == 5:
        return 2.0, 5
    return 1.0, 10000


def cmd_verify(n):
    A, B = make_matrices(n, 5)
    Anp, Bnp = np.asarray(A), np.asarray(B)
    Cref = matmul_6(Anp, Bnp)
    cmax = float(np.max(np.abs(Cref)))
    print(f"# verification against numpy (BLAS-backed), n={n}, max|C_blas|={cmax:.6f}")
    print("# method\tepsilon")
    C5 = np.asarray(matmul_5(n, A, B))
    print(f"5\t{float(np.max(np.abs(C5 - Cref))) / cmax:.3e}")
    C6 = matmul_6(Anp, Bnp)
    print(f"6\t{float(np.max(np.abs(C6 - Cref))) / cmax:.3e}")
    return 0


def cmd_bench(method, n_min, n_max, n_step):
    target_s, max_reps = method_limits(method)
    print(f"# method={method} n={n_min}..{n_max} step={n_step}")
    print("# n\ttime_s\tgflops\treps")
    for n in range(n_min, n_max + 1, n_step):
        A, B = make_matrices(n, method)
        t, reps = benchmark(run_fn(method, n, A, B), target_s, max_reps)
        print(f"{n}\t{t:.6e}\t{gflops(n, t):.3f}\t{reps}")
    return 0


def cmd_single(method, n, fixed_reps):
    target_s, max_reps = method_limits(method)
    A, B = make_matrices(n, method)
    t, reps = benchmark(run_fn(method, n, A, B), target_s, max_reps, fixed_reps)
    print(f"# method={method} n={n}")
    print("# n\ttime_s\tgflops\treps")
    print(f"{n}\t{t:.6e}\t{gflops(n, t):.3f}\t{reps}")
    return 0


def usage():
    print(
        "Usage:\n"
        "  python3 interpreted_code.py verify <n>\n"
        "  python3 interpreted_code.py bench <method> <n_min> <n_max> <n_step>\n"
        "  python3 interpreted_code.py single <method> <n> [reps]\n"
        "Methods: 5 = hand-written triple loop (lists), 6 = numpy\n"
        "Set OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1 in the shell before running benchmarks.",
        file=sys.stderr,
    )
    return 1


def main(argv):
    if len(argv) < 3:
        return usage()
    cmd = argv[1]
    if cmd == "verify":
        if len(argv) != 3:
            return usage()
        try:
            n = int(argv[2])
        except ValueError:
            return usage()
        if n <= 0:
            return usage()
        return cmd_verify(n)
    if cmd == "bench":
        if len(argv) != 6:
            return usage()
        try:
            method, n_min, n_max, n_step = int(argv[2]), int(argv[3]), int(argv[4]), int(argv[5])
        except ValueError:
            return usage()
        if method not in (5, 6) or n_min <= 0 or n_max < n_min or n_step <= 0:
            return usage()
        return cmd_bench(method, n_min, n_max, n_step)
    if cmd == "single":
        if len(argv) not in (4, 5):
            return usage()
        try:
            method, n = int(argv[2]), int(argv[3])
            reps = int(argv[4]) if len(argv) == 5 else 0
        except ValueError:
            return usage()
        if method not in (5, 6) or n <= 0 or reps < 0:
            return usage()
        return cmd_single(method, n, reps)
    return usage()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
