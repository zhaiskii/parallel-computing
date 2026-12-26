// diffusion.cpp -- two-dimensional periodic diffusion with the explicit
// five-point stencil, parallelized with MPI by a one-dimensional strip
// decomposition (every rank owns whole lines of constant global row index i).
//
// PHYS 421 Assignment 4, Parts A and C.
//
// Build:  mpicxx -O3 -march=native -std=c++17 diffusion.cpp -o bin/diffusion
// Run:    mpirun -np 4 ./bin/diffusion N=512 steps=50000 D=0.1 init=squares
//
// Arguments (key=value in any order):
//   N=<int>        grid size; N >= 8 and N >= P
//   steps=<int>    timed steps (>= 0); with check>0 it is the safety limit
//   D=<float>      diffusion coefficient in grid units, 0 < D <= 1/4
//   init=<name>    mode | squares  (both defined through GLOBAL indices)
//   warmup=<int>   untimed steps executed before the timed loop (default 0)
//   check=<int>    every <check> steps evaluate eps=max|u-ubar| and M=sum u
//                  and stop as soon as eps < tol (default 0 = no checks)
//   tol=<float>    equilibrium tolerance for check mode (default 1e-4)
//   log=<file>     rank 0 writes step,eps,M,rel_drift as CSV (check mode)
//   output=<file>  final field gathered on rank 0, written as N*N raw doubles
//
// Local layout on each rank: (n_r + 2) lines of N doubles. Local line 0 is the
// top ghost line (copy of the last line of rank r-1), local lines 1..n_r are
// the owned lines, local line n_r+1 is the bottom ghost line (copy of the first
// line of rank r+1). Periodicity along j needs no communication.

#define OMPI_SKIP_MPICXX 1  // skip the deprecated C++ bindings in the Open MPI header
#include <mpi.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kTagToUp = 1;    // first owned line travels to rank r-1
constexpr int kTagToDown = 2;  // last owned line travels to rank r+1

struct Params {
    long N = 0;
    long steps = 0;
    double D = 0.0;
    std::string init;
    long warmup = 0;
    long check = 0;
    double tol = 1e-4;
    std::string log;
    std::string output;
    bool has_N = false;
    bool has_steps = false;
    bool has_D = false;
};

// Rank 0 explains the problem; then every process is stopped with MPI_Abort.
[[noreturn]] void fail(int rank, const std::string& message) {
    if (rank == 0) {
        std::fprintf(stderr, "Error: %s\n", message.c_str());
        std::fprintf(stderr,
                     "Usage: mpirun -np P ./diffusion N=<int> steps=<int> D=<float> init=mode|squares\n"
                     "       [warmup=<int>] [check=<int>] [tol=<float>] [log=<file>] [output=<file>]\n");
        std::fflush(stderr);
    }
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();  // not reached
}

long to_long(int rank, const std::string& key, const std::string& text) {
    char* end = nullptr;
    errno = 0;
    const long value = std::strtol(text.c_str(), &end, 10);
    if (text.empty() || *end != '\0' || errno != 0) {
        fail(rank, "'" + key + "' must be an integer, got: '" + text + "'");
    }
    return value;
}

double to_double(int rank, const std::string& key, const std::string& text) {
    char* end = nullptr;
    errno = 0;
    const double value = std::strtod(text.c_str(), &end);
    if (text.empty() || *end != '\0' || errno != 0 || !std::isfinite(value)) {
        fail(rank, "'" + key + "' must be a finite number, got: '" + text + "'");
    }
    return value;
}

// Every rank parses the same command line, so no broadcast is needed here.
Params parse_args(int argc, char** argv, int rank, int size) {
    Params p;
    for (int a = 1; a < argc; ++a) {
        const std::string arg = argv[a];
        const std::string::size_type eq = arg.find('=');
        if (eq == std::string::npos) fail(rank, "malformed argument (expected key=value): " + arg);
        const std::string key = arg.substr(0, eq);
        const std::string val = arg.substr(eq + 1);
        if (key == "N") {
            p.N = to_long(rank, key, val);
            p.has_N = true;
        } else if (key == "steps") {
            p.steps = to_long(rank, key, val);
            p.has_steps = true;
        } else if (key == "D") {
            p.D = to_double(rank, key, val);
            p.has_D = true;
        } else if (key == "init") {
            p.init = val;
        } else if (key == "warmup") {
            p.warmup = to_long(rank, key, val);
        } else if (key == "check") {
            p.check = to_long(rank, key, val);
        } else if (key == "tol") {
            p.tol = to_double(rank, key, val);
        } else if (key == "log") {
            p.log = val;
        } else if (key == "output") {
            p.output = val;
        } else {
            fail(rank, "unknown argument key: " + key);
        }
    }
    if (!p.has_N || !p.has_steps || !p.has_D || p.init.empty()) {
        fail(rank, "missing required argument(s): need N, steps, D and init");
    }
    if (p.N < 8) fail(rank, "N must be >= 8, got N=" + std::to_string(p.N));
    if (p.N > 100000) fail(rank, "N must be <= 100000, got N=" + std::to_string(p.N));
    if (static_cast<long>(size) > p.N) {
        fail(rank, "the number of processes must not exceed N (each rank needs at least one line), got P=" +
                       std::to_string(size) + " and N=" + std::to_string(p.N));
    }
    if (!(p.D > 0.0 && p.D <= 0.25)) {
        fail(rank, "D must satisfy 0 < D <= 1/4 (the explicit scheme is unstable otherwise), got D=" +
                       std::to_string(p.D));
    }
    if (p.steps < 0) fail(rank, "steps must be >= 0, got steps=" + std::to_string(p.steps));
    if (p.init != "mode" && p.init != "squares") fail(rank, "init must be 'mode' or 'squares', got: " + p.init);
    if (p.warmup < 0) fail(rank, "warmup must be >= 0");
    if (p.check < 0) fail(rank, "check must be >= 0");
    if (!(p.tol > 0.0)) fail(rank, "tol must be > 0");
    return p;
}

struct Strip {
    long lines;  // n_r: number of owned lines
    long first;  // global index i of the first owned line
};

// Rank r owns floor(N/P) lines plus one more if r < N mod P.
Strip strip_of(long N, int P, int r) {
    const long base = N / P;
    const long extra = N % P;
    Strip s;
    s.lines = base + (r < extra ? 1 : 0);
    s.first = r * base + std::min<long>(r, extra);
    return s;
}

// Fill the owned lines (local lines 1..n_r) from the GLOBAL indices (i, j), so
// the initial state does not depend on how the grid is divided between ranks.
void initialize(std::vector<double>& u, long N, const Strip& s, const std::string& init) {
    if (init == "mode") {
        std::vector<double> c(N);
        for (long k = 0; k < N; ++k) {
            c[k] = std::cos(2.0 * kPi * static_cast<double>(k) / static_cast<double>(N));
        }
        for (long il = 0; il < s.lines; ++il) {
            const long i = s.first + il;
            double* row = u.data() + (il + 1) * N;
            for (long j = 0; j < N; ++j) row[j] = 0.5 + 0.25 * (c[i] + c[j]);
        }
    } else {  // squares: integer divisions round down, products first
        const long lo1 = N / 8, hi1 = (3 * N) / 8;
        const long lo2 = (5 * N) / 8, hi2 = (7 * N) / 8;
        for (long il = 0; il < s.lines; ++il) {
            const long i = s.first + il;
            double* row = u.data() + (il + 1) * N;
            for (long j = 0; j < N; ++j) {
                double v = 0.0;
                if (lo1 <= i && i < hi1 && lo1 <= j && j < hi1) v = 1.0;
                else if (lo2 <= i && i < hi2 && lo2 <= j && j < hi2) v = 0.5;
                row[j] = v;
            }
        }
    }
}

// Halo exchange: my first owned line becomes the bottom ghost line of rank
// r-1, my last owned line becomes the top ghost line of rank r+1. The two
// directions use different tags, so P=2 (both neighbors are the same rank)
// and P=1 (exchange with myself) work as well.
void halo_exchange(double* u, long N, long n, int up, int down, MPI_Comm comm) {
    const int count = static_cast<int>(N);
    MPI_Sendrecv(u + N, count, MPI_DOUBLE, up, kTagToUp,              // send line 1 upward
                 u + (n + 1) * N, count, MPI_DOUBLE, down, kTagToUp,  // receive bottom ghost
                 comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(u + n * N, count, MPI_DOUBLE, down, kTagToDown,      // send line n downward
                 u, count, MPI_DOUBLE, up, kTagToDown,                // receive top ghost
                 comm, MPI_STATUS_IGNORE);
}

// One cell: u + D * (u_{i-1,j} + u_{i+1,j} + u_{i,j-1} + u_{i,j+1} - 4 u).
// The same expression is used for interior and wrap-around columns, so the
// rounding is identical wherever a cell is located.
inline double updated(double c, double left, double right, double above, double below, double D) {
    return c + D * (above + below + left + right - 4.0 * c);
}

// All new values are computed from the old array only (two-array scheme).
void step(const double* __restrict__ u, double* __restrict__ v, long N, long n, double D) {
    for (long il = 1; il <= n; ++il) {
        const double* __restrict__ above = u + (il - 1) * N;
        const double* __restrict__ c = u + il * N;
        const double* __restrict__ below = u + (il + 1) * N;
        double* __restrict__ out = v + il * N;
        out[0] = updated(c[0], c[N - 1], c[1], above[0], below[0], D);
        for (long j = 1; j < N - 1; ++j) {
            out[j] = updated(c[j], c[j - 1], c[j + 1], above[j], below[j], D);
        }
        out[N - 1] = updated(c[N - 1], c[N - 2], c[0], above[N - 1], below[N - 1], D);
    }
}

struct Stats {
    double max_dev;  // max |u - ubar| over the owned cells
    double sum;      // sum of u over the owned cells
};

// Owned cells only (local lines 1..n), never the ghost lines.
Stats local_stats(const double* u, long N, long n, double ubar) {
    Stats s{0.0, 0.0};
    for (long il = 1; il <= n; ++il) {
        const double* row = u + il * N;
        for (long j = 0; j < N; ++j) {
            s.sum += row[j];
            s.max_dev = std::max(s.max_dev, std::fabs(row[j] - ubar));
        }
    }
    return s;
}

double global_sum(const double* u, long N, long n, MPI_Comm comm) {
    const double local = local_stats(u, N, n, 0.0).sum;
    double total = 0.0;
    MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, comm);
    return total;
}

// Largest |u - exact| over the whole grid for the 'mode' initial condition
// after t steps: exact = 1/2 + 1/4 g^t [cos(2 pi i/N) + cos(2 pi j/N)].
double max_exact_error(const double* u, long N, const Strip& s, double D, long t, MPI_Comm comm) {
    const double sn = std::sin(kPi / static_cast<double>(N));
    const double g = 1.0 - 4.0 * D * sn * sn;
    const double amp = 0.25 * std::pow(g, static_cast<double>(t));
    std::vector<double> c(N);
    for (long k = 0; k < N; ++k) c[k] = std::cos(2.0 * kPi * static_cast<double>(k) / static_cast<double>(N));
    double local = 0.0;
    for (long il = 0; il < s.lines; ++il) {
        const long i = s.first + il;
        const double* row = u + (il + 1) * N;
        for (long j = 0; j < N; ++j) {
            local = std::max(local, std::fabs(row[j] - (0.5 + amp * (c[i] + c[j]))));
        }
    }
    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, comm);
    return global;
}

// Gather the owned lines of all ranks on rank 0 (MPI_Gatherv, because the
// strips differ in size) and write them as N*N raw doubles in row order.
void write_field(const double* u, long N, int rank, int size, const std::string& path, MPI_Comm comm) {
    if (N * N > static_cast<long>(INT_MAX)) fail(rank, "N*N is too large for MPI_Gatherv counts");
    std::vector<int> counts(size), displs(size);
    for (int r = 0; r < size; ++r) {
        const Strip s = strip_of(N, size, r);
        counts[r] = static_cast<int>(s.lines * N);
        displs[r] = static_cast<int>(s.first * N);
    }
    std::vector<double> full;
    if (rank == 0) full.resize(static_cast<std::size_t>(N) * N);
    MPI_Gatherv(u + N, counts[rank], MPI_DOUBLE, full.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, comm);
    if (rank == 0) {
        FILE* f = std::fopen(path.c_str(), "wb");
        if (f == nullptr) fail(rank, "cannot open output file: " + path);
        const std::size_t written = std::fwrite(full.data(), sizeof(double), full.size(), f);
        std::fclose(f);
        if (written != full.size()) fail(rank, "short write to output file: " + path);
    }
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank = 0, size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    const Params p = parse_args(argc, argv, rank, size);
    const long N = p.N;
    const Strip me = strip_of(N, size, rank);
    const long n = me.lines;
    const int up = (rank - 1 + size) % size;
    const int down = (rank + 1) % size;

    char host[MPI_MAX_PROCESSOR_NAME];
    int hostlen = 0;
    MPI_Get_processor_name(host, &hostlen);

    std::vector<double> a(static_cast<std::size_t>(n + 2) * N, 0.0);
    std::vector<double> b(static_cast<std::size_t>(n + 2) * N, 0.0);
    double* u = a.data();  // current values
    double* v = b.data();  // next values; the two pointers are swapped each step
    initialize(a, N, me, p.init);

    const double M0 = global_sum(u, N, n, comm);
    double ubar = M0 / (static_cast<double>(N) * static_cast<double>(N));
    MPI_Bcast(&ubar, 1, MPI_DOUBLE, 0, comm);  // identical ubar on every rank

    if (rank == 0) {
        std::printf("Host (rank 0):     %s\n", host);
        std::printf("Processes P:       %d\n", size);
        std::printf("Grid N:            %ld\n", N);
        std::printf("Steps (timed):     %ld%s\n", p.steps, p.check > 0 ? " (safety limit)" : "");
        std::printf("Warm-up steps:     %ld\n", p.warmup);
        std::printf("D:                 %.17g\n", p.D);
        std::printf("Init:              %s\n", p.init.c_str());
        std::printf("Check interval:    %ld\n", p.check);
        if (p.check > 0) std::printf("Tolerance:         %.3e\n", p.tol);
        std::printf("Lines per rank:   ");
        if (size <= 16) {
            for (int r = 0; r < size; ++r) std::printf(" %ld", strip_of(N, size, r).lines);
            std::printf("\n");
        } else {
            std::printf(" min %ld, max %ld\n", strip_of(N, size, size - 1).lines, strip_of(N, size, 0).lines);
        }
        std::printf("Initial sum M(0):  %.17g\n", M0);
        std::printf("Mean ubar:         %.17g\n", ubar);
        std::fflush(stdout);
    }

    FILE* logf = nullptr;
    if (rank == 0 && p.check > 0 && !p.log.empty()) {
        logf = std::fopen(p.log.c_str(), "w");
        if (logf == nullptr) fail(rank, "cannot open log file: " + p.log);
        std::fprintf(logf, "step,eps,M,rel_drift\n");
    }

    for (long t = 0; t < p.warmup; ++t) {  // untimed warm-up
        halo_exchange(u, N, n, up, down, comm);
        step(u, v, N, n, p.D);
        std::swap(u, v);
    }

    double t_comm = 0.0;
    double max_drift = 0.0;
    double eps_last = NAN;
    bool converged = false;
    long t_eq = -1;

    // Equilibrium check at time t (after t steps): returns true when eps < tol.
    auto check_now = [&](long t) -> bool {
        const Stats loc = local_stats(u, N, n, ubar);
        double eps = 0.0, M = 0.0;
        MPI_Allreduce(&loc.max_dev, &eps, 1, MPI_DOUBLE, MPI_MAX, comm);
        MPI_Allreduce(&loc.sum, &M, 1, MPI_DOUBLE, MPI_SUM, comm);
        const double drift = std::fabs(M - M0) / M0;
        max_drift = std::max(max_drift, drift);
        eps_last = eps;
        if (logf != nullptr) std::fprintf(logf, "%ld,%.17g,%.17g,%.17g\n", t, eps, M, drift);
        return eps < p.tol;
    };

    MPI_Barrier(comm);
    const double t_start = MPI_Wtime();
    long t = 0;
    for (; t < p.steps; ++t) {
        if (p.check > 0 && t % p.check == 0 && check_now(t)) {
            converged = true;
            t_eq = t;
            break;
        }
        const double c0 = MPI_Wtime();
        halo_exchange(u, N, n, up, down, comm);
        t_comm += MPI_Wtime() - c0;
        step(u, v, N, n, p.D);
        std::swap(u, v);
    }
    const double t_loop = MPI_Wtime() - t_start;
    const long done = t;  // steps executed inside the timed loop
    if (p.check > 0 && !converged && check_now(done)) {  // final check at the safety limit
        converged = true;
        t_eq = done;
    }

    const double M_final = global_sum(u, N, n, comm);
    double t_max = 0.0, tc_max = 0.0, tc_sum = 0.0;
    MPI_Reduce(&t_loop, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(&t_comm, &tc_max, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(&t_comm, &tc_sum, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
    double max_err = NAN;
    if (p.init == "mode") max_err = max_exact_error(u, N, me, p.D, p.warmup + done, comm);
    if (!p.output.empty()) write_field(u, N, rank, size, p.output, comm);

    if (rank == 0) {
        const double tc_avg = tc_sum / size;
        std::printf("Steps executed:    %ld timed + %ld warm-up\n", done, p.warmup);
        std::printf("Final sum M:       %.17g\n", M_final);
        std::printf("Rel. drift of M:   %.6e\n", std::fabs(M_final - M0) / M0);
        if (p.init == "mode") std::printf("Max |u - exact|:   %.6e\n", max_err);
        if (p.check > 0) {
            if (converged) {
                std::printf("Equilibrium:       reached at step %ld (eps = %.6e < %.3e)\n", t_eq, eps_last, p.tol);
            } else {
                std::printf("Equilibrium:       NOT reached within %ld steps (eps = %.6e >= %.3e)\n", done, eps_last,
                            p.tol);
            }
            std::printf("t_eq / N^2:        %s\n",
                        converged ? std::to_string(static_cast<double>(t_eq) / (static_cast<double>(N) * N)).c_str()
                                  : "n/a");
            std::printf("Max rel. drift:    %.6e\n", max_drift);
        }
        std::printf("Time of loop:      %.9f s (max over ranks)\n", t_max);
        std::printf("t_comm max:        %.9f s\n", tc_max);
        std::printf("t_comm avg:        %.9f s\n", tc_avg);
        if (!p.output.empty()) std::printf("Field written:     %s (%ld doubles)\n", p.output.c_str(), N * N);
        std::printf("RESULT host=%s P=%d N=%ld steps=%ld warmup=%ld D=%.17g init=%s time=%.9g tcomm_max=%.9g "
                    "tcomm_avg=%.9g M0=%.17g M=%.17g maxerr=%.6e converged=%s teq=%ld eps=%.6e drift=%.6e\n",
                    host, size, N, done, p.warmup, p.D, p.init.c_str(), t_max, tc_max, tc_avg, M0, M_final, max_err,
                    p.check > 0 ? (converged ? "yes" : "no") : "na", t_eq, eps_last, max_drift);
        std::fflush(stdout);
    }
    if (logf != nullptr) std::fclose(logf);
    MPI_Finalize();
    return 0;
}
