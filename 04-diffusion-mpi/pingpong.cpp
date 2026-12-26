// pingpong.cpp -- MPI point-to-point latency and bandwidth between two ranks.
//
// PHYS 421 Assignment 4, Part B (question 5).
//
// Build:  mpicxx -O3 -march=native -std=c++17 pingpong.cpp -o bin/pingpong
// Run:    mpirun -np 2 ./bin/pingpong [min_seconds=0.1] [max_bytes=8388608]
//
// Rank 0 sends a message of n bytes to rank 1, which sends it straight back.
// Sizes n = 8, 32, 128, ..., max_bytes (factors of 4). For every size there is
// one untimed warm-up exchange; the number of repetitions is then increased
// until one timed batch lasts at least min_seconds. The one-way time T(n) is
// half the average round-trip time and the bandwidth is n / T(n).
// Output: comment lines with the host names, then CSV on stdout.

#define OMPI_SKIP_MPICXX 1  // skip the deprecated C++ bindings in the Open MPI header
#include <mpi.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

constexpr int kTagPing = 7;
constexpr int kTagPong = 8;

[[noreturn]] void fail(int rank, const std::string& message) {
    if (rank == 0) {
        std::fprintf(stderr, "Error: %s\n", message.c_str());
        std::fprintf(stderr, "Usage: mpirun -np 2 ./pingpong [min_seconds=<float>] [max_bytes=<int>]\n");
        std::fflush(stderr);
    }
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
}

void round_trips(int rank, char* buf, int count, long reps, MPI_Comm comm) {
    for (long r = 0; r < reps; ++r) {
        if (rank == 0) {
            MPI_Send(buf, count, MPI_BYTE, 1, kTagPing, comm);
            MPI_Recv(buf, count, MPI_BYTE, 1, kTagPong, comm, MPI_STATUS_IGNORE);
        } else {
            MPI_Recv(buf, count, MPI_BYTE, 0, kTagPing, comm, MPI_STATUS_IGNORE);
            MPI_Send(buf, count, MPI_BYTE, 0, kTagPong, comm);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank = 0, size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    if (size != 2) fail(rank, "pingpong needs exactly 2 processes, got " + std::to_string(size));

    double min_seconds = 0.1;
    long max_bytes = 8388608;
    for (int a = 1; a < argc; ++a) {
        const std::string arg = argv[a];
        const std::string::size_type eq = arg.find('=');
        if (eq == std::string::npos) fail(rank, "malformed argument (expected key=value): " + arg);
        const std::string key = arg.substr(0, eq), val = arg.substr(eq + 1);
        char* end = nullptr;
        errno = 0;
        if (key == "min_seconds") {
            min_seconds = std::strtod(val.c_str(), &end);
        } else if (key == "max_bytes") {
            max_bytes = std::strtol(val.c_str(), &end, 10);
        } else {
            fail(rank, "unknown argument key: " + key);
        }
        if (val.empty() || *end != '\0' || errno != 0) fail(rank, "bad value for " + key + ": " + val);
    }
    if (!(min_seconds > 0.0)) fail(rank, "min_seconds must be > 0");
    if (max_bytes < 8 || max_bytes > (1L << 30)) fail(rank, "max_bytes must be between 8 and 2^30");

    char host[MPI_MAX_PROCESSOR_NAME] = {0};
    char peer[MPI_MAX_PROCESSOR_NAME] = {0};
    int hostlen = 0;
    MPI_Get_processor_name(host, &hostlen);
    MPI_Sendrecv(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 1 - rank, 99, peer, MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
                 1 - rank, 99, comm, MPI_STATUS_IGNORE);

    if (rank == 0) {
        std::printf("# pingpong: rank 0 on %s, rank 1 on %s\n", host, peer);
        std::printf("# min_seconds=%g max_bytes=%ld MPI_Wtick=%g s\n", min_seconds, max_bytes, MPI_Wtick());
        std::printf("bytes,reps,roundtrip_us,oneway_us,bandwidth_MBps\n");
        std::fflush(stdout);
    }

    std::vector<char> buf(static_cast<std::size_t>(max_bytes), 1);
    for (long n = 8; n <= max_bytes; n *= 4) {
        const int count = static_cast<int>(n);
        round_trips(rank, buf.data(), count, 1, comm);  // untimed warm-up
        long reps = 1;
        double elapsed = 0.0;
        for (;;) {
            MPI_Bcast(&reps, 1, MPI_LONG, 0, comm);
            MPI_Barrier(comm);
            const double t0 = MPI_Wtime();
            round_trips(rank, buf.data(), count, reps, comm);
            elapsed = MPI_Wtime() - t0;
            int enough = (rank == 0 && elapsed >= min_seconds) ? 1 : 0;
            MPI_Bcast(&enough, 1, MPI_INT, 0, comm);
            if (enough) break;
            if (rank == 0) {
                const long scaled = static_cast<long>(std::ceil(reps * 1.25 * min_seconds / std::max(elapsed, 1e-9)));
                reps = std::max(2 * reps, scaled);
            }
        }
        if (rank == 0) {
            const double round_trip = elapsed / reps;
            const double one_way = 0.5 * round_trip;
            std::printf("%ld,%ld,%.4f,%.4f,%.3f\n", n, reps, round_trip * 1e6, one_way * 1e6, n / one_way / 1e6);
            std::fflush(stdout);
        }
    }
    MPI_Finalize();
    return 0;
}
