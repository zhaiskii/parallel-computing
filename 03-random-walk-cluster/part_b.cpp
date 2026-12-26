#include <iostream>
#include <iomanip>
#include <random>
#include <omp.h>
#include <string>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <cstdlib>

const int K = 64;

std::mt19937_64 make_block_rng(uint64_t base_seed, uint64_t block_index) {
    std::seed_seq seq{
        static_cast<uint32_t>(base_seed & 0xFFFFFFFF),
        static_cast<uint32_t>(base_seed >> 32),
        static_cast<uint32_t>(block_index & 0xFFFFFFFF),
        static_cast<uint32_t>(block_index >> 32)
    };
    return std::mt19937_64(seq);
}

int main(int argc, char* argv[]) {
    int L = -1, x0 = -1, seed = -1;
    int64_t N = -1;
    bool x0_provided = false;

    for (int i=1; i<argc; ++i) {
        std::string arg = argv[i];
        size_t eq_pos = arg.find('=');

        if (eq_pos == std::string::npos) {
            std::cerr << "Error: malformed argument (expected key=value): " << arg << "\n";
            return EXIT_FAILURE;
        }

        std::string key = arg.substr(0, eq_pos);
        std::string val_str = arg.substr(eq_pos + 1);

        int value = 0;
        int64_t walk_count = 0;
        try {
            size_t consumed = 0;
            if (key == "N") walk_count = std::stoll(val_str, &consumed);
            else value = std::stoi(val_str, &consumed);
            if (consumed != val_str.size()) throw std::invalid_argument("Not an integer");
        } catch (const std::exception&) {
            std::cerr << "Error: '" << key << "' must be an integer, got: " << val_str << "\n";
            return EXIT_FAILURE;
        }

        if (key == "L") L = value;
        else if (key == "x0") { x0 = value; x0_provided = true; }
        else if (key == "N") N = walk_count;
        else if (key == "seed") seed = value;
        else {
            std::cerr << "Error: unknown argument key: " << key << "\n";
            return EXIT_FAILURE;
        }
    }

    if (L == -1 || !x0_provided || N == -1 || seed == -1) {
        std::cerr << "Error: missing required argument(s). Need L, x0, N, seed.\n";
        return EXIT_FAILURE;
    }
    if (L < 2) {
        std::cerr << "Error: L must be >= 2, got L=" << L << "\n";
        return EXIT_FAILURE;
    }
    if (x0 < 0 || x0 > L) {
        std::cerr << "Error: x0 must satisfy 0 <= x0 <= L, got x0=" << x0 << ", L=" << L << "\n";
        return EXIT_FAILURE;
    }
    if (N < 2) {
        std::cerr << "Error: N must be >= 2, got N=" << N << "\n";
        return EXIT_FAILURE;
    }

    double t_start = omp_get_wtime();

    const uint64_t B = static_cast<uint64_t>((N - 1) / K) + 1;
    uint64_t H = 0, tot_T = 0;
    double tot_T_square = 0;
    bool overflow_flag = false;
    int actual_threads = 0;

    #pragma omp parallel for schedule(runtime) default(none) shared(L, x0, N, seed, B, K, overflow_flag) reduction(+:H, tot_T, tot_T_square) reduction(max:actual_threads)
    for (uint64_t b=1; b<=B; ++b) {
        actual_threads = omp_get_num_threads();
        std::mt19937_64 rng = make_block_rng(seed, b);

        uint64_t start_i = (b - 1) * K + 1;
        uint64_t end_i   = std::min(b * K, static_cast<uint64_t>(N));

        for (uint64_t i = start_i; i <= end_i; i++) {
            int cur_x0 = x0;
            uint64_t cur_T = 0;

            while (cur_x0 != 0 && cur_x0 != L) {
                bool dir = rng() & 1;
                if (dir) cur_x0++;
                if (!dir) cur_x0--;
                cur_T++;
            }

            if (cur_x0 == L) H++;
            double cur_T_d = static_cast<double>(cur_T);
            tot_T_square += cur_T_d * cur_T_d;


            if (cur_T > UINT64_MAX / static_cast<uint64_t>(N)) {
                #pragma omp atomic write
                overflow_flag = true;
            }
            else {
                tot_T += cur_T;
            }

        }
    }

    if (overflow_flag) {
        std::cerr << "Error: overflow\n";
        return EXIT_FAILURE;
    }

    double t_end = omp_get_wtime();
    double elapsed = t_end - t_start;

    double P_hat = (double)H / (double)N;
    double se_P_hat = sqrt(P_hat * (1 - P_hat) / N);
    double T_hat = (double)tot_T / (double)N;
    double s_T_square = ((double)1 / (double)(N - 1)) * (tot_T_square - (N * T_hat * T_hat));
    double s_T = sqrt(s_T_square);
    double se_T = s_T / sqrt(N);
    double P = (double)x0 / (double)L;
    double tau = static_cast<double>(x0) * (L - x0);

    std::cout << std::setprecision(17);
    std::cout << "Input parameters: L=" << L << " x0=" << x0 << " N=" << N << " seed=" << seed << "\n";
    std::cout << "Actual OpenMP threads: " << actual_threads << "\n";
    std::cout << "Right-boundary hit count (H): " << H << "\n";
    std::cout << "Total step count (tot_T): " << tot_T << "\n";
    std::cout << "Squared step sum (tot_T_square): " << tot_T_square << "\n";
    std::cout << "P_hat (estimated): " << P_hat << "\n";
    std::cout << "T_hat (estimated): " << T_hat << "\n";
    std::cout << "P (exact): " << P << "\n";
    std::cout << "tau (exact): " << tau << "\n";
    std::cout << "SE(P_hat): " << se_P_hat << "\n";
    std::cout << "SE(T_hat): " << se_T << "\n";
    std::cout << "Wall time (s): " << elapsed << "\n";
}
