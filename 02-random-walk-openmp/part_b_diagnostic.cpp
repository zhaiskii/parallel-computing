#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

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
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        size_t position = arg.find('=');
        if (position == std::string::npos) {
            std::cerr << "Error: expected key=value: " << arg << "\n";
            return 1;
        }
        std::string key = arg.substr(0, position);
        int value = 0;
        int64_t walk_count = 0;
        try {
            const std::string text = arg.substr(position + 1);
            size_t consumed = 0;
            if (key == "N") walk_count = std::stoll(text, &consumed);
            else value = std::stoi(text, &consumed);
            if (consumed != text.size()) throw std::invalid_argument("Not an integer");
        } catch (const std::exception&) {
            std::cerr << "Error: " << key << " must be an integer\n";
            return 1;
        }
        if (key == "L") L = value;
        else if (key == "x0") x0 = value;
        else if (key == "N") N = walk_count;
        else if (key == "seed") seed = value;
        else {
            std::cerr << "Error: unknown argument: " << key << "\n";
            return 1;
        }
    }
    if (L < 2 || x0 < 0 || x0 > L || N < 2 || seed < 0) {
        std::cerr << "Error: require L>=2, 0<=x0<=L, N>=2, seed>=0\n";
        return 1;
    }

    const uint64_t B = static_cast<uint64_t>((N - 1) / K) + 1;
    const int capacity = omp_get_max_threads();
    std::vector<uint64_t> thread_walks(capacity, 0);
    std::vector<uint64_t> thread_steps(capacity, 0);
    uint64_t H = 0, tot_T = 0;
    double tot_T_square = 0;
    bool overflow_flag = false;
    int actual_threads = 0;

    #pragma omp parallel default(none) shared(L, x0, N, seed, B, thread_walks, thread_steps, overflow_flag) reduction(+:H, tot_T, tot_T_square) reduction(max:actual_threads)
    {
        const int thread = omp_get_thread_num();
        uint64_t private_walks = 0;
        uint64_t private_steps = 0;
        actual_threads = omp_get_num_threads();

        #pragma omp for schedule(runtime)
        for (uint64_t b = 1; b <= B; ++b) {
            std::mt19937_64 rng = make_block_rng(seed, b);
            uint64_t start_i = (b - 1) * K + 1;
            uint64_t end_i = std::min(b * K, static_cast<uint64_t>(N));
            for (uint64_t i = start_i; i <= end_i; ++i) {
                int position = x0;
                uint64_t steps = 0;
                while (position != 0 && position != L) {
                    if (rng() & 1) ++position;
                    else --position;
                    ++steps;
                }
                if (position == L) ++H;
                double steps_double = static_cast<double>(steps);
                tot_T_square += steps_double * steps_double;
                if (steps > UINT64_MAX / static_cast<uint64_t>(N)) {
                    #pragma omp atomic write
                    overflow_flag = true;
                } else {
                    tot_T += steps;
                    private_steps += steps;
                }
                ++private_walks;
            }
        }

        // Each thread writes its own two array elements exactly once.
        thread_walks[thread] = private_walks;
        thread_steps[thread] = private_steps;
    }

    if (overflow_flag) {
        std::cerr << "Error: overflow\n";
        return 1;
    }
    std::cout << "Actual OpenMP threads: " << actual_threads << "\n";
    std::cout << "Right-boundary hit count (H): " << H << "\n";
    std::cout << "Total step count (tot_T): " << tot_T << "\n";
    for (int thread = 0; thread < actual_threads; ++thread) {
        std::cout << "Thread diagnostic: thread=" << thread
                  << " walks=" << thread_walks[thread]
                  << " steps=" << thread_steps[thread] << "\n";
    }
}
