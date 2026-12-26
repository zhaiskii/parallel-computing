#include <omp.h>
#include <sched.h>
#include <fstream>
#include <iostream>
#include <string>

int main() {
    const auto binding = omp_get_proc_bind();
    const char* policy = binding == omp_proc_bind_false ? "false" :
                         binding == omp_proc_bind_true ? "true" :
                         binding == omp_proc_bind_close ? "close" :
                         binding == omp_proc_bind_spread ? "spread" : "other";
    std::cout << "Runtime binding: " << policy
              << "; number of places: " << omp_get_num_places() << '\n';
    int failures = 0;
    #pragma omp parallel reduction(+:failures)
    {
        std::ifstream status("/proc/thread-self/status");
        std::string line, allowed;
        while (std::getline(status, line)) {
            if (line.rfind("Cpus_allowed_list:", 0) == 0) allowed = line;
        }
        if (allowed.empty()) ++failures;
        #pragma omp critical
        std::cout << "thread=" << omp_get_thread_num()
                  << " team=" << omp_get_num_threads()
                  << " place=" << omp_get_place_num()
                  << " sampled_cpu=" << sched_getcpu()
                  << ' ' << allowed << '\n';
    }
    return failures ? 1 : 0;
}
