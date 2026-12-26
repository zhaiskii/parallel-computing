# Step 11: static-schedule scaling

L=128, x0=64, N=448960, K=64, base seed=12345.

AMD Ryzen 7 4800H with Radeon Graphics; 8 physical cores; 16 available logical CPUs.
OS: Linux-7.0.0-31-generic-x86_64-with-glibc2.39. Compiler: g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0.
Flags: `-O3 -std=c++17 -fopenmp`. OpenMP settings: `{'OMP_DYNAMIC': 'FALSE', 'OMP_SCHEDULE': 'static', 'OMP_THREAD_LIMIT': '16', 'OMP_PROC_BIND': 'spread', 'OMP_PLACES': 'cores'}`.

One discarded warm-up and three measured runs per configuration; shortest measured time used.
Both programs are compiled with OpenMP enabled; part_a has no parallel region.

Serial minimum: **3.868800 s**. One-thread ratio t(1)/t_serial: **1.0029** (+0.29% relative time difference). This is a measured net difference, not an isolated overhead measurement.

| Threads | Minimum time (s) | Maximum time (s) | Speedup | Efficiency |
|---:|---:|---:|---:|---:|
| 1 | 3.879861 | 3.903123 | 0.997 | 0.997 |
| 2 | 1.962737 | 1.972484 | 1.971 | 0.986 |
| 4 | 1.006662 | 1.013250 | 3.843 | 0.961 |
| 8 | 0.568860 | 0.592740 | 6.801 | 0.850 |
| 16 | 0.558476 | 0.575922 | 6.927 | 0.433 |

The fastest tested configuration uses 16 threads, with speedup 6.93 and efficiency 43.3%.
Going from 8 threads (one per physical core with spread placement) to 16 threads changes throughput by a factor of 1.019. A factor below 1 means the extra threads slowed the simulation down.
Throughput improves by only 1.9% beyond the physical-core count: the measured scaling curve is nearly flat there.
The runtime ranges at these two thread counts overlap, so these three repetitions do not establish a reliable performance advantage for either configuration.

Interpretation: speedup and efficiency above are measured evidence. Additional logical threads share physical-core resources, so doubling the thread count beyond the physical-core count need not double throughput. RNG/step execution cost, CPU frequency changes under load, thread-management costs, and unequal block work are plausible limits. These timings alone do not isolate their contributions or demonstrate a memory-bandwidth bottleneck. The minimum-to-maximum spread shows timing variability; desktop background activity was not controlled. The discrete thread counts identify the best tested configuration, not a precise saturation threshold.

Every warm-up and measured run reproduced exactly the same integer hit and total-step counts. Warm-ups are retained in runs.csv for transparency but excluded from all reported minima.
