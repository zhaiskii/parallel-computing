# 2. Random walks with OpenMP: parallel and still reproducible

A walker starts at x₀ and steps left or right until it reaches 0 or L. Millions of walks estimate the chance of
leaving on the right (exactly x₀/L) and the mean number of steps (exactly x₀(L − x₀)).

The hard part is randomness. With one generator per thread, the answer changes with the thread count. Here walks are
grouped into blocks of 64 and each block seeds its own generator from (seed, block index), so the integer totals are
**identical for every thread count and schedule tested**.

| Threads (8-core laptop) | Speedup | Efficiency |
|---:|---:|---:|
| 2 | 1.97 | 99% |
| 4 | 3.84 | 96% |
| 8 | 6.80 | 85% |
| 16 (hyper-threads) | 6.93 | 43% |

![Speedup](figures/step11_speedup.png)

## Run

```bash
g++ -O3 -std=c++17 -fopenmp part_b.cpp -o part_b
OMP_NUM_THREADS=8 OMP_SCHEDULE=dynamic,1 ./part_b L=128 x0=64 N=448960 seed=12345
python3 test_part_b.py        # serial against OpenMP: 1 and 2 threads, three schedules
```

| File | What it does |
|---|---|
| `part_a.cpp`, `part_b.cpp` | Serial and OpenMP programs |
| `part_b_diagnostic.cpp` | Counts the work done by each thread |
| `step9_accuracy.ipynb`, `step10_intervals.ipynb` | Error falls as N^(-1/2); 95% confidence intervals |
| `step11_scaling.py`, `step12_scheduling.py`, `step13_load_balance.py` | Scaling, schedules, load balance |
