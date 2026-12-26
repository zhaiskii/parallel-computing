# Assignment 1 — Benchmark Results

Produced by `bash results/run_suite.sh` (single-threaded: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`).
Raw data: the `.tsv` files in `results/` (open directly in any spreadsheet).
Figures: `results/figs/*.pdf`, regenerated with `~/venv/bin/python3 plot_results.py`.
Threading evidence: `results/threading_evidence.txt` (99% CPU with limits vs 1382% without).

BLAS actually used: Method 4 links `-lblas` -> system **OpenBLAS** (see `ldd ./compiled_code`,
`update-alternatives --display libblas.so.3-x86_64-linux-gnu`); Method 6 uses **scipy-openblas 0.3.30**
bundled inside the numpy wheel (`numpy.show_config()`), numpy 2.4.1.

## Machine (Task 4)

| item | value |
|---:|---:|
| CPU | AMD Ryzen 7 4800H with Radeon Graphics |
| cores / threads | 8 / 16 |
| base / max clock | 2.9 GHz / 4300.9 MHz |
| L1d (per core) | 32 KiB |
| L2 (per core) | 512 KiB |
| L3 (total, 2 CCX) | 8 MiB (2 instances) |
| RAM | 15Gi total |
| compiler | g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0 |
| OS | Ubuntu 24.04.3 LTS, kernel 7.0.0-30-generic |

## Theoretical peak (Task 5)

`P = f x w x 2 x u` with f = 2.9 GHz (base) or 4.3 GHz (max boost), w = 4 FP64/AVX2 register,
2 = one FMA counts as 2 flops, u = 2 FMA units per Zen 2 core:

|  | base clock | max boost |
|---:|---:|---:|
| P_peak (GFLOPS) | 46.4 | 68.8 |

## Verification vs BLAS (Task 3)

C++ methods at n = 1000:

| method | epsilon |
|---:|---:|
| M1 | 3.70e-15 |
| M2 | 3.70e-15 |
| M3 | 3.70e-15 |
| M4 | 0.00e+00 |

Python methods at n = 300:

| method | epsilon |
|---:|---:|
| M5 | 1.84e-15 |
| M6 | 0.00e+00 |

## Block size (Tasks 6-7)

Prediction `n_b <= sqrt(S/24)` (three blocks of 24 n_b^2 bytes must fit):

| cache | size | predicted n_b |
|---:|---:|---:|
| L1d | 32 KiB | 37 |
| L2 | 512 KiB | 148 |
| L3 | 8 MiB | 591 |

Measured (Method 3, n = 2000, sweep 8..512): best 5 block sizes:

| n_b | time (s) | GFLOPS |
|---:|---:|---:|
| 176 | 1.747 | 9.16 |
| 144 | 1.773 | 9.03 |
| 120 | 1.786 | 8.96 |
| 152 | 1.793 | 8.92 |
| 112 | 1.794 | 8.92 |

Best: **n_b = 176** (9.16 GFLOPS). Mean time over the plateau n_b in [112, 256]
is 2.007 s (within 15% of the best), so the optimum is a broad
plateau around n_b ~ 120-180, consistent with the L2 prediction (~148), not L1 (~37).

Method 3 benchmarks below use **n_b = 176**.

## Benchmarks (Tasks 8-10)

Time (s) and GFLOPS per multiplication, single-threaded:

| n | t M1 (s) | GF M1 | t M2 (s) | GF M2 | t M3 (s) | GF M3 | t M4 (s) | GF M4 | t M6 (s) | GF M6 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 5.226e-04 | 3.83 | 2.473e-04 | 8.09 | 1.898e-04 | 10.54 | 4.413e-05 | 45.32 | 4.458e-05 | 44.87 |
| 200 | 5.422e-03 | 2.95 | 2.200e-03 | 7.27 | 1.569e-03 | 10.20 | 3.114e-04 | 51.38 | 3.137e-04 | 51.00 |
| 300 | 1.910e-02 | 2.83 | 7.441e-03 | 7.26 | 5.481e-03 | 9.85 | 1.054e-03 | 51.22 | 1.156e-03 | 46.70 |
| 400 | 4.744e-02 | 2.70 | 1.608e-02 | 7.96 | 1.416e-02 | 9.04 | 2.496e-03 | 51.29 | 2.574e-03 | 49.72 |
| 500 | 9.096e-02 | 2.75 | 3.039e-02 | 8.23 | 2.565e-02 | 9.74 | 4.790e-03 | 52.19 | 4.916e-03 | 50.85 |
| 600 | 1.615e-01 | 2.67 | 5.425e-02 | 7.96 | 4.591e-02 | 9.41 | 8.618e-03 | 50.13 | 8.889e-03 | 48.60 |
| 700 | 2.839e-01 | 2.42 | 9.552e-02 | 7.18 | 7.162e-02 | 9.58 | 1.307e-02 | 52.48 | 1.341e-02 | 51.15 |
| 800 | 5.035e-01 | 2.03 | 2.239e-01 | 4.57 | 1.127e-01 | 9.09 | 2.036e-02 | 50.30 | 2.101e-02 | 48.75 |
| 900 | 6.870e-01 | 2.12 | 2.986e-01 | 4.88 | 1.609e-01 | 9.06 | 2.622e-02 | 55.61 | 2.914e-02 | 50.04 |
| 1000 | 1.071e+00 | 1.87 | 4.195e-01 | 4.77 | 2.124e-01 | 9.42 | 3.663e-02 | 54.60 | 4.191e-02 | 47.72 |
| 1100 | 1.407e+00 | 1.89 | 6.322e-01 | 4.21 | 2.785e-01 | 9.56 | 4.928e-02 | 54.02 | 5.407e-02 | 49.23 |
| 1200 | 2.065e+00 | 1.67 | 7.911e-01 | 4.37 | 3.663e-01 | 9.44 | 6.213e-02 | 55.62 | 6.774e-02 | 51.02 |
| 1300 | 3.348e+00 | 1.31 | 9.465e-01 | 4.64 | 4.854e-01 | 9.05 | 8.152e-02 | 53.90 | 8.932e-02 | 49.19 |
| 1400 | 4.420e+00 | 1.24 | 1.295e+00 | 4.24 | 5.852e-01 | 9.38 | 1.001e-01 | 54.81 | 1.020e-01 | 53.83 |
| 1500 | 5.073e+00 | 1.33 | 1.565e+00 | 4.31 | 7.130e-01 | 9.47 | 1.301e-01 | 51.87 | 1.392e-01 | 48.49 |
| 1600 | 7.160e+00 | 1.14 | 2.043e+00 | 4.01 | 9.229e-01 | 8.88 | 1.476e-01 | 55.50 | 1.608e-01 | 50.94 |
| 1700 | 7.486e+00 | 1.31 | 2.295e+00 | 4.28 | 1.057e+00 | 9.29 | 1.801e-01 | 54.54 | 2.005e-01 | 49.01 |
| 1800 | 9.842e+00 | 1.19 | 2.678e+00 | 4.36 | 1.281e+00 | 9.11 | 2.032e-01 | 57.40 | 2.198e-01 | 53.06 |
| 1900 | 1.231e+01 | 1.11 | 3.101e+00 | 4.42 | 1.408e+00 | 9.74 | 2.488e-01 | 55.15 | 2.621e-01 | 52.33 |
| 2000 | 1.294e+01 | 1.24 | 4.508e+00 | 3.55 | 1.654e+00 | 9.68 | 3.000e-01 | 53.33 | 3.114e-01 | 51.38 |
| 2100 | 1.558e+01 | 1.19 | 4.248e+00 | 4.36 | 1.962e+00 | 9.44 | 3.577e-01 | 51.78 | 3.477e-01 | 53.28 |
| 2200 | 1.767e+01 | 1.21 | 4.928e+00 | 4.32 | 2.427e+00 | 8.78 | 4.210e-01 | 50.58 | 4.024e-01 | 52.93 |
| 2300 | 2.355e+01 | 1.03 | 5.696e+00 | 4.27 | 2.648e+00 | 9.19 | 4.617e-01 | 52.71 | 4.711e-01 | 51.65 |
| 2400 | 2.772e+01 | 1.00 | 6.293e+00 | 4.39 | 2.988e+00 | 9.25 | 5.234e-01 | 52.83 | 5.325e-01 | 51.92 |
| 2500 | 3.509e+01 | 0.89 | 7.345e+00 | 4.25 | 3.442e+00 | 9.08 | 6.185e-01 | 50.53 | 5.728e-01 | 54.55 |
| 2600 | 4.026e+01 | 0.87 | 8.004e+00 | 4.39 | 3.966e+00 | 8.86 | 6.934e-01 | 50.70 | 6.673e-01 | 52.68 |
| 2700 | 4.938e+01 | 0.80 | 1.085e+01 | 3.63 | 4.290e+00 | 9.18 | 7.289e-01 | 54.01 | 7.521e-01 | 52.34 |
| 2800 | 6.056e+01 | 0.72 | 1.160e+01 | 3.78 | 4.545e+00 | 9.66 | 7.805e-01 | 56.25 | 8.345e-01 | 52.61 |
| 2900 | 6.694e+01 | 0.73 | 1.491e+01 | 3.27 | 5.003e+00 | 9.75 | 8.902e-01 | 54.80 | 9.078e-01 | 53.73 |
| 3000 | 7.993e+01 | 0.68 | 1.292e+01 | 4.18 | 5.908e+00 | 9.14 | 1.027e+00 | 52.60 | 9.969e-01 | 54.17 |

Method 5 (Python loops, small range, Task 9):

| n | time (s) | GFLOPS | reps |
|---:|---:|---:|---:|
| 20 | 3.119e-04 | 0.0510 | 5 |
| 40 | 2.379e-03 | 0.0540 | 5 |
| 60 | 8.394e-03 | 0.0510 | 5 |
| 80 | 1.922e-02 | 0.0530 | 5 |
| 100 | 3.818e-02 | 0.0520 | 5 |
| 120 | 6.479e-02 | 0.0530 | 5 |
| 140 | 1.043e-01 | 0.0530 | 5 |
| 160 | 1.586e-01 | 0.0520 | 5 |
| 180 | 2.222e-01 | 0.0520 | 5 |
| 200 | 3.122e-01 | 0.0510 | 5 |
| 220 | 4.073e-01 | 0.0520 | 4 |
| 240 | 5.397e-01 | 0.0510 | 3 |
| 260 | 7.080e-01 | 0.0500 | 2 |
| 280 | 8.985e-01 | 0.0490 | 2 |
| 300 | 1.110e+00 | 0.0490 | 1 |

## Scaling (Task 11)

Least-squares exponent a in t ~ n^a over the upper decade (n >= 1000 for methods 1-4, 6;
all points for method 5):

| method | exponent a |
|---:|---:|
| M1 | 3.82 |
| M2 | 3.14 |
| M3 | 3.01 |
| M4 | 3.03 |
| M6 | 2.91 |
| M5 | 3.07 |

## Fraction of peak (Task 12)

At the largest measured size per method, versus P_peak (base 46.4, boost 68.8 GFLOPS):

| method | n | GFLOPS | % of base peak | % of boost peak |
|---:|---:|---:|---:|---:|
| M1 | 3000 | 0.68 | 1.5% | 1.0% |
| M2 | 3000 | 4.18 | 9.0% | 6.1% |
| M3 | 3000 | 9.14 | 19.7% | 13.3% |
| M4 | 3000 | 52.60 | 113.4% | 76.5% |
| M6 | 3000 | 54.17 | 116.7% | 78.7% |
| M5 | 300 | 0.0490 | 0.11% | 0.07% |

M4/M6 exceed the base-clock peak (>100%): under single-core load the CPU boosts well above
2.9 GHz (52-57 GFLOPS implies a sustained ~3.6-4.0 GHz), so the boost-clock peak is the
physically meaningful ceiling for them.

## Compiler flags (Task 13)

| flags | M1 GFLOPS (n=1000) | M2 GFLOPS (n=1000) |
|---:|---:|---:|
| -O0 | 0.530 | 0.687 |
| -O2 | 1.668 | 3.060 |
| -O3 | 1.713 | 4.038 |
| -O3 -march=native | 1.769 | 4.688 |

M1 gains only x3.34 from -O0 to -O3 -march=native, while M2 gains x4.45 already
from -O0 to -O2: M2's contiguous inner loop vectorizes; M1's strided B access cannot.

## Cache-conflict sizes (Task 15, optional)

| n | time (s) | GFLOPS |
|---:|---:|---:|
| 1023 | 0.98 | 2.19 |
| 1024 | 8.31 | 0.26 |
| 1025 | 1.26 | 1.70 |

n = 1024 is x6.57 slower than its neighbours (cache conflict misses: at n = 1024
the row stride is 8192 B = power of two, so B's columns map to the same cache sets).

## Reproducibility (spot check)

| method | run 1 (s) | run 2 (s) | run 3 (s) | spread |
|---:|---:|---:|---:|---:|
| M2 | 0.558 | 0.481 | 0.489 | 16.1% |
| M4 | 0.042 | 0.038 | 0.038 | 11.7% |

## Key observations

- At n = 3000: M1 0.68 -> M2 4.18 -> M3 9.14 -> M4 52.6 GFLOPS;
  M2 is x6.2 over M1, M3 adds x2.2, OpenBLAS is x5.8 over M3.
- M6 (NumPy, 54.2 GFLOPS) tracks M4 (52.6): both are OpenBLAS underneath.
- At n = 300 the same algorithm is 58x faster in C++ (M1) than in Python (M5)
  (2.83 vs 0.0490 GFLOPS): the interpreter overhead dominates M5.

