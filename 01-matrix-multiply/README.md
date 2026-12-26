# 1. Matrix multiply: same maths, 78× apart

Six ways to compute C = AB in double precision on one core of a Ryzen 7 4800H.

| Method | GFLOPS at n = 3000 |
|---|---:|
| Python loops (n ≤ 300) | 0.05 |
| Textbook i-j-k loop | 0.68 |
| Reordered i-k-j loop | 4.18 |
| Cache-blocked, block 176 | 9.14 |
| OpenBLAS `dgemm` | 52.6 |
| NumPy | 54.2 |

Theoretical peak: 46.4 GFLOPS at the base clock, 68.8 at full boost.

![GFLOPS against matrix size](results/figs/gflops_vs_n.png)

The textbook loop walks down a column of B, so it misses the cache on nearly every step and gets slower as n grows.
Swapping two loops fixes the access order. Blocking keeps the working set in L2: the rule 3 × 8 n_b² ≤ 512 KiB
predicts n_b ≈ 148, and the measured best is 176 on a broad plateau.

## Run

```bash
make
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one core, or BLAS will use them all
./compiled_code verify 1000                       # every method against BLAS
./compiled_code bench 3 100 3000 100 176          # method, n from, to, step, block size
python3 interpreted_code.py verify 300            # the two Python methods, needs numpy
```

`compiled_code.cpp` holds methods 1 to 4 and `interpreted_code.py` methods 5 and 6.
All measurements: [`results/RESULTS.md`](results/RESULTS.md).
