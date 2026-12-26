# 3. Random walks on a cluster: 63× on 64 cores

The program from [project 2](../02-random-walk-openmp), moved to Shabyt, a Slurm cluster with two 32-core EPYC 7502
sockets per node.

| Threads | Time | Speedup | Efficiency |
|---:|---:|---:|---:|
| serial | 14.77 s | 1 | |
| 8 | 1.86 s | 7.9 | 99.2% |
| 32 | 0.465 s | 31.8 | 99.4% |
| 64 | 0.234 s | **63.2** | 98.7% |

![Scaling on the cluster and on the laptop](figures/a3_scaling.png)

Each walk lives in registers and barely touches memory, so the cores have nothing to fight over. Compare that with
the stencil in [project 4](../04-diffusion-mpi). Pinning threads close together or spread apart made little difference,
for the same reason.

A 40-job Slurm array then pushed the accuracy test to one million walks per run. The error keeps falling as N^(-1/2):

![RMS error against number of walks](results/sweep-10931/sweep_rmse.png)

## Run

The scripts target Shabyt's `CPU` partition and `GCC/14.3.0` module; edit the `#SBATCH` and `module` lines for yours.

```bash
mkdir -p logs bin
sbatch pilot.sh       # pick a problem size
sbatch scaling.sh     # 1 to 64 threads
sbatch binding.sh     # thread placement: unset, close, spread
sbatch sweep.sh       # 40-element job array
python3 test_part_b.py                                   # reproducibility test, runs anywhere
```
