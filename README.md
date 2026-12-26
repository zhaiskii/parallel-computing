# Parallel Computing: from a triple loop to an H100

Seven small projects that take the same question, *why is this slow?*, from one laptop core to a
CPU cluster to an NVIDIA H100. C++, OpenMP, MPI, CUDA, Slurm and some Python.
Every program is checked against a reference, and every number below comes from a run stored in this repo.

<p align="center">
  <img src="04-diffusion-mpi/figures/diffusion.gif" width="380" alt="Two hot squares diffusing on a periodic grid"><br>
  <em>Heat spreading on a periodic grid, computed by <a href="04-diffusion-mpi/diffusion.cpp">diffusion.cpp</a> with MPI</em>
</p>

## One problem, four machines

The same diffusion step on a 4096 × 4096 grid in double precision:

| Hardware | Time per step | Speedup |
|---|---:|---:|
| 1 CPU core (AMD EPYC 9684X) | 9.80 ms | 1× |
| 64 cores, one node, MPI | 0.189 ms | 52× |
| 128 cores, two nodes, MPI over InfiniBand | 0.130 ms | 75× |
| 1 NVIDIA H100, CUDA | 0.101 ms | **97×** |

## Projects

| # | Project | Tools | Main result |
|---|---|---|---|
| 1 | [Matrix multiply](01-matrix-multiply) | C++, BLAS, NumPy | Same O(n³) work, 78× apart: 0.68 GFLOPS for the textbook loop, 53 for OpenBLAS |
| 2 | [Random walks](02-random-walk-openmp) | OpenMP | Integer totals identical for every thread count and schedule tested |
| 3 | [Random walks on a cluster](03-random-walk-cluster) | OpenMP, Slurm | **63× on 64 cores** (98.7% efficiency) |
| 4 | [Diffusion](04-diffusion-mpi) | MPI | Matches the exact solution to 8 × 10⁻¹⁵; the field is byte-identical on 1, 2, 3, 4 and 7 processes |
| 5 | [Kazakhstan from space](05-satellite-ndvi-cuda) | CUDA | Vegetation map of 120 million pixels in **4.5 ms** on a T4 |
| 6 | [Diffusion on the GPU](06-diffusion-cuda) | CUDA | 2.65 TB/s, 79% of the H100's memory bandwidth |
| 7 | [A year of New York taxis](07-taxi-cuda) | CUDA streams, CuPy | **41 million trips in 15 ms**, copies included |

<p align="center">
  <img src="05-satellite-ndvi-cuda/figures/a5_maps.png" width="820" alt="NDVI maps of central Kazakhstan in June and July 2026, and the change between them"><br>
  <em>Project 5: the steppe in central Kazakhstan drying out between June and July 2026</em>
</p>

## What the measurements showed

- **More cores can do nothing.** On the 4096² grid, going from 4 to 8 MPI processes gave no speedup at all:
  they shared one chiplet's memory bandwidth. At 32 processes the data fit in L3 and efficiency jumped back to 99%.
- **The GPU was 55× faster, and it hardly mattered.** The satellite kernel beats a CPU core 55×, but with the
  copies to and from the card the whole job is only 1.1× faster.
- **Adding numbers is hard.** Summing 120 million floats into one `float` loses over 60% of the total.
  A tree reduction on the GPU is right to about 10⁻⁷.
- **The clever version lost.** The shared-memory tile, the classic stencil optimisation, is 1.3× *slower* than the
  naive kernel on an H100.
- **Atomics on one address are a queue.** Giving each block its own private histogram made it 13× faster on the
  taxi data and about 25× faster on the satellite data.

Projects 5 to 7 start with predictions written before any measurement, kept as they were, wrong ones included:
[5](05-satellite-ndvi-cuda/predictions.md), [6](06-diffusion-cuda/predictions.md), [7](07-taxi-cuda/predictions.md).

## Try it

Projects 1 to 4 run on a normal Linux laptop:

```bash
sudo apt install g++ make libopenblas-dev openmpi-bin libopenmpi-dev

cd 01-matrix-multiply && make && OPENBLAS_NUM_THREADS=1 ./compiled_code verify 1000
cd ../02-random-walk-openmp && python3 test_part_b.py
cd ../04-diffusion-mpi && make && mpirun -np 4 ./bin/diffusion N=100 steps=5000 D=0.1 init=mode
```

Projects 5 to 7 need an NVIDIA GPU and the CUDA toolkit; a free Google Colab T4 is enough for project 5.
Without a GPU, `06-diffusion-cuda/emu/run_emu.sh` runs project 6's kernels on the CPU and compares them bit for bit.

## Hardware

| Machine | Used in |
|---|---|
| Laptop, AMD Ryzen 7 4800H, 8 cores | 1, 2, 4 |
| Shabyt cluster, 2 × AMD EPYC 7502, 64 cores per node | 3 |
| Irgetas cluster, 2 × AMD EPYC 9684X, 192 cores per node, 200 Gb/s InfiniBand | 4 |
| Google Colab, NVIDIA T4 | 5 |
| Irgetas cluster, NVIDIA H100 80 GB | 6, 7 |

## Credits

Coursework for PHYS 421 Parallel Computing at Nazarbayev University, Fall 2026, taught by Sergiy Bubin and
Bekdaulet Shukirgaliyev, who designed the problems. Projects 5 to 7 grew from their MIT-licensed starter code.

**AI use.** The course allows AI tools and asks for disclosure. I used opencode (project 1), OpenAI Codex (2, 3)
and Claude Code (4 to 7) for code, scripts, plots and debugging. In projects 6 and 7 Claude Code wrote the GPU kernels.

Data: modified Copernicus Sentinel-2 data (2026) and the NYC Taxi & Limousine Commission trip records (2024).
Code is under the [MIT License](LICENSE).
