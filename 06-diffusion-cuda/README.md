# 6. Diffusion on an H100

The stencil from [project 4](../04-diffusion-mpi), now with one GPU thread per cell.

![Time per step, MPI against H100](figures/a6_vs_mpi.png)

*"A4" in the figure is the MPI program of project 4.*

For a 4096² grid in double precision, one step takes 101 µs: **97× faster than one CPU core** and 1.3× faster than
128 cores on two nodes. That is 2648 GB/s, 79% of what the memory can deliver.

- **The naive kernel wins.** `step_tiled` copies each block's tile into shared memory first, the textbook
  optimisation. On the H100 it is 1.3× slower.
- **`float` is only 1.5× faster than `double`**, not 2×.
- **CPU and GPU agree in every bit** when built with `-fmad=false`. With fused multiply-add, 5234 cells differ by one
  ulp, the same number as on the CPU in project 4.

## Run

```bash
nvcc -O3 -arch=native diffusion.cu -o diffusion
./diffusion validate                  # exact solution, CPU comparison, equilibration
./diffusion bench 4096 naive 32 8     # grid, kernel, block size
./diffusion bench 4096 tiled 32 8
```

No GPU? `emu/run_emu.sh` compiles the same kernels for the CPU (one thread per CUDA thread, `std::barrier` for
`__syncthreads`) and compares them with the serial code bit for bit. It needs g++ 11 or newer.
