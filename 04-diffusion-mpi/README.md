# 4. Diffusion with MPI

A 2D periodic grid advanced with the five-point stencil. Each process owns a strip of rows and swaps its edge rows
with its neighbours before every step (`MPI_Sendrecv`).

<p align="center"><img src="figures/diffusion.gif" width="320" alt="Two hot squares diffusing"></p>

**Is it right?** It matches the exact solution to 7.9 × 10⁻¹⁵ after 5000 steps, and the field is byte-identical on
1, 2, 3, 4 and 7 processes.

**Is it fast?** On Irgetas (EPYC 9684X):

| Processes | Speedup, N = 1024 | Speedup, N = 4096 |
|---:|---:|---:|
| 4 | 3.8 | 2.0 |
| 8 | 6.6 | 2.0 |
| 16 | 10.6 | 7.5 |
| 32 | 15.9 | 31.6 |
| 64 | 15.3 | 51.8 |
| 128 (two nodes) | 16.2 | 75.4 |

![Strong scaling](figures/a4_scaling_irgetas.png)

- **Small grid: communication wins.** At 64 processes, 78% of the time is halo exchange, mostly waiting for neighbours.
- **Large grid: memory wins, then loses.** Up to 8 processes share one chiplet's memory bandwidth, so adding cores
  does nothing. From 32 processes the data fits in L3 and scaling comes back.
- **Compiler flags change the last bit.** `-O0` and `-O3 -march=native` differ in 5234 cells by one ulp. The cause is
  fused multiply-add: `-ffp-contract=off` makes them identical again.

`pingpong.cpp` measures the network: 0.15 µs and 22 GB/s inside a node, 1.8 µs and 21 GB/s between nodes.

## Run

```bash
make
mpirun -np 4 ./bin/diffusion N=512 steps=50000 D=0.1 init=squares
mpirun -np 2 ./bin/pingpong
./run_part_a.sh          # every correctness check
python3 make_gif.py      # the animation above, needs numpy, matplotlib, pillow
```

`pilot.sh`, `scaling_one_node.sh` and `two_nodes.sh` are the Slurm jobs. Details of the checks:
[`results/part_a/FINDINGS.md`](results/part_a/FINDINGS.md).
