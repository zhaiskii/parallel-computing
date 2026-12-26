#!/bin/bash
# CPU emulation of the kernels in ../diffusion.cu (no GPU needed): one block at a time, one std::thread per CUDA
# thread, std::barrier for __syncthreads(). Checks the index logic of step_naive and step_tiled bit for bit against
# cpu_step (no FMA on the host) for awkward N and block shapes, and block_stats against a direct loop.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
sed -n '/^constexpr int SB/,/provided: the driver/p' ../diffusion.cu \
  | sed -e 's/extern __shared__ unsigned char smem\[\];/extern unsigned char smem[];/' -e 's/__shared__ double/static double/' > kernels.inc
g++ -std=c++20 -O2 -pthread emu_kernels.cpp -o emu_kernels
./emu_kernels
rm -f kernels.inc emu_kernels
