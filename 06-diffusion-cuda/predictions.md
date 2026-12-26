# Assignment 6, Part A: predictions (written before any measurement)

Sanzhar Mars, 12 November 2026. No timing of any kind had been run when this file was committed; the
commit history shows it before the commits with results. Main platform: Google Colab, NVIDIA T4.

## Hardware numbers used

| | NVIDIA T4 (Colab, main) | NVIDIA H100 SXM5 (Irgetas, optional) |
|---|---|---|
| Peak memory bandwidth (data sheet) | **320 GB/s** (256-bit GDDR6) | 3.35 TB/s (HBM3) |
| Memory bandwidth reached on Colab in assignment #5 (NDVI kernel, streaming) | **214 GB/s** (67 % of peak) | – |
| L2 cache | 4 MB | 50 MB |
| FP64 units / FP32 units per SM | 2 / 64 (FP64 = 1/32 of FP32) | 64 / 128 (1/2) |
| SMs, boost clock | 40, 1.59 GHz | 132, 1.98 GHz |
| Host link (pageable / pinned, measured on Colab in assignment #5) | 4.6 GB/s / 12.3–13.4 GB/s | – |

## 1. Bytes per step

Each cell must be read at least once (`u`) and written once (`v`); the four neighbour reads can come from
caches. With `s` bytes per value: **bytes per step ≥ 2 N² s**.

| N | N² | double (s = 8) | float (s = 4) |
|---|---|---|---|
| 1024 | 1 048 576 | 2 × 1 048 576 × 8 = **16 777 216 B = 16.8 MB** | **8 388 608 B = 8.4 MB** |
| 4096 | 16 777 216 | 2 × 16 777 216 × 8 = **268 435 456 B = 268.4 MB** | **134 217 728 B = 134.2 MB** |

One field (`u` alone) is 8 MiB (N = 1024, double), 4 MiB (1024, float), 128 MiB (4096, double), 64 MiB
(4096, float). Only the float field of N = 1024 is as small as the 4 MB L2 of the T4, and `u` + `v` never fit,
so every step has to go to DRAM.

## 2. Time per step if limited only by memory bandwidth

t = bytes / bandwidth. "Bound" uses the 320 GB/s peak; "expected" uses the 214 GB/s that a streaming kernel
reached on the same Colab T4 in assignment #5.

| N, precision | bound (320 GB/s) | expected (214 GB/s) |
|---|---|---|
| 1024 double | 16.78 MB / 320 GB/s = **52.4 µs** | 16.78 / 214 = **78.4 µs** |
| 1024 float | **26.2 µs** | **39.2 µs** |
| 4096 double | 268.4 MB / 320 GB/s = **0.839 ms** | 268.4 / 214 = **1.254 ms** |
| 4096 float | **0.419 ms** | **0.627 ms** |

For N = 1024 a kernel launch costs a few µs, which is 5–10 % of a 40 µs float step: I expect the float/double
ratio to be below 2 there.

**Is the double kernel really memory bound on a T4?** One update is 7 floating-point operations
(3 additions of neighbours, 4·c, the subtraction, ×D, +c). The compiler turns them into 3 DADD + 2 DFMA = 5 FP64
instructions (5 DADD + 2 DMUL = 7 with `-fmad=false`; counted with `cuobjdump -sass`, which compiles but does not run
anything). A T4 issues 40 SMs × 2 FP64 units × 1.59 GHz = 127 G FP64 instructions/s, so N = 4096 needs
16.78 M × 5 / 127 G = **0.66 ms** of FP64 work per step (0.92 ms without FMA). This is below the 1.25 ms
memory time but of the same order: **double on the T4 should be memory bound, but not by a wide margin**.
Without FMA it could become partly compute bound. Float uses the 64 FP32 units per SM (32× more) and stays far
from that limit.

## 3. Comparison with my assignment #4 times

Assignment #4, Irgetas partition `ZEN4` (2 × AMD EPYC 9684X, 192 cores, L3 2.3 GiB), jobs 33846 and 33847,
fastest of three repetitions, double precision:

| N | P = 1 | best on one node | P = 128 (2 nodes) |
|---|---|---|---|
| 1024 | 0.381 ms | 0.0240 ms (P = 32) | 0.0235 ms |
| 4096 | 9.80 ms | 0.189 ms (P = 64) | 0.130 ms |

Predicted speedup of the T4 (double, expected time / bound time) = t(A4) / t(GPU):

| N | over P = 1 | over best node | over P = 128 |
|---|---|---|---|
| 1024 | 0.381 / 0.0784 = **4.9×** (7.3× at peak) | 0.0240 / 0.0784 = **0.31×** (0.46×) | **0.30×** (0.45×) |
| 4096 | 9.80 / 1.254 = **7.8×** (11.7× at peak) | 0.189 / 1.254 = **0.15×** (0.23×) | **0.10×** (0.15×) |

So I predict that **one T4 is 5–8 times faster than one EPYC core but 3–7 times slower than a full Irgetas
node**. The reason is the node, not the GPU: in assignment #4 the 64-rank run moved 268 MB per step in 0.189 ms,
an effective 1.4 TB/s, because the field fits in the 96 MiB L3 slices of the CCDs. A T4 has 320 GB/s at most.
(For the optional H100, 268.4 MB / 3.35 TB/s = 80 µs: about 2.4× faster than the best node.)

## 4. Other expectations

- **Float vs double:** 2× (half the bytes). For N = 1024 less than 2× because of the launch overhead.
- **Tiled vs naive:** about the same, perhaps a little slower. The four extra reads of the naive kernel hit L1/L2,
  not DRAM, so the tile does not reduce DRAM traffic; it adds 340/256 = 1.33 loads per cell, index arithmetic
  and a `__syncthreads()`.
- **Checks (question 8):** one check reads the field once (8.4 MB for N = 1024 double, ≈ 40–80 µs), launches a
  kernel and copies 2 × 240 doubles back, with the host waiting each time. I expect ≈ 0.1 ms per check: about
  +5–10 % with a check every 20 steps, and roughly 2–3× slower with a check every step.
- **Copies (question 13):** one N = 4096 double field is 134.2 MB. Pageable: 134.2 MB / 4.6 GB/s = 29 ms per
  direction ≈ 23 steps; pinned: 134.2 / 12.5 = 11 ms ≈ 9 steps.
- **`-fmad=false`:** no change for float. For double, perhaps a few percent slower if the FP64 units come close to
  the limit (0.92 ms of FP64 work vs 1.25 ms memory time).
