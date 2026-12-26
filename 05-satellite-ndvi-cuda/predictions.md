# Assignment 5, Part A: predictions (written before any measurement)

Sanzhar Mars, 31 October 2026. Tile **41UQQ** (66.35°E, 49.21°N), dates 2026-06-03 and 2026-07-13.
No timing of any kind had been run when this file was committed; the commit history shows it
before the commits with `results*.csv`.

## What moves

One band is W × H = 10980 × 10980 = **120 560 400 pixels** (n).

| Transfer | Bytes per pixel | Bytes |
|---|---|---|
| Host → device, two `uint16` bands | 2 × 2 = 4 | 482 241 600 B = 0.482 GB |
| NDVI kernel: read two bands, write one `float` | 4 + 4 = 8 | 964 483 200 B = 0.964 GB |
| Device → host, `float32` NDVI | 4 | 482 241 600 B = 0.482 GB |
| Device → host, `__half` NDVI (Part E) | 2 | 241 120 800 B = 0.241 GB |
| Device → host, `int8` NDVI (Part E) | 1 | 120 560 400 B = 0.121 GB |

The arithmetic per pixel is a few flops (two subtractions, an addition, one division), so at
~1 flop per 4 bytes the kernel is far below any GPU's flop/byte balance (T4: 8.1 TFLOP/s / 320 GB/s
≈ 25 flop/B). **The kernel must be memory-bandwidth bound**, and the copies are bound by the PCIe link.

## Hardware numbers used (vendor data sheets)

| GPU | Memory bandwidth | Host link | Link peak per direction |
|---|---|---|---|
| NVIDIA T4 (Colab, main platform) | 320 GB/s (256-bit GDDR6, 10 Gb/s) | PCIe 3.0 x16 | 8 GT/s × 16 × 128/130 / 8 = 15.75 GB/s |
| NVIDIA H100 SXM5 80 GB (Irgetas, optional) | 3.35 TB/s (HBM3) | PCIe 5.0 x16 | 32 GT/s × 16 × 128/130 / 8 = 63.0 GB/s |
| NVIDIA H100 PCIe 80 GB (if Irgetas has this variant) | 2.0 TB/s (HBM2e) | PCIe 5.0 x16 | 63.0 GB/s |

Irgetas does not publish which H100 variant it has; the SM count printed by the program decides it
(132 SMs = SXM5, 114 SMs = PCIe).

## Predictions

"Bound" is bytes / peak. "Expected" is my estimate of what will actually be measured, with the
assumptions stated below the table.

### T4 (Colab)

| Step | Bound | Expected |
|---|---|---|
| H2D, two bands | 0.482 GB / 15.75 GB/s = **30.6 ms** | **60 ms** (≈ 8 GB/s, pageable) |
| NDVI kernel | 0.964 GB / 320 GB/s = **3.0 ms** | **3.9 ms** (≈ 250 GB/s, 78% of peak) |
| D2H, `float32` | 0.482 GB / 15.75 GB/s = **30.6 ms** | **60 ms** (≈ 8 GB/s, pageable) |
| End to end (H2D + kernel + D2H) | 64 ms | **124 ms** |
| D2H, `__half` / `int8` | 15.3 / 7.7 ms | 30 / 15 ms |
| Sum reduction and histogram v2 (read 0.482 GB of `float`) | 1.5 ms | ≈ 2 ms each |
| Histogram v1 (one global atomic per pixel) | — | ≈ 25 ms (see below) |
| CPU, one core, NDVI of the whole tile | — | ≈ 400 ms |

### H100 (Irgetas, only if the job runs)

| Step | Bound (SXM5 / PCIe) | Expected |
|---|---|---|
| H2D, two bands | 0.482 GB / 63 GB/s = 7.7 ms | ≈ 24 ms (≈ 20 GB/s, pageable) |
| NDVI kernel | 0.964 GB / 3.35 TB/s = 0.29 ms; / 2.0 TB/s = 0.48 ms | ≈ 0.35 ms / 0.55 ms |
| D2H, `float32` | 7.7 ms | ≈ 24 ms |

## Reasoning behind the "expected" column

- **Copies.** The starter code copies from `std::vector`, that is from *pageable* host memory. The
  driver cannot DMA from pageable memory directly: it copies chunks into a pinned staging buffer
  with the CPU and DMAs from there. The CPU memcpy on a shared Colab Xeon (≈ 8–10 GB/s for one
  thread) is then the bottleneck rather than the 15.75 GB/s link, so I expect about half the link
  peak. With pinned memory (`cudaMallocHost`) I expect ≈ 12 GB/s, i.e. ≈ 40 ms, and I will measure
  that too to test this explanation.
- **Kernel.** A streaming kernel with perfectly coalesced loads usually reaches 75–90% of the
  data-sheet bandwidth. Each thread reads only 2 bytes per band, which gives smaller memory
  transactions per load instruction than 4- or 16-byte loads, so I take the lower end, ~78%.
- **Who wins.** On the T4 the two copies (≈ 120 ms) should take ~30 times longer than the kernel
  (≈ 4 ms). The kernel should be ~100 times faster than one CPU core (400 ms / 3.9 ms), but end to
  end the GPU should be only ≈ 3 times faster (400 ms / 124 ms), because PCIe bandwidth is ~20 times
  lower than GPU memory bandwidth.
- **CPU time.** One core does ~10 operations per pixel including a division (several cycles of
  throughput when not vectorised) at ≈ 2.2 GHz: 1.2 × 10⁸ × ~7 cycles / 2.2 GHz ≈ 0.4 s.
- **Histogram v1.** Steppe in early summer should have most valid pixels in 2–3 bins
  (NDVI 0.1–0.4). Atomics to the same address are serialised in the L2 cache, so 1.2 × 10⁸ atomics
  on ~3 hot addresses at roughly one atomic per clock (≈ 1.6 GHz) per address gives
  1.2 × 10⁸ / (3 × 1.6 × 10⁹ s⁻¹) ≈ 25 ms, an order of magnitude slower than the memory bound.
  The shared-memory version moves the contention into each SM, where atomics are much cheaper, and
  should run close to the memory bound.
