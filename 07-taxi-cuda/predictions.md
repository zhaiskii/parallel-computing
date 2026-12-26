# Assignment 7: predictions (written before any timing)

Sanzhar Mars, 21 November 2026. When this file was committed, no timing of any kind had been run for this
assignment: the kernels were not even written. The data files exist (made with `get_taxi.py` on the Irgetas login
node: January 2 964 624 records = 59.29 MB, the year 41 169 720 records = 823.4 MB). Platform for all measurements:
**Irgetas, partition `H100`, one NVIDIA H100 SXM5 80 GB** (the same GPUs as in assignment #6).

## Hardware numbers used

| | value | source |
|---|---|---|
| Peak memory bandwidth | **3352 GB/s** = 2 × 2619 MHz × 5120 bit / 8 (HBM3) | assignment #6, job 45424 |
| Host link | **PCIe 5.0 × 16**: 32 GT/s × 16 lanes × 128/130 / 8 = **63.0 GB/s** per direction | data sheet; the job will log `nvidia-smi -q` |
| Copies measured in assignment #6 (134 MB, host → device) | pinned **57.3 GB/s**, pageable **22–23 GB/s** | jobs 45424, 45425 |
| SMs | 132 → `num_blocks()` = 8 × 132 = 1056 blocks × 256 threads = 270 336 threads | |

## 2(a) Copy and one read of January

January is 2 964 624 records × 20 B (int32 + 3 float + 2 int16) = **59.29 MB**.

| | time |
|---|---|
| copy at the PCIe peak, 59.29 MB / 63.0 GB/s | 0.94 ms |
| copy from pinned memory (57.3 GB/s) | 1.03 ms |
| **copy as `run_month` does it: pageable memory (≈ 23 GB/s)** | **≈ 2.6 ms** |
| **one kernel that reads January once at the peak**, 59.29 MB / 3352 GB/s | **17.7 µs** |

The copy costs about 150 kernel passes over the same data (60 even from pinned memory). With a few µs of launch
overhead and ~85 % of the peak (as in assignment #6), I expect the simple kernels (`k_sum`) to take **≈ 25 µs**.

## 2(b) Global or shared histogram

About 2.8 M valid trips × 3 atomics (count, miles, hours) = **8.4 M atomic additions on only 3 × 168 = 504
addresses**. The records are in roughly chronological order, so in the grid-stride loop the 32 threads of a warp
read 32 consecutive trips that almost always fall into the **same** hour: all 32 atomics of the warp go to the
same address and are serialised in L2. At one moment the 270 336 threads cover ≈ 270 000 consecutive trips
≈ 2.8 days ≈ 70 hours, so only about 200 addresses are being hit by the whole GPU.

The shared version does the same atomics in each SM's own shared memory (132 SMs work on separate copies, with
low latency) and then only 1056 blocks × 504 = 0.53 M global atomics, spread over all bins.

**Prediction: the shared histogram is faster, by roughly 5×** (global ≈ 0.1–0.3 ms, shared ≈ 30–50 µs, close to the
time of reading the data). The OD kernel has 70 756 cells, so its 2.8 M atomics rarely collide; I expect it close
to `k_sum`, ≈ 30 µs.

## 2(c) Error of a float sum, one by one

Total ≈ 2.8 M × 18 USD ≈ **5.0 × 10⁷ USD**. A float has a 24-bit mantissa, so between 2²⁵ = 3.36 × 10⁷ and
2²⁶ = 6.71 × 10⁷ the spacing of floats is 2²⁵⁻²³ = **4 USD**. Every addition near the end is rounded to a multiple
of 4 USD, an error of up to **±2 USD per trip**, about 10 % of one fare.

| range of the running sum | spacing | additions in that range |
|---|---|---|
| 3.36 – 5.0 × 10⁷ | 4 USD | 0.94 M |
| 1.68 – 3.36 × 10⁷ | 2 USD | 0.93 M |
| 0.84 – 1.68 × 10⁷ | 1 USD | 0.47 M |
| below | ≤ 0.5 USD | 0.47 M |

- If the rounding errors were random (uniform, σ = spacing/√12):
  σ = √((0.94 M × 16 + 0.93 M × 4 + 0.47 M × 1 + …) / 12) ≈ **1.3 × 10³ USD**, relative **≈ 3 × 10⁻⁵**.
- If they all went the same way: 0.94 M × 2 + 0.93 M × 1 + 0.47 M × 0.5 + … ≈ **3 × 10⁶ USD**, 6 %.

Fares are quantised (3 USD + multiples of 0.70 USD, flat 70 USD from JFK), so the rounding is not random and the
error is biased. **I predict an error of 10³–10⁴ USD in the CPU float sum (10⁻⁵–10⁻⁴ relative).**

The GPU float sum should be far better: each thread adds only ≈ 10 fares (sums of ≈ 200 USD, spacing 1.5 × 10⁻⁵),
the tree adds numbers of equal size, and the final total is built from only 1056 block sums of ≈ 48 000 USD.
I expect a relative error of 10⁻⁷–10⁻⁶ there.

## Part C (question 10), written after Part B (job 51932) and before any Part C run

Inputs, all on the H100 of Irgetas:

- the year: 41 169 720 records × 20 B = **823.4 MB**;
- copy bandwidth from Part B (pageable, mean of 3 runs): (19.0 + 20.0 + 19.2) / 3 = **19.4 GB/s**; Part B does
  not measure pinned memory, so for pinned I use the **57.3 GB/s** of assignment #6 (same GPUs, same link);
- kernels per record from Part B: `k_sum<double>` 0.028 + `k_hist_shared` 0.134 + `k_od` 0.145 = 0.307 ms for
  2.965 M records, so for the year **T_k ≈ 0.307 × 41.17 / 2.965 = 4.3 ms**.

| | time |
|---|---|
| copy of the year, pageable: 823.4 MB / 19.4 GB/s | **T_c ≈ 42 ms** |
| copy of the year, pinned: 823.4 MB / 57.3 GB/s | **T_c ≈ 14.4 ms** (13.1 ms at the 63 GB/s peak) |
| kernels of the year | **T_k ≈ 4.3 ms** |

With chunks of 2²² records (10 chunks, 84 MB each; one chunk's kernels ≈ 0.43 ms, one chunk's copy ≈ 1.5 ms pinned):

| | 1 stream | 4 streams |
|---|---|---|
| pinned | T_c + T_k ≈ **18.7 ms** | max(T_c, T_k) + last chunk's kernels ≈ 14.4 + 0.4 ≈ **14.8 ms** |
| pageable | T_c + T_k ≈ **47 ms** | ≈ **43 ms**: a pageable copy is staged by the CPU and blocks it, so only the kernels of the previous chunk can overlap with it |

The pipeline is copy bound (T_c ≈ 3.4 T_k), so more streams can only hide the kernels: at best they save the 4.3 ms
of T_k, about 23 %. Two streams should already be enough for that.

Chunk size, with 4 streams and pinned memory:

- **2¹⁶ records (1.3 MB, 629 chunks)**: every chunk costs 6 copies and 3 kernel launches. With ≈ 5 µs per launch
  (the empty starter kernels took 5 µs per call in job 51932) that alone is 629 × 3 × 5 µs ≈ 9 ms, and copies of
  130–260 KB do not reach the full bandwidth. I expect ≈ **20 ms**, slower than 2²².
- **2²⁴ records (336 MB, 3 chunks)**: the first copy (≈ 6 ms) cannot overlap with any kernel and the last chunk's
  kernels (≈ 0.8 ms) run after all copies, so ≈ **15–16 ms**, a little slower than 2²².
- The best should be in between, around 2²⁰–2²², close to T_c ≈ 14.4 ms.
