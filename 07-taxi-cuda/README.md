# 7. A year of New York taxis in 15 ms

All 41.2 million yellow-taxi trips of 2024 (823 MB): cleaned, counted, summed and binned on one H100.

![Trips and mean speed by hour of the week](figures/fig_week.png)

- **The whole year takes 15.0 ms**, copies included: 13.7× faster than one CPU core.
- **Streams hide the kernels.** The data goes through the GPU in chunks. With one stream, copies and kernels take
  turns (18.2 ms). With two, a chunk is processed while the next one is copied, and only the copy time is left.
- **Pinned memory** makes the copies 2.4× faster.
- **Shared-memory histogram: 13× faster** than global atomics. Trips are nearly in time order, so in 79% of the warps
  every thread hits the same bin.
- **CuPy** gives the same answers in 6 lines of Python, 4.7× slower than the CUDA kernels.

Every count matches the CPU reference exactly.

## Run

```bash
pip install numpy pandas pyarrow
python3 get_taxi.py 1                    # January, 59 MB; use "year" for all of 2024
nvcc -O3 -arch=native taxi.cu -o taxi
./taxi month taxi_2024-01.bin
./taxi year taxi_2024.bin 4194304 4      # chunks of 4M trips, 4 streams
python3 cupy_taxi.py taxi_2024-01.bin    # needs cupy, run after "taxi month"
```

Data: NYC Taxi & Limousine Commission trip records.
