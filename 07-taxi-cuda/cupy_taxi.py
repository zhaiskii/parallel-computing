"""Part D (question 14): the same analysis with CuPy. load() and valid() are the given notebook cells.

    python cupy_taxi.py taxi_2024-01.bin

It needs the outputs of `./taxi month taxi_2024-01.bin` (how_taxi_2024-01.txt, od_taxi_2024-01.bin) for the check.
"""
import os
import sys
import time

import cupy as cp
import numpy as np
from cupyx.profiler import benchmark

name = sys.argv[1] if len(sys.argv) > 1 else 'taxi_2024-01.bin'
label = os.path.basename(name).split('.')[0]


def load(name):
    with open(name, 'rb') as f:
        assert f.read(4) == b'TAXI'
        f.read(4)
        n = int(np.frombuffer(f.read(8), np.int64)[0])
        return [cp.asarray(np.fromfile(f, dt, n)) for dt in (np.int32, np.float32, np.float32, np.float32, np.int16, np.int16)]


def valid(t, dur, dist, fare, zpu, zdo):          # the same rules as valid() in taxi.cu
    return ((t >= 0) & (t < 366 * 24 * 3600) & (dur >= 60) & (dur <= 4 * 3600) & (dist >= 0.1) & (dist <= 100)
            & (dist <= 80 * dur / 3600) & (fare > 0) & (fare <= 1000) & (zpu >= 1) & (zpu <= 263) & (zdo >= 1) & (zdo <= 263))


print('cupy', cp.__version__, 'on', cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
t0 = time.perf_counter()
t, dur, dist, fare, zpu, zdo = load(name)
cp.cuda.Device().synchronize()
print(f'load (read the file + copy to the GPU): {1e3 * (time.perf_counter() - t0):.1f} ms')


def analyse():
    ok = valid(t, dur, dist, fare, zpu, zdo)
    count = int(ok.sum())
    total = float(fare[ok].sum(dtype=cp.float64))
    hist = cp.bincount((t[ok] // 3600) % 168, minlength=168)
    od = cp.bincount(zpu[ok].astype(cp.int32) * 266 + zdo[ok], minlength=266 * 266)   # int16 * 266 would overflow
    return count, total, hist, od


count, total, hist, od = analyse()
print(count, f'{total:.2f}')
print('histogram same as taxi.cu:', np.array_equal(cp.asnumpy(hist), np.loadtxt(f'how_{label}.txt', usecols=1)))
print('OD same as taxi.cu:', np.array_equal(cp.asnumpy(od), np.fromfile(f'od_{label}.bin', np.uint32)))
print(benchmark(analyse, n_repeat=20))
