"""Facts about the data for questions 3 and 7, on the CPU with NumPy (no timing).

    python data_stats.py taxi_2024-01.bin

1. How many records each rule of valid() in taxi.cu rejects, with the worst examples.
2. How the valid trips are ordered in the file: this decides how many threads hit the same histogram bin at once.
"""
import sys

import numpy as np

NHOW, BS, THREADS = 168, 256, 8 * 132 * 256   # bins; threads per block; threads of the H100 grid (num_blocks() x BS)


def load(name):
    with open(name, 'rb') as f:
        assert f.read(4) == b'TAXI'
        f.read(4)
        n = int(np.frombuffer(f.read(8), np.int64)[0])
        return n, [np.fromfile(f, dt, n) for dt in (np.int32, np.float32, np.float32, np.float32, np.int16, np.int16)]


n, (t, dur, dist, fare, zpu, zdo) = load(sys.argv[1])
f32 = np.float32
rules = [
    ('pickup time not in 2024', (t < 0) | (t >= 366 * 24 * 3600)),
    ('duration < 1 min', dur < 60),
    ('  of which ends before it starts (duration < 0)', dur < 0),
    ('duration > 4 h', dur > 4 * 3600),
    ('distance < 0.1 mile', dist < f32(0.1)),
    ('distance > 100 miles', dist > 100),
    ('faster than 80 mph', dist > f32(80) * dur / f32(3600)),
    ('fare <= 0', fare <= 0),
    ('fare > 1000 USD', fare > 1000),
    ('zone unknown (264, 265) or out of range', (zpu < 1) | (zpu > 263) | (zdo < 1) | (zdo > 263)),
]
ok = ((t >= 0) & (t < 366 * 24 * 3600) & (dur >= 60) & (dur <= 4 * 3600) & (dist >= f32(0.1)) & (dist <= 100)
      & (dist <= f32(80) * dur / f32(3600)) & (fare > 0) & (fare <= 1000)
      & (zpu >= 1) & (zpu <= 263) & (zdo >= 1) & (zdo <= 263))
print(f'{n} records, {ok.sum()} valid ({100 * ok.mean():.2f} %), {n - ok.sum()} rejected')
print('rejected by each rule (a record can fail several):')
for name, bad in rules:
    print(f'  {name:48s} {bad.sum():9d}  {100 * bad.mean():6.2f} %')
t0 = np.datetime64('2024-01-01T00:00:00')
print('worst examples: earliest pickup', t0 + np.timedelta64(int(t.min()), 's'),
      '| longest distance %.0f miles' % dist.max(), '| lowest fare %.2f USD' % fare.min(),
      '| shortest duration %.0f s' % dur.min(), '| longest duration %.1f days' % (dur.max() / 86400))

# Order of the trips. Thread i of the grid-stride loop reads record i, i + THREADS, ... A warp reads 32
# consecutive records, so the histogram contention depends on how many different hours they contain.
h = np.where(ok, (t // 3600) % NHOW, -1)
hv = h[ok]
print(f'\nvalid trips per hour-of-week bin: mean {hv.size / NHOW:.0f}, min {np.bincount(hv, minlength=NHOW).min()},'
      f' max {np.bincount(hv, minlength=NHOW).max()}')
print(f'consecutive valid trips in the same bin: {100 * np.mean(hv[1:] == hv[:-1]):.1f} %;'
      f' pickup times non-decreasing: {100 * np.mean(np.diff(t[ok]) >= 0):.1f} %')


def distinct_bins(group):
    m = h[: h.size // group * group].reshape(-1, group)
    s = np.sort(m, axis=1)
    d = 1 + (np.diff(s, axis=1) != 0).sum(axis=1) - (s[:, 0] == -1)   # distinct bins, the -1 (invalid) not counted
    return d[d > 0]


for group, name in ((32, 'warp of 32 records'), (BS, 'block of 256 records'), (THREADS, f'{THREADS} records (one grid-stride step)')):
    d = distinct_bins(group)
    print(f'distinct bins per {name}: mean {d.mean():.2f}, median {np.median(d):.0f}'
          + (f', only one bin in {100 * np.mean(d == 1):.1f} % of them' if group <= BS else ''))
