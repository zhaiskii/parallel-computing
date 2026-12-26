"""Question 9 and 13: the busiest and quietest hours, the slowest traffic, and the 10 most frequent routes.

    python week_routes.py LABEL [TRIPFILE]      e.g.  python week_routes.py taxi_2024-01 taxi_2024-01.bin

Reads how_LABEL.txt and od_LABEL.bin written by taxi.cu and taxi_zone_lookup.csv. With TRIPFILE it also gives the
mean distance and duration of the valid trips on each top route (NumPy on the CPU, the rules of valid()).
"""
import sys

import numpy as np
import pandas as pd

KMH = 1.609344
DAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
label = sys.argv[1]
zones = pd.read_csv('taxi_zone_lookup.csv', index_col='LocationID')


def when(k):
    return f'{DAYS[k // 24]} {k % 24:02d}-{k % 24 + 1:02d} h'


h, n, v = np.loadtxt(f'how_{label}.txt', unpack=True)
h = h.astype(int)
print(f'{label}: {int(n.sum())} trips; mean {n.mean():.0f} per bin')
for name, idx in (('most trips', np.argsort(n)[::-1][:5]), ('fewest trips', np.argsort(n)[:5]),
                  ('slowest', np.argsort(v)[:5]), ('fastest', np.argsort(v)[::-1][:5])):
    print(f'  {name:13s}', '; '.join(f'{when(k)}: {int(n[k])} trips, {v[k]:.1f} mph = {v[k] * KMH:.1f} km/h' for k in idx))
day = n.reshape(7, 24).sum(axis=1)
print('  trips per day of the week:', ', '.join(f'{d} {int(c)}' for d, c in zip(DAYS, day)))
wd = v.reshape(7, 24)[:5]
print(f'  weekdays 08-18 h mean speed {wd[:, 8:18].mean():.1f} mph = {wd[:, 8:18].mean() * KMH:.1f} km/h;'
      f' 02-05 h {wd[:, 2:5].mean():.1f} mph = {wd[:, 2:5].mean() * KMH:.1f} km/h')

od = np.fromfile(f'od_{label}.bin', np.uint32).reshape(266, 266)
idx = np.argsort(od, axis=None)[::-1][:10]
top = list(zip(*np.unravel_index(idx, od.shape)))
extra = {}
if len(sys.argv) > 2:
    with open(sys.argv[2], 'rb') as f:
        f.read(8)
        N = int(np.frombuffer(f.read(8), np.int64)[0])
        t, dur, dist, fare, zpu, zdo = [np.fromfile(f, dt, N) for dt in
                                        (np.int32, np.float32, np.float32, np.float32, np.int16, np.int16)]
    f32 = np.float32
    ok = ((t >= 0) & (t < 366 * 24 * 3600) & (dur >= 60) & (dur <= 4 * 3600) & (dist >= f32(0.1)) & (dist <= 100)
          & (dist <= f32(80) * dur / f32(3600)) & (fare > 0) & (fare <= 1000)
          & (zpu >= 1) & (zpu <= 263) & (zdo >= 1) & (zdo <= 263))
    key = zpu[ok].astype(np.int32) * 266 + zdo[ok]
    dv, uv, fv = dist[ok], dur[ok], fare[ok]
    for a, b in top:
        m = key == a * 266 + b
        extra[a, b] = f'  {dv[m].mean():5.2f} mi = {dv[m].mean() * KMH:4.1f} km, {uv[m].mean() / 60:4.1f} min, {fv[m].mean():5.2f} USD'
    print(f'  all valid trips: mean {dv.mean():.2f} mi = {dv.mean() * KMH:.1f} km, {uv.mean() / 60:.1f} min,'
          f' {fv.mean():.2f} USD; median {np.median(dv):.2f} mi')
print('10 most frequent routes:')
for a, b in top:
    print(f'{od[a, b]:8d}  {zones.Zone[a]:>32s} ({zones.Borough[a]}) -> {zones.Zone[b]} ({zones.Borough[b]})'
          + extra.get((a, b), ''))
