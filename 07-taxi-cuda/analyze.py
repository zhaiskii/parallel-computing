#!/usr/bin/env python3
"""Tables and figures for the report, from the Slurm logs in results/irgetas/.

    python3 analyze.py [results_dir] [figures_dir]

Part B: the three runs of `./taxi month` in a7_51932.log. Part C: the RESULT lines of a7_51933.log (every
configuration three times). Week plots: how_taxi_2024-01_51932.txt and how_year_51933.txt.
Writes figures/tab_b.tex, tab_fare.tex, tab_c.tex (table rows), fig_week.pdf, fig_chunks.pdf (and .png),
and prints every number quoted in the report. Needs numpy and matplotlib.
"""
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RES = Path(sys.argv[1] if len(sys.argv) > 1 else 'results/irgetas')
FIG = Path(sys.argv[2] if len(sys.argv) > 2 else 'figures')
FIG.mkdir(exist_ok=True)
JOB_B, JOB_C = 51932, 51933
PEAK = 3352.0                    # GB/s, 2 x 2619 MHz x 5120 bit (assignment 6)
BLUE, ORANGE, INK, MUTED = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e'
KMH = 1.609344


def ms(values, d=3):
    m = st.mean(values)
    s = st.stdev(values) if len(values) > 1 else 0.0
    return f'{m:.{d}f} $\\pm$ {s:.{d}f}', m, s


# ------------------------------------------------------------------ Part B
log = (RES / f'a7_{JOB_B}.log').read_text()
runs = re.split(r'^=== Part B, run \d+$', log, flags=re.M)[1:]
runs[-1] = runs[-1].split('=== data facts')[0]
print(f'Part B: {len(runs)} runs in job {JOB_B}')
kern = defaultdict(list)
copy_ms, copy_bw, fare = [], [], defaultdict(list)
for r in runs:
    m = re.search(r'copy to the GPU: ([\d.]+) ms \(([\d.]+) GB/s', r)
    copy_ms.append(float(m[1])); copy_bw.append(float(m[2]))
    for name, t, bw in re.findall(r'^(k_\S+)\s+([\d.]+)\s+([\d.]+)$', r, re.M):
        kern[name].append(float(t))
    for way, val in re.findall(r'^  (CPU double|CPU float|GPU double|GPU float)\s+([\d.]+)', r, re.M):
        fare[way].append(float(val))
    assert r.count('-> OK') == 2, 'a Part B check failed'
nbytes = 2964624 * 20
print(f'  copy {ms(copy_ms, 2)[0]} ms, {ms(copy_bw, 1)[0]} GB/s; read bound {nbytes / PEAK / 1e3:.1f} us')
rows = []
for name, label in (('k_sum<float>', '\\texttt{k\\_sum<float>}'), ('k_sum<double>', '\\texttt{k\\_sum<double>}'),
                    ('k_hist_global', '\\texttt{k\\_hist\\_global}'), ('k_hist_shared', '\\texttt{k\\_hist\\_shared}'),
                    ('k_od', '\\texttt{k\\_od}')):
    txt, m, s = ms(kern[name])
    gbs = nbytes / (m * 1e-3) / 1e9
    rows.append(f'{label} & {txt} & {gbs:.0f} & {100 * gbs / PEAK:.0f} & {m * 1e3 / (nbytes / PEAK / 1e3):.1f} \\\\')
    print(f'  {name:14s} {txt} ms  {gbs:6.0f} GB/s  {100 * gbs / PEAK:4.0f} % of peak')
g, s_ = st.mean(kern['k_hist_global']), st.mean(kern['k_hist_shared'])
print(f'  global / shared = {g / s_:.1f}; sum of k_sum<double> + k_hist_shared + k_od = '
      f'{st.mean(kern["k_sum<double>"]) + s_ + st.mean(kern["k_od"]):.3f} ms')
(FIG / 'tab_b.tex').write_text('\n'.join(rows) + '\n')

def sci(x):
    if x == 0:
        return '0'
    m, e = f'{x:.1e}'.split('e')
    return f'{m}\\times10^{{{int(e)}}}'


ref = fare['CPU double'][0]
frows = []
for way in ('CPU double', 'CPU float', 'GPU double', 'GPU float'):
    vals = sorted(set(fare[way]), key=fare[way].index)          # distinct values, in the order of the runs
    total = f'{vals[0]:,.2f}'.replace(',', '\\,')          # run 1; the errors column lists every run
    errs = ', '.join(f'${v - ref:+.2f}$' for v in vals)
    rel = ', '.join(f'${sci((v - ref) / ref)}$' for v in vals)
    frows.append(f'{way} & {total} & {errs} & {rel} \\\\')
    print(f'  {way:10s} {fare[way]}  error {errs}  rel. {rel}')
(FIG / 'tab_fare.tex').write_text('\n'.join(frows) + '\n')

# ------------------------------------------------------------------ Part C
logc = (RES / f'a7_{JOB_C}.log').read_text()
res = defaultdict(lambda: defaultdict(list))
for c, s, mem, tc, tk, tb in re.findall(
        r'RESULT chunk=(\d+) streams=(\d+) (\w+) copy=([\d.]+) kernels=([\d.]+) both=([\d.]+)', logc):
    key = (int(c), int(s), mem)
    for k, v in (('copy', tc), ('kernels', tk), ('both', tb)):
        res[key][k].append(float(v))
assert logc.count('FAILED') == 0 and logc.count('-> OK') == sum(len(v['both']) for v in res.values())
cpu = [float(x) for x in re.findall(r'CPU \(1 core\): (\d+) ms', logc)]
print(f'\nPart C: {sum(len(v["both"]) for v in res.values())} runs in job {JOB_C}, all checks OK; '
      f'CPU year {ms(cpu, 0)[0]} ms')
gb = 41169720 * 20 / 1e9
crows = []
order = [(4194304, 1, 'pinned'), (4194304, 2, 'pinned'), (4194304, 4, 'pinned'), (4194304, 1, 'pageable'),
         (4194304, 4, 'pageable'), (65536, 1, 'pinned'), (65536, 4, 'pinned'), (262144, 4, 'pinned'),
         (1048576, 1, 'pinned'), (1048576, 4, 'pinned'), (16777216, 1, 'pinned'), (16777216, 4, 'pinned')]
for key in order:
    c, s, mem = key
    v = res[key]
    tc, tk, tb = (ms(v[k], 2) for k in ('copy', 'kernels', 'both'))
    crows.append(f'$2^{{{int(np.log2(c))}}}$ & {s} & {mem} & {tc[0]} & {tk[0]} & {tb[0]} & '
                 f'{tc[1] + tk[1]:.1f} & {max(tc[1], tk[1]):.1f} \\\\')
    print(f'  chunk 2^{int(np.log2(c)):2d} {s} {mem:8s} copy {tc[0]}  ({gb / tc[1] * 1e3:.1f} GB/s)  kernels {tk[0]}'
          f'  both {tb[0]}  (sum {tc[1] + tk[1]:.2f}, max {max(tc[1], tk[1]):.2f})')
(FIG / 'tab_c.tex').write_text('\n'.join(crows).replace('pageable', 'pageable').replace('$\\pm$', '$\\pm$') + '\n')

# chunk-size figure
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for s, color, mk in ((4, BLUE, 'o'), (1, ORANGE, 's')):
    keys = sorted(k for k in res if k[1] == s and k[2] == 'pinned')
    x = [k[0] for k in keys]
    ax.plot(x, [st.mean(res[k]['both']) for k in keys], color=color, marker=mk, ms=6, lw=2,
            label=f'{s} stream{"s" if s > 1 else ""}: copies and kernels')
    if s == 4:
        ax.plot(x, [st.mean(res[k]['copy']) for k in keys], color=MUTED, ls='--', lw=1.5, marker='.', label='copies only')
        ax.plot(x, [st.mean(res[k]['kernels']) for k in keys], color=MUTED, ls=':', lw=1.5, marker='.',
                label='kernels only (4 streams)')
ax.set_xscale('log', base=2)
ax.set_xlabel('chunk size [records]')
ax.set_ylabel('time for the year [ms]')
ax.set_ylim(0, None)
ax.grid(axis='y', color='#dddddd', lw=0.6)
ax.spines[['top', 'right']].set_visible(False)
ax.legend(frameon=False, fontsize=8)
ax.set_title(f'2024 (823 MB), pinned memory, H100 (Irgetas job {JOB_C})', fontsize=9, color=INK)
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(FIG / f'fig_chunks.{ext}', dpi=150)

# week figure: January and the year, share of trips and mean speed
DAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
for fname, label, color in ((f'how_taxi_2024-01_{JOB_B}.txt', 'January 2024', ORANGE),
                            (f'how_year_{JOB_C}.txt', 'all of 2024', BLUE)):
    h, n, v = np.loadtxt(RES / fname, unpack=True)
    ax[0].step(h, 100 * n / n.sum(), where='mid', color=color, lw=1.5, label=label)
    ax[1].plot(h, v * KMH, color=color, lw=1.5, label=label)
    print(f'  {label}: Pearson r of the trip shares with the other period computed below')
    if label == 'January 2024':
        jan = n / n.sum(), v * KMH
    else:
        print(f'  r(share Jan, year) = {np.corrcoef(jan[0], n / n.sum())[0, 1]:.3f}, '
              f'r(speed Jan, year) = {np.corrcoef(jan[1], v * KMH)[0, 1]:.3f}, '
              f'max |speed Jan - year| = {np.abs(jan[1] - v * KMH).max():.1f} km/h')
ax[0].set_ylabel('share of trips [%]')
ax[1].set_ylabel('mean speed [km/h]')
for a in ax:
    for d in range(1, 7):
        a.axvline(24 * d - 0.5, color='#bbbbbb', lw=0.6)
    a.spines[['top', 'right']].set_visible(False)
ax[0].legend(frameon=False, fontsize=8, loc='upper left')
ax[1].set_xticks(np.arange(12, 168, 24), DAYS)
ax[1].set_xlim(-0.5, 167.5)
ax[1].set_xlabel('hour of the week (New York time); each day 0-24 h')
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(FIG / f'fig_week.{ext}', dpi=150)
print('wrote', ', '.join(str(p) for p in sorted(FIG.iterdir())))
