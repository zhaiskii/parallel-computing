#!/usr/bin/env python3
"""Figures, tables and LaTeX number macros for the report, from the program outputs in results/irgetas/.

Usage:  python3 plot_results.py [results_dir] [figures_dir]
  results_dir (default results/irgetas): the *.txt files written by run_irgetas.slurm: environment, info, validate_fma,
      validate_nofma, bench_fma, bench_nofma, checks, floatmode, copy, blocks.
  figures_dir (default figures): a6_bandwidth and a6_vs_mpi (.pdf and .png), numbers.tex (one macro per number
      quoted in the report), tab_perf.tex, tab_equil.tex, tab_blocks.tex, tab_vs_mpi.tex.
Every macro is always defined (as ?? when its data is missing), so the report compiles at any stage.
Needs numpy and matplotlib.
"""
import os
import re
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES = sys.argv[1] if len(sys.argv) > 1 else "results/irgetas"
FIG = sys.argv[2] if len(sys.argv) > 2 else "figures"
PEAK = {"Tesla T4": 320.0, "NVIDIA H100 80GB HBM3": 3350.0, "NVIDIA H100 PCIe": 2000.0,
        "NVIDIA H100 NVL": 3900.0}   # GB/s, data sheets
A5_BW = 214.0          # GB/s reached by the streaming NDVI kernel on the Colab T4 in assignment 5
# Assignment 4 (Irgetas ZEN4, jobs 33846 and 33847, fastest of 3 repetitions), ms per step, double precision.
A4 = {1024: {"P=1": 0.3806, "best node": 0.0240, "P=128": 0.0235},
      4096: {"P=1": 9.7969, "best node": 0.1892, "P=128": 0.1299}}
A4_BEST_P = {1024: 32, 4096: 64}
A4_EQ = {32: (1840, 1.184238e-15), 64: (7300, 2.960595e-15), 128: (29180, 5.477100e-15), 256: (116680, 1.213844e-14)}
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"   # dataviz reference palette, light mode

macros = {}
os.makedirs(FIG, exist_ok=True)


def text(name):
    path = os.path.join(RES, name + ".txt")
    return open(path).read() if os.path.exists(path) else ""


def M(name, value):
    macros[name] = value


def sci(x, d=2):
    """1.234e-15 -> 1.23 \\times 10^{-15} (for math mode)."""
    m, e = f"{x:.{d}e}".split("e")
    return rf"{m} \times 10^{{{int(e)}}}"


def pm(m, s, d):
    return rf"{m:.{d}f} \pm {s:.{d}f}"


# ---------------------------------------------------------------- platform
env, info = text("environment"), text("info")
g = re.search(r"^name (.+)$", info, re.M)
gpu = g.group(1).strip() if g else "??"
peak = PEAK.get(gpu, float("nan"))
short = "T4" if "T4" in gpu else ("H100" if "H100" in gpu else gpu)
M("gpuName", gpu)
M("gpuShort", short)


def pred(n, p):
    """predictions.md: 2 N^2 s bytes at 214 GB/s (measured in A5) on the T4, at the data-sheet peak otherwise; ms."""
    return 2 * n * n * (8 if p == "double" else 4) / ((A5_BW if short == "T4" else peak) * 1e9) * 1e3


M("gpuPeak", f"{peak:.0f}")
for key, pat in {"gpuSMs": r"^SMs (\d+)", "gpuMem": r"global memory ([\d.]+) GiB", "gpuLtwo": r"L2 cache ([\d.]+) MiB",
                 "gpuShSM": r"shared memory per SM (\d+) KiB", "gpuShBlock": r"per block (\d+) KiB",
                 "gpuClock": r"max SM clock (\d+) MHz", "gpuMemClock": r"memory clock (\d+) MHz",
                 "gpuBus": r"bus (\d+) bit", "gpuBWcalc": r"= ([\d.]+) GB/s", "cudaDriverAPI": r"driver API ([\d.]+)",
                 "cudaRuntime": r"runtime ([\d.]+)"}.items():
    m = re.search(pat, info, re.M)
    M(key, m.group(1) if m else "??")
m = re.search(r"compute capability ([\d.]+)", " ".join(text(n) for n in ("validate_fma", "bench_fma")))
M("gpuCC", m.group(1) if m else "??")
m = re.search(r"(?:Driver|KMD) Version: ([\d.]+)", env)
M("driverVersion", m.group(1) if m else "??")
m = re.search(r"release ([\d.]+), (V[\d.]+)", env)
M("nvccVersion", f"{m.group(1)} ({m.group(2)})" if m else "??")
m = re.search(r"^g\+\+ \(.*?\) ([\d.]+)", env, re.M)
M("gxxVersion", m.group(1) if m else "??")
m = re.search(r"Model name:\s+(.+)", env)
M("hostCPU", m.group(1).strip().replace("(R)", "").replace("(TM)", "").replace("  ", " ") if m else "??")
m = re.search(r"^(\w{3} \w{3} +\d+ [\d:]+(?: [AP]M)? \w+ \d{4})", env, re.M)
M("runDate", m.group(1) if m else "??")
m = re.search(r"Slurm job (\d+) on (\S+)", env)
M("jobID", m.group(1) if m else "??"); M("jobNode", m.group(2).split(".")[0] if m else "??")


# ---------------------------------------------------------------- validate (questions 4-7)
def validate(t, sfx):
    for k in ("naive", "tiled"):
        m = re.search(rf"mode N=100, 5000 steps, {k}: max \|u - exact\| = (\S+)", t)
        M(f"exact{k.title()}{sfx}", sci(float(m.group(1))) if m else "??")
        m = re.search(rf"GPU {k}: cells different from the CPU = (\d+) of (\d+), max difference = (\S+), GPU sum = (\S+)", t)
        M(f"ndiff{k.title()}{sfx}", f"{int(m.group(1)):,}".replace(",", r"\,") if m else "??")
        M(f"maxdiff{k.title()}{sfx}", (sci(float(m.group(3))) if float(m.group(3)) > 0 else "0") if m else "??")
        M(f"gsum{k.title()}{sfx}", m.group(4) if m else "??")
    m = re.search(r"CPU sum = (\S+)", t)
    M(f"cpuSum{sfx}", m.group(1) if m else "??")


vf, vn = text("validate_fma"), text("validate_nofma")
validate(vf, "")
validate(vn, "NF")
eq = {int(n): (int(t), float(r), float(d)) for n, t, r, d in
      re.findall(r"equilibration N=\s*(\d+): t_eq =\s*(\d+), t_eq/N\^2 = (\S+), max \|M\(t\)-M\(0\)\|/M\(0\) = (\S+)", vf)}
rows = []
for n in (32, 64, 128, 256):
    a4t, a4d = A4_EQ[n]
    if n in eq:
        t, r, d = eq[n]
        rows.append(rf"{n} & \num{{{t}}} & {r:.4f} & \num{{{a4t}}} & {'yes' if t == a4t else 'no'} & "
                    rf"${sci(d, 1) if d > 0 else '0'}$ & ${sci(a4d, 1)}$ \\")
    else:
        rows.append(rf"{n} & ?? & ?? & \num{{{a4t}}} & ?? & ?? & ${sci(a4d, 1)}$ \\")
open(f"{FIG}/tab_equil.tex", "w").write("\n".join(rows) + "\n")
M("teqAllEqual", "??" if len(eq) < 4 else ("yes" if all(eq[n][0] == A4_EQ[n][0] for n in eq) else "no"))


# ---------------------------------------------------------------- benchmarks (questions 9-12)
BENCH = re.compile(r"N=(\d+) (double|float) (naive|tiled) (\d+)x(\d+): ([\d.]+) \+- ([\d.]+) ms/step")


def bench_lines(t):
    return [(int(n), p, k, int(bx), int(by), float(m), float(s)) for n, p, k, bx, by, m, s in BENCH.findall(t)]


def summarize(lines):
    """{(N, prec, kernel): (median-round mean, its sd, spread of the round means in %, rounds)} for 32 x 8 blocks."""
    by = {}
    for n, p, k, bx, by_, m, s in lines:
        if (bx, by_) == (32, 8):
            by.setdefault((n, p, k), []).append((m, s))
    out = {}
    for key, runs in by.items():
        runs_sorted = sorted(runs)
        m, s = runs_sorted[(len(runs) - 1) // 2]
        spread = 100 * (runs_sorted[-1][0] - runs_sorted[0][0]) / m if len(runs) > 1 else 0.0
        out[key] = (m, s, spread, len(runs))
    return out


fma, nofma = summarize(bench_lines(text("bench_fma"))), summarize(bench_lines(text("bench_nofma")))


def bw(n, p, ms):
    return 2 * n * n * (8 if p == "double" else 4) / (ms * 1e-3) / 1e9


rows = []
for n in (1024, 4096):
    for p in ("double", "float"):
        for k in ("naive", "tiled"):
            tag = f"{'A' if n == 1024 else 'B'}{p[0]}{k[0]}"          # e.g. Adn = N=1024 double naive
            if (n, p, k) in fma:
                m, s, spread, r = fma[(n, p, k)]
                b = bw(n, p, m)
                M(f"t{tag}", pm(1e3 * m, 1e3 * s, 2)); M(f"bw{tag}", f"{b:.0f}"); M(f"pc{tag}", f"{100 * b / peak:.0f}")
                M(f"gc{tag}", f"{n * n / (m * 1e-3) / 1e9:.1f}")
                nf = nofma.get((n, p, k))
                M(f"nf{tag}", f"{nf[0] / m:.2f}" if nf else "??")
                rows.append(rf"{n} & {p} & {k} & ${pm(1e3 * m, 1e3 * s, 2)}$ & {spread:.1f} & {b:.0f} & {100 * b / peak:.0f} & "
                            rf"{n * n / (m * 1e-3) / 1e9:.1f} & {1e3 * pred(n, p):.1f} & "
                            rf"{(f'{1e3 * nf[0]:.2f}' if nf else '??')} \\")
            else:
                for pre in ("t", "bw", "pc", "gc", "nf"):
                    M(f"{pre}{tag}", "??")
                rows.append(rf"{n} & {p} & {k} & ?? & ?? & ?? & ?? & ?? & {1e3 * pred(n, p):.1f} & ?? \\")
        if p == "double":
            rows.append(r"\addlinespace")
    if n == 1024:
        rows.append(r"\midrule")
open(f"{FIG}/tab_perf.tex", "w").write("\n".join(rows) + "\n")
for n in (1024, 4096):
    for k in ("naive", "tiled"):
        d, f = fma.get((n, "double", k)), fma.get((n, "float", k))
        M(f"fd{'A' if n == 1024 else 'B'}{k[0]}", f"{d[0] / f[0]:.2f}" if d and f else "??")
    d_n, d_t = fma.get((n, "double", "naive")), fma.get((n, "double", "tiled"))
    for p in ("double", "float"):
        a, b = fma.get((n, p, "naive")), fma.get((n, p, "tiled"))
        M(f"tn{'A' if n == 1024 else 'B'}{p[0]}", f"{b[0] / a[0]:.2f}" if a and b else "??")   # tiled / naive
# N = 1024 naive: t = t0 + bytes / B from the double and the float time gives a fixed cost per step t0 and the
# bandwidth B at which the extra bytes of double move (both fields fit in the L2 of an H100).
d, f = fma.get((1024, "double", "naive")), fma.get((1024, "float", "naive"))
if d and f:
    B = (2 * 1024 ** 2 * 4) / ((d[0] - f[0]) * 1e-3)
    M("ovhA", f"{f[0] * 1e3 - 2 * 1024 ** 2 * 4 / B * 1e6:.1f}"); M("ovhBW", f"{B / 1e12:.1f}")
else:
    M("ovhA", "??"); M("ovhBW", "??")
all_spreads = [v[2] for v in fma.values()]
M("spreadMax", f"{max(all_spreads):.1f}" if all_spreads else "??")
sdrel = [v[1] / v[0] * 100 for v in fma.values()]
M("sdMax", f"{max(sdrel):.1f}" if sdrel else "??")
m = re.search(r"SM clock during the benchmark: min (\d+), median ([\d.]+), max (\d+) MHz", text("bench_fma"))
M("clkMin", m.group(1) if m else "??"); M("clkMed", f"{float(m.group(2)):.0f}" if m else "??")
M("clkMax", m.group(3) if m else "??")

# block shapes, N = 4096 (extra for question 10)
blk = {}
for n, p, k, bx, by_, m, s in bench_lines(text("blocks")):
    blk[(bx, by_, p, k)] = (m, s)
shapes = []
for (bx, by_, p, k) in blk:
    if (bx, by_) not in shapes:
        shapes.append((bx, by_))
rows = []
for bx, by_ in shapes:
    cells = [f"{1e3 * blk[(bx, by_, p, k)][0]:.1f}" if (bx, by_, p, k) in blk else "??"
             for p in ("double", "float") for k in ("naive", "tiled")]
    rows.append(rf"${bx}\times{by_}$ & " + " & ".join(cells) + r" \\")
open(f"{FIG}/tab_blocks.tex", "w").write("\n".join(rows) + "\n")
if blk:
    for p in ("double", "float"):
        for k in ("naive", "tiled"):
            c = {(bx, by_): blk[(bx, by_, p, k)][0] for bx, by_ in shapes if (bx, by_, p, k) in blk}
            if c:
                best = min(c, key=c.get)
                M(f"best{p.title()}{k.title()}", rf"${best[0]}\times{best[1]}$, {1e3 * c[best]:.1f}")
                M(f"worst{p.title()}{k.title()}", rf"${max(c, key=c.get)[0]}\times{max(c, key=c.get)[1]}$, {1e3 * max(c.values()):.1f}")
for p in ("Double", "Float"):
    for k in ("Naive", "Tiled"):
        macros.setdefault(f"best{p}{k}", "??"); macros.setdefault(f"worst{p}{k}", "??")

# ---------------------------------------------------------------- checks (question 8)
ct = text("checks")
for tag, pat in (("No", "no checks"), ("Twenty", "check every 20"), ("One", "check every 1")):
    m = re.search(rf"{pat}\s*: ([\d.]+) \+- ([\d.]+) ms total, ([\d.]+) ms/step(?:, (\d+) checks, \+([\d.-]+)%, ([\d.-]+) ms per check)?", ct)
    M(f"chk{tag}", pm(float(m.group(1)), float(m.group(2)), 2) if m else "??")
    M(f"chk{tag}Step", f"{1e3 * float(m.group(3)):.2f}" if m else "??")   # microseconds
    if tag != "No":
        M(f"chk{tag}Pct", f"{float(m.group(5)):.0f}" if m and m.group(5) else "??")
        M(f"chk{tag}Per", f"{1000 * float(m.group(6)):.0f}" if m and m.group(6) else "??")   # microseconds

# ---------------------------------------------------------------- copies (question 13)
cp = text("copy")
for sec in re.split(r"(?=copy N=)", cp):
    m = re.match(r"copy N=(\d+) \(([\d.]+) MB\): one naive 32x8 double step = ([\d.]+) ms", sec)
    if not m:
        continue
    n = int(m.group(1)); tag = "A" if n == 1024 else "B"
    M(f"cpStep{tag}", f"{1e3 * float(m.group(3)):.1f}"); M(f"cpMB{tag}", m.group(2))   # step in microseconds
    for pin in ("pageable", "pinned"):
        for d, dn in (("host -> device", "HD"), ("device -> host", "DH")):
            mm = re.search(rf"{pin}\s+{d}: ([\d.]+) \+- ([\d.]+) ms, ([\d.]+) GB/s, = (\d+) time steps", sec)
            key = f"cp{tag}{'Pg' if pin == 'pageable' else 'Pn'}{dn}"
            M(key, pm(float(mm.group(1)), float(mm.group(2)), 3) if mm else "??")
            M(key + "BW", mm.group(3) if mm else "??"); M(key + "St", mm.group(4) if mm else "??")
for k in ("cpStepB", "cpMBB", "cpStepA", "cpMBA"):
    macros.setdefault(k, "??")
for tag in "AB":
    for pin in ("Pg", "Pn"):
        for dn in ("HD", "DH"):
            for suf in ("", "BW", "St"):
                macros.setdefault(f"cp{tag}{pin}{dn}{suf}", "??")

# ---------------------------------------------------------------- float mode test (question 12)
for steps, err, amp, s in re.findall(r"float naive,\s*(\d+) steps: max \|u - exact\| = (\S+), mode amplitude 0.25 g\^t = (\S+), sum u = (\S+)", text("floatmode")):
    tag = {"100": "A", "1000": "B", "5000": "C"}[steps]
    M(f"flErr{tag}", sci(float(err))); M(f"flAmp{tag}", f"{float(amp):.3f}"); M(f"flSum{tag}", s)
    M(f"flRel{tag}", sci(float(err) / float(amp), 1))
for tag in "ABC":
    for pre in ("flErr", "flAmp", "flSum", "flRel"):
        macros.setdefault(f"{pre}{tag}", "??")

# ---------------------------------------------------------------- comparison with assignment 4 (questions 14-15)
rows = []
for n in (1024, 4096):
    tag = "A" if n == 1024 else "B"
    cand = {k: fma[(n, "double", k)][0] for k in ("naive", "tiled") if (n, "double", k) in fma}
    if cand:
        best = min(cand, key=cand.get); t = cand[best]
        sp = {c: A4[n][c] / t for c in A4[n]}
        M(f"gpuBest{tag}", f"{1e3 * t:.1f}"); M(f"gpuBestK{tag}", best)   # microseconds
        M(f"spOne{tag}", f"{sp['P=1']:.1f}"); M(f"spNode{tag}", f"{sp['best node']:.2f}"); M(f"spTwo{tag}", f"{sp['P=128']:.2f}")
        M(f"slNode{tag}", f"{1 / sp['best node']:.1f}"); M(f"slTwo{tag}", f"{1 / sp['P=128']:.1f}")
        rows.append(rf"{n} & {A4[n]['P=1']:.4f} & {A4[n]['best node']:.4f} ($P={A4_BEST_P[n]}$) & {A4[n]['P=128']:.4f} & "
                    rf"{t:.5f} ({best}) & {sp['P=1']:.0f} & {sp['best node']:.2f} & {sp['P=128']:.2f} \\")
    else:
        for pre in ("gpuBest", "gpuBestK", "spOne", "spNode", "spTwo", "slNode", "slTwo"):
            M(f"{pre}{tag}", "??")
        rows.append(rf"{n} & {A4[n]['P=1']:.4f} & {A4[n]['best node']:.4f} & {A4[n]['P=128']:.4f} & ?? & ?? & ?? & ?? \\")
open(f"{FIG}/tab_vs_mpi.tex", "w").write("\n".join(rows) + "\n")

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "savefig.bbox": "tight", "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
if fma:
    groups = [(1024, "double"), (1024, "float"), (4096, "double"), (4096, "float")]
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for off, k, col in ((-0.19, "naive", BLUE), (0.19, "tiled", ORANGE)):
        vals = [bw(n, p, fma[(n, p, k)][0]) if (n, p, k) in fma else 0 for n, p in groups]
        errs = [bw(n, p, fma[(n, p, k)][0]) * fma[(n, p, k)][1] / fma[(n, p, k)][0] if (n, p, k) in fma else 0
                for n, p in groups]
        bars = ax.bar(x + off, vals, 0.36, color=col, label=f"{k} kernel", yerr=errs, ecolor=INK, capsize=2, linewidth=0)
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v - 0.025 * peak, f"{v:.0f}", ha="center", va="top", fontsize=7, color="white")
    ax.axhline(peak, color=INK, ls="--", lw=1, label=f"peak {peak:.0f} GB/s (data sheet)")
    if short == "T4":
        ax.axhline(A5_BW, color=MUTED, ls=":", lw=1.2, label=f"A5 streaming kernel, {A5_BW:.0f} GB/s")
    ax.set_xticks(x, [f"N = {n}\n{p}" for n, p in groups])
    ax.set_ylabel("effective bandwidth (GB/s)")
    ax.set_ylim(0, peak * 1.08)
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.22), fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/a6_bandwidth.{ext}")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
    labels = ["A4, P = 1", "A4, best node", "A4, P = 128", f"{short}, double", f"{short}, float"]
    for ax, n in zip(axes, (1024, 4096)):
        cand = [fma[(n, "double", k)][0] for k in ("naive", "tiled") if (n, "double", k) in fma]
        candf = [fma[(n, "float", k)][0] for k in ("naive", "tiled") if (n, "float", k) in fma]
        vals = [A4[n]["P=1"], A4[n]["best node"], A4[n]["P=128"], min(cand) if cand else np.nan, min(candf) if candf else np.nan]
        cols = [BLUE, BLUE, BLUE, ORANGE, ORANGE]
        y = np.arange(len(vals))[::-1]
        ax.barh(y, vals, 0.62, color=cols, linewidth=0)
        for yy, v in zip(y, vals):
            ax.text(v * 1.12, yy, f"{v:.3g} ms", va="center", fontsize=7, color=INK)
        ax.set_xscale("log"); ax.set_xlim(0.002, 60)
        ax.set_title(f"N = {n}", fontsize=9, color=INK)
        ax.set_xlabel("time per step (ms)")
        ax.set_yticks(y, labels)
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/a6_vs_mpi.{ext}")
    plt.close(fig)

with open(f"{FIG}/numbers.tex", "w") as f:
    f.write(f"% Generated by plot_results.py from {RES} -- do not edit by hand.\n")
    for k, v in macros.items():
        f.write(rf"\newcommand{{\{k}}}{{{v}}}" + "\n")
missing = [k for k, v in macros.items() if v == "??"]
print(f"{len(macros)} macros, {len(missing)} missing" + (f": {', '.join(missing[:12])}..." if missing else ""))
