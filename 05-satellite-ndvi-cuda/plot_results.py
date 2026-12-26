#!/usr/bin/env python3
"""Figures, tables and LaTeX number macros for the report, from the CSV files written by `ndvi`.

Usage:  python3 plot_results.py [results_dir] [figures_dir]
  results_dir (default results/colab): results.csv, results_block.csv, stats.csv, hist.csv, precision.csv,
      change.csv; optionally the coloured maps ndvi_<tile>_<date>.png (to_png.py) and delta_<tile>.png
      (delta_png.py) for the map figure.
  figures_dir (default figures): a5_blocks, a5_hist, a5_timing (.pdf and .png), a5_maps.png (if the maps
      are there), numbers.tex (one macro per number quoted in the report), tab_blocks.tex, tab_hist.tex,
      tab_precision.tex.
The program appends to its CSV files; when a file holds several runs, the latest run of each kind is used.
Every macro is always defined (as ?? when its data is missing), so the report compiles at any stage.
Needs numpy and matplotlib.
"""
import csv, glob, os, sys
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

RES = sys.argv[1] if len(sys.argv) > 1 else "results/colab"
FIG = sys.argv[2] if len(sys.argv) > 2 else "figures"
N = 10980 * 10980
# Data-sheet peak memory bandwidth and PCIe bandwidth per direction (bytes/s), keyed by cudaDeviceProp::name.
PEAK = {"Tesla T4": (320e9, 15.75e9), "NVIDIA H100 80GB HBM3": (3.35e12, 63.0e9), "NVIDIA H100 PCIe": (2.0e12, 63.0e9)}
# predictions.md, T4 column: (bound, expected) in ms.
PRED_T4 = {"H2D": (30.6, 60), "H2D pinned": (30.6, 40), "kernel": (3.0, 3.9), "D2H": (30.6, 60),
           "D2H pinned": (30.6, 40), "end to end": (64.2, 124), "CPU": (None, 400)}

macros = {}


def read(name):
    path = os.path.join(RES, name)
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def latest(rows, key):
    """The row of the latest run for every value of `key`."""
    out = {}
    for r in sorted(rows, key=lambda r: r["run_utc"]):
        out[r[key]] = r
    return out


def pm(r, col, d=2):
    return rf"{float(r[col + '_ms']):.{d}f} \pm {float(r[col + '_sd']):.{d}f}"


def nice_date(d):
    return datetime.strptime(d, "%Y%m%d").strftime("%-d %B %Y")


def gbs(nbytes, ms):
    return nbytes / (float(ms) * 1e6)


os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "savefig.bbox": "tight"})

# ------------------------------------------------------------------ Parts A-C: one run per date
res = latest(read("results.csv"), "date")
dates = sorted(res)
tag = dict(zip(dates, "EL"))                       # E = early (spring) date, L = late (summer) date
gpu = res[dates[-1]]["gpu"] if dates else "?"
peak_mem, peak_pcie = PEAK.get(gpu, (None, None))
if dates:
    r = res[dates[-1]]
    macros.update(gpuName=gpu, gpuCC=r["cc"], gpuSMs=r["sms"], gpuMem=f"{float(r['mem_gb']):.1f}",
                  cudaDriver=f"{int(r['cuda_driver']) // 1000}.{int(r['cuda_driver']) % 1000 // 10}",
                  cudaRuntime=f"{int(r['cuda_runtime']) // 1000}.{int(r['cuda_runtime']) % 1000 // 10}")
for d, r in res.items():
    t = tag[d]
    macros["date" + t] = nice_date(d)
    for col, name in [("cpu", "cpu"), ("h2d", "htod"), ("h2d_pin", "htodpin"), ("kern", "kern"), ("d2h", "dtoh"),
                      ("d2h_pin", "dtohpin"), ("e2e", "etoe")]:
        macros[name + t] = pm(r, col, 3 if col == "kern" else 1)
    for col, name, nbytes in [("h2d", "bwhtod", 4 * N), ("h2d_pin", "bwhtodpin", 4 * N), ("kern", "bwkern", 8 * N),
                              ("d2h", "bwdtoh", 4 * N), ("d2h_pin", "bwdtohpin", 4 * N)]:
        macros[name + t] = f"{gbs(nbytes, r[col + '_ms']):.1f}"
    if peak_mem:
        macros["pctkern" + t] = f"{100 * gbs(8 * N, r['kern_ms']) * 1e9 / peak_mem:.0f}"
    macros["spkern" + t] = f"{float(r['cpu_ms']) / float(r['kern_ms']):.0f}"
    macros["spete" + t] = f"{float(r['cpu_ms']) / float(r['e2e_ms']):.1f}"
    macros["bad" + t], macros["bitdiff" + t] = r["bad"], r["bitdiff"]
    macros["block" + t] = r["block"]

# Timing figure: measured (late date) against the predictions.
if dates:
    r = res[dates[-1]]
    steps = [("CPU", "cpu"), ("H2D", "h2d"), ("H2D pinned", "h2d_pin"), ("kernel", "kern"), ("D2H", "d2h"),
             ("D2H pinned", "d2h_pin"), ("end to end", "e2e")]
    x = np.arange(len(steps))
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    meas = [float(r[c + "_ms"]) for _, c in steps]
    ax.bar(x - 0.2, meas, 0.4, yerr=[float(r[c + "_sd"]) for _, c in steps], capsize=2, label=f"measured ({gpu})")
    if gpu == "Tesla T4":
        ax.bar(x + 0.2, [PRED_T4[s][1] for s, _ in steps], 0.4, color="0.75", label="predicted (expected)")
        for i, (s, _) in enumerate(steps):
            if PRED_T4[s][0]:
                ax.plot([i - 0.42, i + 0.42], [PRED_T4[s][0]] * 2, "k--", lw=0.8)
        ax.plot([], [], "k--", lw=0.8, label="bound: bytes / peak")
    ax.set_yscale("log"); ax.set_ylabel("time (ms)"); ax.set_xticks(x, [s for s, _ in steps], rotation=20)
    ax.set_title(f"Tile 41UQQ, {nice_date(dates[-1])}: where the time goes"); ax.legend(fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/a5_timing.{ext}")
    plt.close(fig)

# ------------------------------------------------------------------ Part C: block-size study
blk = latest(read("results_block.csv"), "block")
if blk:
    bs = sorted(blk, key=int)
    ms = np.array([float(blk[b]["kern_ms"]) for b in bs]); sd = np.array([float(blk[b]["kern_sd"]) for b in bs])
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.errorbar([int(b) for b in bs], ms, sd, marker="o", capsize=3, label="NDVI kernel")
    if peak_mem:
        ax.axhline(8 * N / peak_mem * 1e3, ls="--", c="k", lw=0.8, label=f"8n bytes / {peak_mem / 1e9:.0f} GB/s")
    ax.set_xscale("log", base=2); ax.set_xticks([int(b) for b in bs], bs)
    ax.set_xlabel("threads per block"); ax.set_ylabel("kernel time (ms)"); ax.set_ylim(0, 1.15 * (ms + sd).max())
    for b, t in zip(bs, ms):
        ax.annotate(f"{8 * N / (t * 1e6):.0f} GB/s", (int(b), t), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=7)
    ax.set_title(f"{gpu}, {nice_date(blk[bs[0]]['date'])}"); ax.legend(fontsize=7, loc="lower right")
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/a5_blocks.{ext}")
    plt.close(fig)
    best = bs[int(np.argmin(ms))]
    macros.update(bestBlock=best, bestKern=pm(blk[best], "kern", 3), worstBlock=bs[int(np.argmax(ms))],
                  worstKern=pm(blk[bs[int(np.argmax(ms))]], "kern", 3), blockDate=nice_date(blk[bs[0]]["date"]),
                  blockSpread=f"{100 * (ms.max() - ms.min()) / ms.min():.0f}")
    with open(f"{FIG}/tab_blocks.tex", "w") as f:
        f.write("\\begin{tabular}{rrrrr}\n\\toprule\nBlock & Grid & Kernel (ms) & Bandwidth (GB/s) & \\% of peak \\\\\n\\midrule\n")
        for b in bs:
            bw = gbs(8 * N, blk[b]["kern_ms"])
            pct = f"{100 * bw * 1e9 / peak_mem:.0f}" if peak_mem else "--"
            grid = f"{int(blk[b]['grid']):,}".replace(",", "\\,")
            f.write(f"{b} & {grid} & ${pm(blk[b], 'kern', 3)}$ & {bw:.0f} & {pct} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ Part D: statistics and histograms
stats = latest(read("stats.csv"), "date")
for d, s in stats.items():
    t = tag.get(d, "X")
    nv = int(s["n_valid"])
    macros.update({
        "nValid" + t: f"{nv:,}".replace(",", "\\,"), "validFrac" + t: f"{100 * nv / N:.2f}",
        "mean" + t: f"{float(s['mean_gpu']):.5f}", "veg" + t: f"{100 * float(s['veg_frac']):.3f}",
        "nVeg" + t: f"{int(s['n_veg']):,}".replace(",", "\\,"),
        "tsum" + t: pm(s, "sum", 3), "bwsum" + t: f"{gbs(4 * N, s['sum_ms']):.0f}",
        "thistone" + t: pm(s, "hist1", 2), "thisttwo" + t: pm(s, "hist2", 3),
        "histspeed" + t: f"{float(s['hist1_ms']) / float(s['hist2_ms']):.0f}",
        "histok" + t: "yes" if s["hist_v1_eq_v2"] == "1" and s["hist_eq_cpu"] == "1" else "NO",
        "sumg" + t: f"{float(s['sum_gpu']):,.4f}".replace(",", "\\,"),
        "sumd" + t: f"{float(s['sum_cpu_double']):,.4f}".replace(",", "\\,"),
        "sumf" + t: f"{float(s['sum_cpu_float']):,.4f}".replace(",", "\\,"),
        "relg" + t: f"{(float(s['sum_gpu']) - float(s['sum_cpu_double'])) / float(s['sum_cpu_double']):.1e}",
        "relf" + t: f"{(float(s['sum_cpu_float']) - float(s['sum_cpu_double'])) / float(s['sum_cpu_double']):.1e}",
        "meanf" + t: f"{float(s['mean_cpu_float']):.5f}", "meand" + t: f"{float(s['mean_cpu_double']):.5f}",
        "gridR": s["grid_r"], "blockR": s["block_r"]})

hist_rows = read("hist.csv")
hist = {}
for d, s in stats.items():
    rows = [h for h in hist_rows if h["date"] == d and h["run_utc"] == s["run_utc"]]
    hist[d] = np.array([int(h["count_v2"]) for h in sorted(rows, key=lambda h: int(h["bin"]))])
if hist:
    edges = np.linspace(-1, 1, 21)
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    for i, d in enumerate(sorted(hist)):
        ax.bar(edges[:-1] + 0.025 + 0.05 * i, 100 * hist[d] / hist[d].sum(), 0.05, label=nice_date(d))
    ax.axvline(0.4, c="k", ls="--", lw=0.8); ax.text(0.42, ax.get_ylim()[1] * 0.9, "vegetated", fontsize=7)
    ax.set_xticks(edges[::2]); ax.set_xlabel("NDVI (bin width 0.1)"); ax.set_ylabel("% of valid pixels")
    ax.set_title("Tile 41UQQ, 20-bin NDVI histogram (GPU, shared-memory version)"); ax.legend(fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/a5_hist.{ext}")
    plt.close(fig)
    ds = sorted(hist)
    with open(f"{FIG}/tab_hist.tex", "w") as f:
        f.write("\\begin{tabular}{l" + "rr" * len(ds) + "}\n\\toprule\nNDVI bin")
        f.write("".join(f" & \\multicolumn{{2}}{{c}}{{{nice_date(d)}}}" for d in ds) + " \\\\\n")
        f.write("".join(" & pixels & \\%" for _ in ds) + " \\\\\n\\midrule\n")
        for k in range(20):
            f.write(f"$[{edges[k]:+.1f}, {edges[k + 1]:+.1f})$")
            f.write("".join(f" & {hist[d][k]:,} & {100 * hist[d][k] / hist[d].sum():.3f}".replace(",", "\\,")
                            for d in ds) + " \\\\\n")
        f.write("\\midrule\nvalid" + "".join(f" & {hist[d].sum():,} & 100".replace(",", "\\,") for d in ds))
        f.write(" \\\\\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ Part E: storage precision
prec_rows = read("precision.csv")
prec = {d: [p for p in prec_rows if p["date"] == d and p["run_utc"] == s["run_utc"]] for d, s in stats.items()}
for d, rows in prec.items():
    t = tag.get(d, "X")
    for p in rows:
        k = {"float32": "full", "float16": "half", "int8": "ieight"}[p["type"]]
        macros.update({"dtoh" + k + t: pm(p, "d2h", 1), "err" + k + t: f"{float(p['max_abs_err']):.2g}",
                       "px" + k + t: f"{int(p['preview_px_changed']):,}".replace(",", "\\,"),
                       "lvl" + k + t: p["preview_max_levels"], "cv" + k + t: pm(p, "conv", 3),
                       "mism" + k + t: p["invalid_mismatch"]})
if prec:
    with open(f"{FIG}/tab_precision.tex", "w") as f:
        f.write("\\begin{tabular}{llrrrrr}\n\\toprule\nDate & Type & MB & Convert (ms) & D2H (ms) & "
                "max $|\\Delta\\mathrm{NDVI}|$ & Preview px changed \\\\\n\\midrule\n")
        for d in sorted(prec):
            for p in prec[d]:
                conv = "--" if p["type"] == "float32" else f"${pm(p, 'conv', 3)}$"
                f.write(f"{nice_date(d)} & {p['type']} & {int(p['bytes']) / 1e6:.0f} & {conv} & ${pm(p, 'd2h', 1)}$ & "
                        f"{float(p['max_abs_err']):.2g} & {int(p['preview_px_changed']):,} \\\\\n".replace(",", "\\,"))
        f.write("\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ Part F: change map
ch = latest(read("change.csv"), "late")
if ch:
    c = list(ch.values())[-1]
    macros.update(validBoth=f"{100 * int(c['n_valid_both']) / N:.2f}", meanDelta=f"{float(c['mean_delta']):+.4f}",
                  fracGreen=f"{100 * float(c['frac_green']):.2f}", fracDry=f"{100 * float(c['frac_dry']):.2f}",
                  changeOK="yes" if c["cpu_check"] == "ok" else "NO", tdelta=pm(c, "delta", 3))

# ------------------------------------------------------------------ maps (the coloured PNGs, which are committed)
pngs = sorted(glob.glob(os.path.join(RES, "ndvi_*_2026????.png")))
dpng = glob.glob(os.path.join(RES, "delta_*.png"))
if pngs:
    from PIL import Image
    ncmap = LinearSegmentedColormap.from_list("ndvi", [((s + 0.2) / 1.1, np.array(c) / 255) for s, c in zip(
        [-0.2, 0.0, 0.2, 0.4, 0.6, 0.9], [[40, 70, 160], [150, 150, 150], [190, 160, 110], [210, 210, 90],
                                          [90, 170, 60], [10, 90, 20]])])
    dcmap = LinearSegmentedColormap.from_list("dndvi", [((s + 0.5), np.array(c) / 255) for s, c in zip(
        [-0.5, -0.2, 0.0, 0.2, 0.5], [[140, 81, 10], [223, 194, 125], [245, 245, 245], [128, 205, 193], [1, 102, 94]])])
    panels = [(p, "ndvi") for p in pngs] + [(p, "delta") for p in dpng]
    fig, axs = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.6), layout="constrained")
    for k, (ax, (p, kind)) in enumerate(zip(np.atleast_1d(axs), panels)):
        if kind == "ndvi":
            cm, lo, hi = ncmap, -0.2, 0.9
            title = "NDVI, " + nice_date(os.path.basename(p).rsplit("_", 1)[1][:8])
        else:
            cm, lo, hi = dcmap, -0.5, 0.5
            title = r"$\Delta$NDVI = July $-$ June"
        ax.imshow(np.asarray(Image.open(p).convert("RGB")), extent=[0, 109.8, 0, 109.8], interpolation="nearest")
        ax.set_title(title); ax.set_xlabel("km (west to east)")
        if k: ax.tick_params(labelleft=False)
        fig.colorbar(ScalarMappable(Normalize(lo, hi), cm), ax=ax, fraction=0.046, pad=0.03)
    np.atleast_1d(axs)[0].set_ylabel("km (south to north)")
    fig.savefig(f"{FIG}/a5_maps.png", dpi=170)
    plt.close(fig)

# ------------------------------------------------------------------ numbers.tex
names = ["gpuName", "gpuCC", "gpuSMs", "gpuMem", "cudaDriver", "cudaRuntime", "bestBlock", "bestKern", "worstBlock",
         "worstKern", "blockDate", "blockSpread", "gridR", "blockR", "validBoth", "meanDelta", "fracGreen", "fracDry",
         "changeOK", "tdelta"]
for t in "EL":
    names += [x + t for x in ["date", "cpu", "htod", "htodpin", "kern", "dtoh", "dtohpin", "etoe", "bwhtod",
              "bwhtodpin", "bwkern", "pctkern", "bwdtoh", "bwdtohpin", "spkern", "spete", "bad", "bitdiff", "block",
              "nValid", "validFrac", "mean", "veg", "nVeg", "tsum", "bwsum", "thistone", "thisttwo", "histspeed",
              "histok", "sumg", "sumd", "sumf", "relg", "relf", "meanf", "meand"]]
    names += [x + k + t for k in ("full", "half", "ieight") for x in ("dtoh", "err", "px", "lvl", "cv", "mism")]
unknown = r"\textbf{??}"
with open(f"{FIG}/numbers.tex", "w") as f:
    f.write(f"% Generated by plot_results.py from {RES} -- do not edit by hand.\n")
    for k in names:
        v = macros.get(k, unknown)
        if r"\pm" in v:                                   # mean +- sd: usable in text and in math
            v = r"\ensuremath{" + v + "}"
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
missing = [k for k in names if k not in macros]
print(f"{len(names) - len(missing)} numbers written to {FIG}/numbers.tex" + (f"; missing: {missing}" if missing else ""))
print("figures:", sorted(os.path.basename(p) for p in glob.glob(f"{FIG}/a5_*")))
