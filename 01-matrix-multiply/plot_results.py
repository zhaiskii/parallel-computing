import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
FIGS = os.path.join(RES, "figs")
os.makedirs(FIGS, exist_ok=True)

PEAK_BASE = 46.4
PEAK_BOOST = 68.8
NB_PRED_L1 = (32 * 1024 / 24) ** 0.5
NB_PRED_L2 = (512 * 1024 / 24) ** 0.5
NB_PRED_L3 = (8 * 1024 * 1024 / 24) ** 0.5


def read_tsv(name):
    path = os.path.join(RES, name)
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split("\t")
            rows.append([float(p) for p in parts])
    return rows


def read_singles(name):
    path = os.path.join(RES, name)
    runs = []
    meta = {}
    if not os.path.exists(path):
        return runs
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("# method="):
                toks = line.lstrip("#").split()
                meta = {t.split("=")[0]: t.split("=")[1] for t in toks}
            elif line and not line.startswith("#"):
                parts = [float(p) for p in line.split("\t")]
                runs.append((meta, parts))
    return runs


COLORS = {1: "tab:red", 2: "tab:blue", 3: "tab:green", 4: "tab:purple", 5: "tab:orange", 6: "tab:brown"}
LABELS = {
    1: "M1: naive",
    2: "M2: reordered",
    3: "M3: blocked",
    4: "M4: OpenBLAS",
    5: "M5: Python loops",
    6: "M6: NumPy",
}


def fig_time_vs_n():
    plt.figure(figsize=(6.5, 4.5))
    for m in (1, 2, 3, 4, 6):
        rows = read_tsv(f"bench_m{m}.tsv")
        if rows:
            ns = [r[0] for r in rows]
            ts = [r[1] for r in rows]
            plt.plot(ns, ts, "o-", ms=3, color=COLORS[m], label=LABELS[m])
    rows5 = read_tsv("bench_m5.tsv")
    if rows5:
        ns = [r[0] for r in rows5]
        ts = [r[1] for r in rows5]
        plt.plot(ns, ts, "s-", ms=3, color=COLORS[5], label=LABELS[5])
    ns = [r[0] for r in read_tsv("bench_m1.tsv")]
    ts = [r[1] for r in read_tsv("bench_m1.tsv")]
    if ns:
        c = ts[-1] / ns[-1] ** 3
        n3 = [n * 1.15 for n in (100, 3000)]
        plt.plot(n3, [c * n**3 for n in n3], "k--", lw=1, alpha=0.6, label=r"$\propto n^3$")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("matrix size $n$")
    plt.ylabel("time per multiplication (s)")
    plt.title("Time vs matrix size (single thread)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "time_vs_n.pdf"))
    plt.close()


def fig_gflops_vs_n():
    plt.figure(figsize=(6.5, 4.5))
    for m in (1, 2, 3, 4, 6):
        rows = read_tsv(f"bench_m{m}.tsv")
        if rows:
            plt.plot([r[0] for r in rows], [r[2] for r in rows], "o-", ms=3, color=COLORS[m], label=LABELS[m])
    rows5 = read_tsv("bench_m5.tsv")
    if rows5:
        plt.plot([r[0] for r in rows5], [r[2] for r in rows5], "s-", ms=3, color=COLORS[5], label=LABELS[5])
    plt.axhline(PEAK_BASE, color="k", ls="--", lw=1, alpha=0.6, label=f"peak base ({PEAK_BASE} GF)")
    plt.axhline(PEAK_BOOST, color="k", ls=":", lw=1, alpha=0.6, label=f"peak boost ({PEAK_BOOST} GF)")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("matrix size $n$")
    plt.ylabel("GFLOPS")
    plt.title("Performance vs matrix size (single thread)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "gflops_vs_n.pdf"))
    plt.close()


def fig_blocks():
    rows = read_tsv("blocks_n2000.tsv")
    if not rows:
        return
    plt.figure(figsize=(6.5, 4.5))
    plt.plot([r[0] for r in rows], [r[2] for r in rows], "o-", ms=3, color=COLORS[3])
    best = min(rows, key=lambda r: r[1])
    plt.axvline(best[0], color="k", ls="--", lw=1, alpha=0.6, label=f"best $n_b$ = {int(best[0])}")
    for name, val in (("L1d", NB_PRED_L1), ("L2", NB_PRED_L2), ("L3", NB_PRED_L3)):
        if val <= rows[-1][0] * 1.1:
            plt.axvline(val, color="gray", ls=":", lw=1, alpha=0.6)
            plt.text(val, plt.ylim()[1] * 0.5, f" {name}", fontsize=8, color="gray")
    plt.xscale("log", base=2)
    plt.xlabel("block size $n_b$")
    plt.ylabel("GFLOPS")
    plt.title("Method 3 at $n=2000$: block-size sweep")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "blocks.pdf"))
    plt.close()


def fig_flags():
    runs = read_singles("flags.tsv")
    if not runs:
        return
    bins = ["_O0", "_O2", "_O3", "_native"]
    labels = ["-O0", "-O2", "-O3", "-O3 -march=native"]
    gf = {1: [None] * 4, 2: [None] * 4}
    order = [(b, m) for b in bins for m in (1, 2)]
    if len(runs) == len(order):
        for (b, m), (meta, parts) in zip(order, runs):
            gf[int(float(meta.get("method", m)))][bins.index(b)] = parts[3]
    x = range(len(labels))
    w = 0.38
    plt.figure(figsize=(6.5, 4.5))
    plt.bar([i - w / 2 for i in x], gf[1], w, color=COLORS[1], label=LABELS[1])
    plt.bar([i + w / 2 for i in x], gf[2], w, color=COLORS[2], label=LABELS[2])
    for i, v in enumerate(gf[1]):
        if v:
            plt.text(i - w / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    for i, v in enumerate(gf[2]):
        if v:
            plt.text(i + w / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    plt.xticks(list(x), labels)
    plt.ylabel("GFLOPS at $n=1000$")
    plt.title("Compiler flags study (Task 13)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "flags.pdf"))
    plt.close()


def fig_task15():
    runs = read_singles("task15.tsv")
    if not runs:
        return
    ns = [int(parts[0]) for _, parts in runs]
    ts = [parts[2] for _, parts in runs]
    plt.figure(figsize=(5.5, 4))
    plt.bar([str(n) for n in ns], ts, color=COLORS[1], width=0.5)
    for i, v in enumerate(ts):
        plt.text(i, v, f"{v:.1f}s", ha="center", va="bottom", fontsize=9)
    plt.xlabel("matrix size $n$")
    plt.ylabel("time per multiplication (s)")
    plt.title("Method 1 near $n=1024$ (Task 15)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "task15.pdf"))
    plt.close()


if __name__ == "__main__":
    fig_time_vs_n()
    fig_gflops_vs_n()
    fig_blocks()
    fig_flags()
    fig_task15()
    print("figures written to", FIGS)
