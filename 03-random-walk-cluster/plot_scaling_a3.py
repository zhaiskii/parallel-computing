#!/usr/bin/env python3
"""Replot recorded Shabyt scaling data, with the Assignment 2 comparison."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def read_csv(relative: str) -> list[dict]:
    """Read a recorded measurement table."""
    with (ROOT / relative).open() as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    """Recompute minima and ratios from the individual timing records."""
    raw = read_csv("results/scaling-10719/runs.csv")
    assert len(raw) == 36
    assert len({(r["H"], r["tot_T"]) for r in raw}) == 1
    serial = min(float(r["seconds"]) for r in raw if r["mode"] == "serial" and r["phase"] == "timed")
    threads = np.array([1, 2, 4, 8, 16, 32, 48, 64])
    times, maxima = [], []
    for m in threads:
        group = [float(r["seconds"]) for r in raw if r["mode"] == "openmp" and int(r["threads"]) == m and r["phase"] == "timed"]
        assert len(group) == 3
        times.append(min(group))
        maxima.append(max(group))
    times = np.array(times)
    speedup = serial / times
    efficiency = speedup / threads
    laptop = read_csv("results/step11/summary.csv")
    lm = [int(r["threads"]) for r in laptop]
    ls = [float(r["speedup"]) for r in laptop]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 9.0))
    axes[0].plot(threads, times, "o-", color="#176b8a", label="OpenMP minimum of 3")
    axes[0].errorbar(threads, times, yerr=[np.zeros(len(times)), np.array(maxima)-times], fmt="none", ecolor="#176b8a", capsize=3)
    axes[0].axhline(serial, color="#bd5728", linestyle="--", label=f"Serial: {serial:.3f} s")
    axes[0].set(ylabel="Runtime t(m), seconds", title="(a) Shabyt runtime; bars show minimum to maximum")
    axes[1].plot(threads, threads, "--", color="#777777", label="Ideal S(m)=m")
    axes[1].plot(threads, speedup, "o-", color="#176b8a", label="Shabyt: 64 physical cores")
    axes[1].plot(lm, ls, "s-", color="#bd5728", label="Laptop: 8 cores / 16 hardware threads")
    axes[1].set(ylabel="Speedup S(m)", title="(b) Speedup relative to each machine's serial baseline")
    axes[2].plot(threads, efficiency * 100, "o-", color="#176b8a", label="Shabyt E(m)=S(m)/m")
    axes[2].axhline(100, color="#777777", linestyle="--")
    axes[2].set(ylabel="Parallel efficiency, %", xlabel="OpenMP threads m", ylim=(95, 102), title="(c) Parallel efficiency (expanded vertical scale)")
    for axis in axes:
        axis.set_xticks(threads)
        axis.tick_params(axis="x", labelrotation=90, labelsize=9)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=9, frameon=False)
    fig.tight_layout(h_pad=1.5)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(out / f"a3_scaling.{extension}", dpi=180)
    plt.close(fig)
    print(f"Verified 36 runs; serial={serial}, 64-thread speedup={speedup[-1]:.6f}")


if __name__ == "__main__":
    main()
