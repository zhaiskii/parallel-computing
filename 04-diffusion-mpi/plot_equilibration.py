#!/usr/bin/env python3
"""Plot eps(t) from the Part A equilibration runs and measure the late-time decay.

Reads results/part_a/equilibration/eps_N{32,64,128,256}.csv (written by
run_part_a.sh) and produces figures/a4_equilibration.{pdf,png} and
results/part_a/equilibration/decay_fit.csv. The slope of ln eps(t) is fitted
over several late-time windows and compared with ln g, g = 1 - 4 D sin^2(pi/N).
The figure uses the window eps < 1e-3.
"""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
EQ_DIR = ROOT / "results" / "part_a" / "equilibration"
FIG_DIR = ROOT / "figures"
D = 0.1
TOL = 1e-4
SIZES = (32, 64, 128, 256)
WINDOWS = (1e-2, 1e-3, 3e-4)  # fit windows: all checkpoints with eps below the value
PRIMARY = 1e-3  # window shown in the figure
COLORS = {32: "#8a8a8a", 64: "#bd5728", 128: "#176b8a", 256: "#3b7d3a"}


def ln_g(n: int) -> float:
    """Logarithm of the exact per-step decay factor of the slowest Fourier mode."""
    return math.log(1.0 - 4.0 * D * math.sin(math.pi / n) ** 2)


def load(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (step, eps, rel_drift) for one grid size."""
    with (EQ_DIR / f"eps_N{n}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    step = np.array([int(r["step"]) for r in rows])
    eps = np.array([float(r["eps"]) for r in rows])
    drift = np.array([float(r["rel_drift"]) for r in rows])
    return step, eps, drift


def fit_window(step: np.ndarray, eps: np.ndarray, below: float) -> tuple[float, float, int]:
    """Least-squares slope and intercept of ln eps for all checkpoints with eps < below."""
    mask = (eps < below) & (eps > 0.0)
    if mask.sum() < 3:
        raise SystemExit(f"too few checkpoints below eps={below} for the fit")
    slope, intercept = np.polyfit(step[mask], np.log(eps[mask]), 1)
    return float(slope), float(intercept), int(mask.sum())


def main() -> None:
    """Fit all sizes, draw the two panels, and write the fit table."""
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    table = []
    data = {}
    for n in SIZES:
        step, eps, drift = load(n)
        row = {
            "N": n,
            "t_eq": int(step[-1]),
            "t_eq_over_N2": f"{step[-1] / n**2:.4f}",
            "eps_final": f"{eps[-1]:.6e}",
            "max_rel_drift": f"{drift.max():.6e}",
            "ln_g": f"{ln_g(n):.8e}",
        }
        for below in WINDOWS:
            slope, intercept, points = fit_window(step, eps, below)
            tag = f"{below:g}"
            row[f"slope_eps_lt_{tag}"] = f"{slope:.8e}"
            row[f"excess_eps_lt_{tag}"] = f"{slope / ln_g(n) - 1:+.4e}"
            row[f"points_eps_lt_{tag}"] = points
            if below == PRIMARY:
                data[n] = (step, eps, slope, intercept)
        last = max(3, len(step) // 10)
        slope_last = float(np.polyfit(step[-last:], np.log(eps[-last:]), 1)[0])
        row["slope_last_10pct"] = f"{slope_last:.8e}"
        row["excess_last_10pct"] = f"{slope_last / ln_g(n) - 1:+.4e}"
        table.append(row)

    step, eps, slope, intercept = data[128]
    ax = axes[0]
    ax.semilogy(step, eps, ".", ms=3.5, color=COLORS[128], label=r"$\epsilon(t)$ every 20 steps")
    tt = np.linspace(step[0], step[-1], 300)
    ax.semilogy(tt, np.exp(intercept + slope * tt), "-", color="#bd5728", lw=1.4,
                label=f"fit for $\\epsilon<10^{{-3}}$: slope {slope:.5e}")
    ax.semilogy(tt, eps[-1] * np.exp(ln_g(128) * (tt - step[-1])), "--", color="#222222", lw=1.0,
                label=f"exact $\\ln g$ = {ln_g(128):.5e}")
    ax.axhline(TOL, color="#777777", ls=":", lw=1.0)
    ax.text(step[0], TOL * 1.3, r"tolerance $10^{-4}$", fontsize=9, color="#555555")
    ax.set(xlabel="time step $t$", ylabel=r"$\epsilon(t)=\max_{i,j}|u_{i,j}-\bar u|$",
           title=f"(a) $N=128$, $D={D}$: $t_{{\\rm eq}}$ = {step[-1]} steps")

    ax = axes[1]
    for n in SIZES:
        s, e, *_ = data[n]
        ax.semilogy(s / n**2, e, "-", color=COLORS[n], lw=1.4,
                    label=f"$N={n}$, $t_{{\\rm eq}}/N^2$ = {s[-1] / n**2:.3f}")
    ax.axhline(TOL, color="#777777", ls=":", lw=1.0)
    ax.set(xlabel=r"$t/N^2$", ylabel=r"$\epsilon(t)$", title=r"(b) All sizes against $t/N^2$")

    for axis in axes:
        axis.grid(alpha=0.2, which="both")
        axis.legend(fontsize=9, frameon=False)
    fig.tight_layout(w_pad=2.0)
    FIG_DIR.mkdir(exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"a4_equilibration.{extension}", dpi=180)
    plt.close(fig)

    out = EQ_DIR / "decay_fit.csv"
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print(f"N={row['N']}: t_eq={row['t_eq']} (t_eq/N^2={row['t_eq_over_N2']}), ln g={row['ln_g']}, "
              f"excess of fitted slope over ln g: eps<1e-2 {row['excess_eps_lt_0.01']}, "
              f"eps<1e-3 {row['excess_eps_lt_0.001']}, eps<3e-4 {row['excess_eps_lt_0.0003']}, "
              f"last 10% {row['excess_last_10pct']}")
    print(f"wrote {out} and figures/a4_equilibration.pdf/png")


if __name__ == "__main__":
    main()
