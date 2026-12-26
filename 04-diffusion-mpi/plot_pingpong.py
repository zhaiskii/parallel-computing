#!/usr/bin/env python3
"""Ping-pong analysis for Part B (question 6).

Plots T(n) and the bandwidth n/T(n) on logarithmic axes, fits the model
T(n) = alpha + n/beta, and predicts the time of one halo exchange (two messages
of 8N bytes per rank) for N = 1024 and N = 4096.

Usage: plot_pingpong.py RESULTS_DIR [--tag TAG]

RESULTS_DIR must contain pingpong_same_node.csv and/or pingpong_two_nodes.csv as
written by bin/pingpong (comment lines starting with '#', then CSV). Writes
figures/a4_pingpong_<tag>.{pdf,png} and RESULTS_DIR/pingpong_fit.csv.
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
CONFIGS = (
    ("same_node", "pingpong_same_node.csv", "same node", "#176b8a", "o"),
    ("two_nodes", "pingpong_two_nodes.csv", "two nodes", "#bd5728", "s"),
)
HALO_SIZES = (1024, 4096)


def read(path: Path) -> tuple[str, np.ndarray, np.ndarray]:
    """Return (host line, message sizes in bytes, one-way times in seconds)."""
    lines = path.read_text().splitlines()
    comments = [line for line in lines if line.startswith("#")]
    hosts = comments[0].lstrip("# ").strip() if comments else ""
    rows = list(csv.DictReader(line for line in lines if line and not line.startswith("#")))
    n = np.array([float(r["bytes"]) for r in rows])
    t = np.array([float(r["oneway_us"]) for r in rows]) * 1e-6
    return hosts, n, t


def fit(n: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    """Fit T = alpha + n/beta by least squares on the relative residuals.

    Relative residuals give every message size the same weight; an unweighted
    fit would be determined by the few largest messages alone.
    """
    design = np.column_stack([np.ones_like(n), n]) / t[:, None]
    (alpha, inverse_beta), *_ = np.linalg.lstsq(design, np.ones_like(t), rcond=None)
    return float(alpha), float(1.0 / inverse_beta)


def main() -> None:
    """Fit every available configuration, draw both panels, write the table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--tag", default=None, help="suffix of the figure file (default: directory name)")
    args = parser.parse_args()
    tag = args.tag or args.results_dir.name

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    table = []
    for key, filename, label, color, marker in CONFIGS:
        path = args.results_dir / filename
        if not path.exists():
            print(f"skipping {key}: {path} not found")
            continue
        hosts, n, t = read(path)
        alpha, beta = fit(n, t)
        grid = np.logspace(math.log10(n.min()), math.log10(n.max()), 200)
        model = alpha + grid / beta
        axes[0].loglog(n, t * 1e6, marker, color=color, ms=6, label=f"{label}: measured")
        axes[0].loglog(grid, model * 1e6, "-", color=color, lw=1.1,
                       label=f"fit: $\\alpha$={alpha * 1e6:.2f} µs, $\\beta$={beta / 1e9:.1f} GB/s")
        axes[1].loglog(n, n / t / 1e9, marker, color=color, ms=6, label=f"{label}: measured")
        axes[1].loglog(grid, grid / model / 1e9, "-", color=color, lw=1.1, label=f"{label}: $n/(\\alpha+n/\\beta)$")
        row = {
            "config": key,
            "hosts": hosts,
            "alpha_us": f"{alpha * 1e6:.4f}",
            "beta_GBps": f"{beta / 1e9:.4f}",
            "T_8bytes_us": f"{t[0] * 1e6:.4f}",
            "bandwidth_max_GBps": f"{(n / t).max() / 1e9:.4f}",
            "n_half_bytes": f"{alpha * beta:.0f}",
        }
        for size in HALO_SIZES:
            message = alpha + 8.0 * size / beta
            row[f"T_8N_N{size}_us"] = f"{message * 1e6:.4f}"
            row[f"halo_2msg_N{size}_us"] = f"{2.0 * message * 1e6:.4f}"
        table.append(row)
    if not table:
        raise SystemExit("no ping-pong data found")

    axes[0].set(xlabel="message size $n$ (bytes)", ylabel="one-way time $T(n)$ (µs)", title="(a) One-way time")
    axes[1].set(xlabel="message size $n$ (bytes)", ylabel="bandwidth $n/T(n)$ (GB/s)", title="(b) Bandwidth")
    for axis in axes:
        axis.grid(alpha=0.2, which="both")
        axis.legend(fontsize=8.5, frameon=False)
    fig.suptitle(f"Ping-pong, {tag}", fontsize=11)
    fig.tight_layout(w_pad=2.0)
    (ROOT / "figures").mkdir(exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"a4_pingpong_{tag}.{extension}", dpi=180)
    plt.close(fig)

    out = args.results_dir / "pingpong_fit.csv"
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print("\n".join(f"  {k}: {v}" for k, v in row.items()))
        print()
    print(f"wrote {out} and figures/a4_pingpong_{tag}.pdf/png")


if __name__ == "__main__":
    main()
