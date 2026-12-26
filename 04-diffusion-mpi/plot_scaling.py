#!/usr/bin/env python3
"""Strong-scaling analysis for Part C (questions 8, 9 and 10).

Reads runs.csv of the one-node job (results/scaling1-<jobid>/) and, when given,
of the two-node job (results/twonode-<jobid>/). Every configuration was measured
several times; the shortest time is used throughout. Produces

  figures/a4_scaling_<tag>.{pdf,png}   t(P), S(P), E(P) and t_comm/t for both grid
                                       sizes, with the two-node points added (Q8, Q9)
  ONE_NODE_DIR/scaling_table.csv       the numbers behind the figure, with the halo
                                       time predicted from the ping-pong fit (Q6 vs Q8)
  TWO_NODE_DIR/two_node_table.csv      P=64 on one node vs 32+32 vs 128 (Q9)
  stdout                               1D strips vs 2D blocks estimate for N=4096 (Q10)

Usage: plot_scaling.py ONE_NODE_DIR [--two-node DIR] [--pingpong-fit CSV] [--tag TAG]

The ping-pong fit CSV is written by plot_pingpong.py; by default it is looked up
in the two-node directory.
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
SIZES = (1024, 4096)
ONE_NODE_PROCS = (1, 2, 4, 8, 16, 32, 64)
COLORS = {1024: "#176b8a", 4096: "#bd5728"}
BYTES_PER_CELL = 8  # one double
# Question 10: process grids for the 2D decomposition, rows x columns of blocks.
Q10_N = 4096
Q10_GRIDS = {16: (4, 4), 64: (8, 8), 128: (8, 16)}


def read_runs(path: Path) -> list[dict[str, str]]:
    """Return the rows of a runs.csv written by the batch scripts."""
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise SystemExit(f"{path} has no runs")
    return rows


def best_of(rows: list[dict[str, str]], label_of: str) -> dict[tuple[int, str], dict[str, float | int | str]]:
    """Shortest run per (N, label), where label is the column named by label_of (P or config)."""
    best: dict[tuple[int, str], dict[str, float | int | str]] = {}
    for row in rows:
        key = (int(row["N"]), row[label_of])
        time_s = float(row["time_s"])
        current = best.get(key)
        if current is None or time_s < float(current["time_s"]):
            best[key] = {
                "N": int(row["N"]),
                "P": int(row["P"]),
                "steps": int(row["steps"]),
                "nodes": int(row["nodes"]),
                "ranks_per_node": int(row["ranks_per_node"]),
                "time_s": time_s,
                "tcomm_max_s": float(row["tcomm_max_s"]),
                "tcomm_avg_s": float(row["tcomm_avg_s"]),
                "reps": 0,
            }
        best[key]["reps"] = int(best[key]["reps"]) + 1
    return best


def read_pingpong_fit(path: Path) -> dict[str, tuple[float, float]]:
    """Return {config: (alpha in s, beta in B/s)} from pingpong_fit.csv."""
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    return {row["config"]: (float(row["alpha_us"]) * 1e-6, float(row["beta_GBps"]) * 1e9) for row in rows}


def halo_time(alpha: float, beta: float, n_bytes: int, messages: int) -> float:
    """Latency-bandwidth model for one halo exchange: messages * alpha + bytes / beta."""
    return messages * alpha + n_bytes / beta


def bytes_and_messages(N: int, block_rows: int, block_cols: int) -> tuple[int, int]:
    """Bytes sent per rank per step and number of messages for a block_rows x block_cols process grid.

    A rank owns a block of N/block_rows lines and N/block_cols columns and exchanges
    one edge line with each neighbour. block_cols == 1 is the strip decomposition of
    the program (no left/right neighbours). Every cell is one double (BYTES_PER_CELL).

    Args:
        N: grid size.
        block_rows: number of blocks along the row index i (P for strips).
        block_cols: number of blocks along the column index j (1 for strips).

    Returns:
        (bytes sent by one rank in one step, messages sent by one rank in one step).
    """
    rows_per_rank = N // block_rows
    cols_per_rank = N // block_cols
    # Two row edges (top and bottom), each one line of the block's width.
    bytes_sent = 2 * cols_per_rank * BYTES_PER_CELL
    messages = 2
    if block_cols > 1:  # with several blocks per line there are also left and right neighbours
        bytes_sent += 2 * rows_per_rank * BYTES_PER_CELL
        messages += 2
    return bytes_sent, messages


def question_10(fits: dict[str, tuple[float, float]]) -> None:
    """Print the 1D-versus-2D estimate for N = Q10_N and the grids in Q10_GRIDS."""
    print(f"\nQuestion 10: N={Q10_N}, bytes and messages sent by one rank per step")
    print(f"{'P':>4} {'grid':>6} {'1D bytes':>9} {'1D msgs':>7} {'2D bytes':>9} {'2D msgs':>7}", end="")
    for config in fits:
        print(f" {'1D ' + config:>14} {'2D ' + config:>14}", end="")
    print()
    for P, (rows, cols) in Q10_GRIDS.items():
        b1, m1 = bytes_and_messages(Q10_N, P, 1)
        b2, m2 = bytes_and_messages(Q10_N, rows, cols)
        print(f"{P:>4} {rows:>2}x{cols:<3} {b1:>9} {m1:>7} {b2:>9} {m2:>7}", end="")
        for alpha, beta in fits.values():
            t1 = halo_time(alpha, beta, b1, m1) * 1e6
            t2 = halo_time(alpha, beta, b2, m2) * 1e6
            print(f" {t1:>11.2f} us {t2:>11.2f} us", end="")
        print()
    for config, (alpha, beta) in fits.items():
        print(
            f"  {config}: 2D pays off when the saved transfer time exceeds the two extra latencies, "
            f"i.e. when (bytes_1D - bytes_2D) / beta > 2 alpha = {2 * alpha * 1e6:.2f} us, "
            f"which is {2 * alpha * beta:.0f} bytes of saved traffic."
        )
    print("  Column edges are not contiguous in memory, so a 2D code also pays for packing them.")


def draw(
    one: dict[tuple[int, str], dict[str, float | int | str]],
    two: dict[tuple[int, str], dict[str, float | int | str]],
    tag: str,
) -> None:
    """Draw the four panels of question 8 with the two-node points of question 9 added."""
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    (ax_t, ax_s), (ax_e, ax_c) = axes
    for N in SIZES:
        color = COLORS[N]
        procs = [P for P in ONE_NODE_PROCS if (N, str(P)) in one]
        if not procs:
            continue
        t = np.array([float(one[(N, str(P))]["time_s"]) for P in procs])
        tc = np.array([float(one[(N, str(P))]["tcomm_max_s"]) for P in procs])
        p = np.array(procs, dtype=float)
        t1 = t[0] if procs[0] == 1 else float("nan")
        ax_t.loglog(p, t, "o-", color=color, ms=5, lw=1.2, label=f"$N={N}$, one node")
        ax_t.loglog(p, t1 / p, ":", color=color, lw=1.0, label=f"$N={N}$, ideal $t(1)/P$")
        ax_s.loglog(p, t1 / t, "o-", color=color, ms=5, lw=1.2, label=f"$N={N}$, one node")
        ax_e.semilogx(p, t1 / t / p, "o-", color=color, ms=5, lw=1.2, label=f"$N={N}$, one node")
        ax_c.semilogx(p, tc / t, "o-", color=color, ms=5, lw=1.2, label=f"$N={N}$, one node")
        for config, marker, text in (("P128", "s", "2 nodes, 64+64"), ("P64x2", "^", "2 nodes, 32+32")):
            run = two.get((N, config))
            if run is None:
                continue
            P = float(run["P"])
            tt, cc = float(run["time_s"]), float(run["tcomm_max_s"])
            style = {"marker": marker, "color": color, "ms": 7, "mfc": "none", "mew": 1.4, "ls": "none"}
            ax_t.loglog([P], [tt], label=f"$N={N}$, {text}", **style)
            ax_s.loglog([P], [t1 / tt], **style)
            ax_e.semilogx([P], [t1 / tt / P], **style)
            ax_c.semilogx([P], [cc / tt], **style)
    all_p = sorted({float(run["P"]) for run in list(one.values()) + list(two.values())})
    ideal = np.array([all_p[0], all_p[-1]])
    ax_s.loglog(ideal, ideal, "--", color="#555555", lw=1.0, label="ideal $S=P$")
    ax_e.axhline(1.0, color="#555555", ls="--", lw=1.0, label="ideal $E=1$")
    ax_t.set(xlabel="processes $P$", ylabel="loop time $t(P)$ (s)", title="(a) Time")
    ax_s.set(xlabel="processes $P$", ylabel="speedup $S(P)=t(1)/t(P)$", title="(b) Speedup")
    ax_e.set(xlabel="processes $P$", ylabel="efficiency $E(P)=S(P)/P$", title="(c) Efficiency", ylim=(0, 1.3))
    ax_c.set(xlabel="processes $P$", ylabel=r"$t_{\rm comm}^{\max}/t$", title="(d) Halo-exchange share of the time")
    ax_c.set_ylim(bottom=0)
    for axis in axes.flat:
        axis.set_xticks(all_p)
        axis.set_xticklabels([f"{int(p)}" for p in all_p])
        axis.grid(alpha=0.2, which="both")
    ax_t.legend(fontsize=8, frameon=False)
    ax_s.legend(fontsize=8, frameon=False)
    ax_e.legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle(f"Strong scaling of the diffusion stencil, {tag} (squares, $D=0.1$, shortest of 3 runs)", fontsize=11)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"a4_scaling_{tag}.{extension}", dpi=180)
    plt.close(fig)


def write_table(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows as CSV with the keys of the first row as header."""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def scaling_rows(
    one: dict[tuple[int, str], dict[str, float | int | str]],
    two: dict[tuple[int, str], dict[str, float | int | str]],
    fits: dict[str, tuple[float, float]],
) -> list[dict[str, object]]:
    """One row per configuration: times, speedup, efficiency, t_comm and the predicted halo time."""
    rows: list[dict[str, object]] = []
    for N in SIZES:
        reference = one.get((N, "1"))
        t1 = float(reference["time_s"]) if reference else float("nan")
        entries = [(f"1 node, {P} ranks", one[(N, str(P))]) for P in ONE_NODE_PROCS if (N, str(P)) in one]
        for config, text in (("P64x2", "2 nodes, 32+32"), ("P128", "2 nodes, 64+64")):
            if (N, config) in two:
                entries.append((text, two[(N, config)]))
        for placement, run in entries:
            t, tc, steps = float(run["time_s"]), float(run["tcomm_max_s"]), int(run["steps"])
            row: dict[str, object] = {
                "N": N,
                "P": int(run["P"]),
                "placement": placement,
                "steps": steps,
                "runs": int(run["reps"]),
                "min_time_s": f"{t:.6f}",
                "time_per_step_us": f"{t / steps * 1e6:.3f}",
                "speedup": f"{t1 / t:.4f}",
                "efficiency": f"{t1 / t / int(run['P']):.4f}",
                "tcomm_max_s": f"{tc:.6f}",
                "tcomm_avg_s": f"{float(run['tcomm_avg_s']):.6f}",
                "tcomm_fraction": f"{tc / t:.4f}",
                "tcomm_max_per_step_us": f"{tc / steps * 1e6:.3f}",
            }
            for config, (alpha, beta) in fits.items():
                predicted = halo_time(alpha, beta, 2 * BYTES_PER_CELL * N, 2)
                row[f"predicted_halo_{config}_us"] = f"{predicted * 1e6:.3f}"
            rows.append(row)
    return rows


def two_node_rows(
    one: dict[tuple[int, str], dict[str, float | int | str]],
    two: dict[tuple[int, str], dict[str, float | int | str]],
) -> list[dict[str, object]]:
    """Question 9: 64 ranks on one node against 32+32 and against 128 on two nodes."""
    rows: list[dict[str, object]] = []
    for N in SIZES:
        base = one.get((N, "64"))
        if base is None:
            continue
        t64 = float(base["time_s"])
        for placement, run in (("1 node, 64 ranks", base), ("2 nodes, 32+32", two.get((N, "P64x2"))), ("2 nodes, 64+64", two.get((N, "P128")))):
            if run is None:
                continue
            t = float(run["time_s"])
            rows.append(
                {
                    "N": N,
                    "placement": placement,
                    "P": int(run["P"]),
                    "min_time_s": f"{t:.6f}",
                    "relative_to_64_one_node": f"{t / t64:.4f}",
                    "tcomm_max_s": f"{float(run['tcomm_max_s']):.6f}",
                    "tcomm_fraction": f"{float(run['tcomm_max_s']) / t:.4f}",
                    "cells_per_rank": N * N // int(run["P"]),
                    "working_set_per_rank_MiB": f"{2 * BYTES_PER_CELL * N * N / int(run['P']) / 2**20:.2f}",
                }
            )
    return rows


def main() -> None:
    """Read the jobs, draw the figure, write the tables, print the estimates."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("one_node_dir", type=Path)
    parser.add_argument("--two-node", type=Path, default=None, help="results directory of two_nodes.sh")
    parser.add_argument("--pingpong-fit", type=Path, default=None, help="pingpong_fit.csv (default: in --two-node)")
    parser.add_argument("--tag", default="irgetas", help="suffix of the figure file")
    args = parser.parse_args()

    one = best_of(read_runs(args.one_node_dir / "runs.csv"), "P")
    two = best_of(read_runs(args.two_node / "runs.csv"), "config") if args.two_node else {}
    fit_path = args.pingpong_fit or (args.two_node / "pingpong_fit.csv" if args.two_node else None)
    fits = read_pingpong_fit(fit_path) if fit_path and fit_path.exists() else {}
    if fit_path and not fits:
        print(f"note: {fit_path} not found; run plot_pingpong.py first for the halo prediction")

    draw(one, two, args.tag)
    table = scaling_rows(one, two, fits)
    write_table(args.one_node_dir / "scaling_table.csv", table)
    print(f"{'N':>5} {'P':>4} {'placement':<18} {'t (s)':>9} {'us/step':>8} {'S':>7} {'E':>6} {'tcomm/t':>8} {'tcomm us/step':>13}")
    for row in table:
        print(
            f"{row['N']:>5} {row['P']:>4} {row['placement']:<18} {row['min_time_s']:>9} {row['time_per_step_us']:>8} "
            f"{row['speedup']:>7} {row['efficiency']:>6} {row['tcomm_fraction']:>8} {row['tcomm_max_per_step_us']:>13}"
        )
    for config, (alpha, beta) in fits.items():
        print(
            f"predicted halo exchange ({config}): "
            + ", ".join(f"N={N}: {halo_time(alpha, beta, 2 * BYTES_PER_CELL * N, 2) * 1e6:.2f} us" for N in SIZES)
        )
    if two:
        rows = two_node_rows(one, two)
        if rows:
            write_table(args.two_node / "two_node_table.csv", rows)
            print("\nQuestion 9 (times relative to 64 ranks on one node):")
            for row in rows:
                print(
                    f"  N={row['N']} {row['placement']:<18} t={row['min_time_s']} s  ratio={row['relative_to_64_one_node']}"
                    f"  tcomm/t={row['tcomm_fraction']}  working set/rank={row['working_set_per_rank_MiB']} MiB"
                )
    question_10(fits or {"(no ping-pong fit yet)": (math.nan, math.nan)})
    print(f"\nwrote {args.one_node_dir / 'scaling_table.csv'} and figures/a4_scaling_{args.tag}.pdf/png")


if __name__ == "__main__":
    main()
