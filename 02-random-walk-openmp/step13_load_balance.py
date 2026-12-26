"""Step 13: per-thread work diagnostics for every required schedule."""

from pathlib import Path
from datetime import datetime, timezone
import csv
import json
import os
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "step13"
FIGURES = ROOT / "figures"
FLAGS = ["-O3", "-std=c++17", "-fopenmp"]
L, K, SEED = 128, 64, 12345
N_BY_X0 = {64: 448_960, 1: 14_479_872}
SCHEDULES = ["static", "static,1", "dynamic,1", "dynamic,8", "guided,1"]


def save_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scalar(output, label):
    match = re.search(r"^" + re.escape(label) + r":\s*(\d+)\s*$", output,
                      re.MULTILINE)
    if not match:
        raise ValueError(f"Missing {label}:\n{output}")
    return int(match.group(1))


def run_diagnostics():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    available = sorted(os.sched_getaffinity(0))
    threads = len(available)
    base_env = {key: value for key, value in os.environ.items()
                if not key.startswith(("OMP_", "GOMP_"))}
    base_env.update(
        OMP_DYNAMIC="FALSE",
        OMP_NUM_THREADS=str(threads),
        OMP_THREAD_LIMIT=str(threads),
        OMP_PROC_BIND="spread",
        OMP_PLACES="cores",
    )
    source = ROOT / "part_b_diagnostic.cpp"
    rows = []
    summaries = []
    with tempfile.TemporaryDirectory(prefix="phys421-step13-") as temp:
        binary = Path(temp) / "part_b_diagnostic"
        subprocess.run(["g++", *FLAGS, str(source), "-o", str(binary)], check=True)
        for x0 in (64, 1):
            for schedule in SCHEDULES:
                env = dict(base_env, OMP_SCHEDULE=schedule)
                n = N_BY_X0[x0]
                result = subprocess.run(
                    [str(binary), f"L={L}", f"x0={x0}", f"N={n}",
                     f"seed={SEED}"],
                    env=env, text=True, capture_output=True, check=True, timeout=180,
                )
                if result.stderr:
                    raise RuntimeError(result.stderr)
                output = result.stdout
                actual = scalar(output, "Actual OpenMP threads")
                total_steps = scalar(output, "Total step count (tot_T)")
                if actual != threads:
                    raise RuntimeError(f"Requested {threads} threads, got {actual}")
                matches = re.findall(
                    r"^Thread diagnostic: thread=(\d+) walks=(\d+) steps=(\d+)$",
                    output, re.MULTILINE,
                )
                if len(matches) != actual:
                    raise RuntimeError("Missing per-thread diagnostics")
                case = []
                for thread, walks, steps in matches:
                    row = {
                        "x0": x0,
                        "N": n,
                        "schedule": schedule,
                        "threads": actual,
                        "thread": int(thread),
                        "walks": int(walks),
                        "steps": int(steps),
                    }
                    rows.append(row)
                    case.append(row)
                if sum(row["walks"] for row in case) != n:
                    raise RuntimeError("Per-thread walk counts do not sum to N")
                if sum(row["steps"] for row in case) != total_steps:
                    raise RuntimeError("Per-thread steps do not sum to tot_T")
                average = total_steps / actual
                imbalance = max(row["steps"] for row in case) / average
                walk_imbalance = max(row["walks"] for row in case) / (n / actual)
                summaries.append({
                    "x0": x0,
                    "N": n,
                    "schedule": schedule,
                    "threads": actual,
                    "total_steps": total_steps,
                    "min_walks": min(row["walks"] for row in case),
                    "max_walks": max(row["walks"] for row in case),
                    "min_steps": min(row["steps"] for row in case),
                    "max_steps": max(row["steps"] for row in case),
                    "walk_imbalance": walk_imbalance,
                    "work_imbalance_I": imbalance,
                })
                print(f"x0={x0:2} {schedule:9} I={imbalance:.5f}", flush=True)
    save_csv(RESULTS / "per_thread.csv", rows)
    save_csv(RESULTS / "summary.csv", summaries)
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "L": L,
        "K": K,
        "seed": SEED,
        "N_by_x0": N_BY_X0,
        "schedules": SCHEDULES,
        "actual_threads": threads,
        "environment": {
            key: base_env[key] for key in (
                "OMP_DYNAMIC", "OMP_NUM_THREADS", "OMP_THREAD_LIMIT",
                "OMP_PROC_BIND", "OMP_PLACES",
            )
        },
        "compiler": subprocess.check_output(
            ["g++", "--version"], text=True).splitlines()[0],
        "compiler_flags": FLAGS,
        "diagnostic_method": (
            "Private walk and step counters are written to one unique array "
            "element per thread exactly once after the omp for loop."
        ),
        "imbalance_formula": "I = max(W_j) / (sum(W_j) / m)",
    }
    (RESULTS / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    make_plots(rows, threads)
    write_report(summaries)


def make_plots(rows, threads):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for x0 in (64, 1):
        fig, axes = plt.subplots(5, 1, figsize=(8.0, 10.5), sharex=True,
                                 layout="constrained")
        selected = [row for row in rows if row["x0"] == x0]
        maximum = max(row["steps"] for row in selected)
        for ax, schedule in zip(axes, SCHEDULES):
            case = [row for row in selected if row["schedule"] == schedule]
            case.sort(key=lambda row: row["thread"])
            ax.bar([row["thread"] for row in case],
                   [row["steps"] for row in case])
            ax.set_ylabel("steps")
            ax.set_title(schedule, loc="left", fontsize=10)
            ax.set_ylim(0, maximum * 1.05)
            ax.grid(axis="y", alpha=0.25)
        axes[-1].set_xlabel("OpenMP thread ID")
        axes[-1].set_xticks(range(threads))
        fig.suptitle(
            f"Per-thread simulated work: L={L}, x0={x0}, "
            f"N={N_BY_X0[x0]}, m={threads}"
        )
        for extension in ("png", "pdf"):
            fig.savefig(FIGURES / f"step13_work_x0_{x0}.{extension}", dpi=180)
        plt.close(fig)


def write_report(summaries):
    timing_path = ROOT / "results" / "step12" / "summary.csv"
    with timing_path.open() as file:
        timings = list(csv.DictReader(file))
    lines = [
        "# Step 13: per-thread work and imbalance",
        "",
        f"L={L}, K={K}, base seed={SEED}; diagnostics use the same N values "
        "and schedules as step 12. W_j is the total number of simulated steps "
        "completed by thread j.",
        "",
        "| x0 | Schedule | Walk range per thread | Step range per thread | I |",
        "|---:|:---|:---|:---|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['x0']} | {row['schedule']} | "
            f"{row['min_walks']}–{row['max_walks']} | "
            f"{row['min_steps']}–{row['max_steps']} | "
            f"{row['work_imbalance_I']:.5f} |"
        )
    lines.append("")
    for x0 in (64, 1):
        selected = [row for row in summaries if row["x0"] == x0]
        best = min(selected, key=lambda row: row["work_imbalance_I"])
        worst = max(selected, key=lambda row: row["work_imbalance_I"])
        timing_case = [row for row in timings if int(row["x0"]) == x0]
        fastest = min(timing_case, key=lambda row: float(row["min_seconds"]))
        lines.append(
            f"For x0={x0}, {best['schedule']} has the smallest observed work "
            f"imbalance (I={best['work_imbalance_I']:.5f}), while "
            f"{worst['schedule']} has the largest "
            f"(I={worst['work_imbalance_I']:.5f})."
        )
        fastest_balance = next(
            row for row in selected if row["schedule"] == fastest["schedule"]
        )
        lines.append(
            f"The fastest step 12 schedule was {fastest['schedule']} at "
            f"{float(fastest['min_seconds']):.6f} s, with "
            f"I={fastest_balance['work_imbalance_I']:.5f}; the smallest-I "
            f"schedule was {best['schedule']}, which took "
            f"{float(next(row for row in timing_case if row['schedule'] == best['schedule'])['min_seconds']):.6f} s."
        )
    lines += [
        "",
        "I=1 would mean that no thread performed more steps than the per-thread "
        "average; larger values show that the most heavily loaded thread did "
        "more work than average. Static schedules can give nearly equal walk "
        "counts while still producing unequal W_j because random walks have "
        "different durations. Dynamic and guided schedules can redistribute "
        "blocks as threads finish, but small chunks require more scheduling "
        "operations.",
        "",
        "The diagnostic executable was run separately from the step 12 timing "
        "executable. Consequently, these counters do not alter the principal "
        "timings. Compare I with the step 12 runtimes: lower I alone does not "
        "guarantee a shorter runtime, because scheduling overhead and execution "
        "effects also contribute.",
        "",
    ]
    (RESULTS / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    run_diagnostics()
