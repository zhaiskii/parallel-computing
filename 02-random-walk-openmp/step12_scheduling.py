"""Step 12: compare OpenMP schedules at the largest available thread count."""

from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "step12"
FIGURES = ROOT / "figures"
FLAGS = ["-O3", "-std=c++17", "-fopenmp"]
L, K, SEED = 128, 64, 12345
SCHEDULES = ["static", "static,1", "dynamic,1", "dynamic,8", "guided,1"]
REPETITIONS = 3
N_MIDDLE = 448_960
# Match the expected total steps N*x0*(L-x0) to the x0=64 experiment.
N_EDGE = round(N_MIDDLE * (64 * 64) / (1 * 127) / K) * K
N_BY_X0 = {64: N_MIDDLE, 1: N_EDGE}


def save_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def field(output, label, convert=float):
    match = re.search(r"^" + re.escape(label) + r":\s*(\S+)\s*$", output,
                      re.MULTILINE)
    if not match:
        raise ValueError(f"Missing {label}:\n{output}")
    return convert(match.group(1))


def benchmark():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    available = sorted(os.sched_getaffinity(0))
    threads = len(available)
    base_env = {key: value for key, value in os.environ.items()
                if not key.startswith(("OMP_", "GOMP_"))}
    settings = {
        "OMP_DYNAMIC": "FALSE",
        "OMP_NUM_THREADS": str(threads),
        "OMP_THREAD_LIMIT": str(threads),
        "OMP_PROC_BIND": "spread",
        "OMP_PLACES": "cores",
    }
    base_env.update(settings)
    source = ROOT / "part_b.cpp"
    assert re.search(r"const int K\s*=\s*64\s*;", source.read_text())
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "L": L,
        "K": K,
        "seed": SEED,
        "N_by_x0": N_BY_X0,
        "expected_steps_by_x0": {
            x0: n * x0 * (L - x0) for x0, n in N_BY_X0.items()
        },
        "schedules": SCHEDULES,
        "repetitions": REPETITIONS,
        "actual_threads_requested": threads,
        "available_logical_cpus": available,
        "environment_except_schedule": settings,
        "compiler": subprocess.check_output(
            ["g++", "--version"], text=True).splitlines()[0],
        "compiler_flags": FLAGS,
        "os": platform.platform(),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "timing": (
            "One discarded warm-up and three measured fresh processes per "
            "configuration; minimum measured omp_get_wtime interval reported."
        ),
    }
    rows = []
    expected = {}
    with tempfile.TemporaryDirectory(prefix="phys421-step12-") as temp:
        binary = Path(temp) / "part_b"
        subprocess.run(["g++", *FLAGS, str(source), "-o", str(binary)], check=True)

        def run(x0, schedule):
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
            actual = field(output, "Actual OpenMP threads", int)
            if actual != threads:
                raise RuntimeError(f"Requested {threads} threads, got {actual}")
            row = {
                "x0": x0,
                "N": n,
                "schedule": schedule,
                "threads": actual,
                "seconds": field(output, "Wall time (s)"),
                "H": field(output, "Right-boundary hit count (H)", int),
                "tot_T": field(output, "Total step count (tot_T)", int),
            }
            if not math.isfinite(row["seconds"]) or row["seconds"] <= 0:
                raise RuntimeError(f"Invalid runtime: {row['seconds']}")
            counts = (row["H"], row["tot_T"])
            if x0 in expected and counts != expected[x0]:
                raise RuntimeError("Integer results changed with schedule")
            expected.setdefault(x0, counts)
            return row

        for x0 in (64, 1):
            for schedule in SCHEDULES:
                for repetition in range(REPETITIONS + 1):
                    row = run(x0, schedule)
                    row.update(
                        phase="warmup" if repetition == 0 else "measured",
                        repetition=repetition,
                    )
                    rows.append(row)
                    save_csv(RESULTS / "runs.csv", rows)
                    print(
                        f"x0={x0:2} {schedule:9} {row['phase']:8} "
                        f"{repetition}: {row['seconds']:.6f} s",
                        flush=True,
                    )
    metadata["integer_results_by_x0"] = {
        x0: {"H": counts[0], "tot_T": counts[1]}
        for x0, counts in expected.items()
    }
    metadata["load_average_after"] = os.getloadavg()
    (RESULTS / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return summarize_and_plot()


def summarize_and_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metadata = json.loads((RESULTS / "metadata.json").read_text())
    with (RESULTS / "runs.csv").open() as file:
        rows = [row for row in csv.DictReader(file)
                if row["phase"] == "measured"]
    summary = []
    for x0 in (64, 1):
        for schedule in SCHEDULES:
            times = [float(row["seconds"]) for row in rows
                     if int(row["x0"]) == x0 and row["schedule"] == schedule]
            if len(times) != REPETITIONS:
                raise RuntimeError(f"Expected {REPETITIONS} times, got {len(times)}")
            summary.append({
                "x0": x0,
                "N": N_BY_X0[x0],
                "schedule": schedule,
                "threads": metadata["actual_threads_requested"],
                "min_seconds": min(times),
                "max_seconds": max(times),
                "mean_seconds": sum(times) / len(times),
            })
    save_csv(RESULTS / "summary.csv", summary)

    for x0 in (64, 1):
        selected = [row for row in summary if row["x0"] == x0]
        fig, ax = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
        bars = ax.bar([row["schedule"] for row in selected],
                      [row["min_seconds"] for row in selected])
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        ax.set(
            xlabel="OpenMP schedule (chunk size is measured in blocks)",
            ylabel="Runtime (s), minimum of 3",
            title=f"Schedule comparison: L={L}, x0={x0}, "
                  f"N={N_BY_X0[x0]}, m={metadata['actual_threads_requested']}",
        )
        ax.set_ylim(0, max(row["min_seconds"] for row in selected) * 1.18)
        ax.grid(axis="y", alpha=0.3)
        for extension in ("png", "pdf"):
            fig.savefig(FIGURES / f"step12_runtime_x0_{x0}.{extension}", dpi=180)
        plt.close(fig)

    lines = [
        "# Step 12: schedule comparison",
        "",
        f"L={L}, K={K}, base seed={SEED}, and "
        f"m={metadata['actual_threads_requested']} actual OpenMP threads.",
        f"N={N_BY_X0[64]} for x0=64 and N={N_BY_X0[1]} for x0=1. "
        "The second N makes the two cases have nearly equal expected total steps.",
        "One warm-up was discarded and the minimum of three measured runs is reported.",
        "",
        "| x0 | N | Schedule | Minimum (s) | Maximum (s) |",
        "|---:|---:|:---|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['x0']} | {row['N']} | {row['schedule']} | "
            f"{row['min_seconds']:.6f} | {row['max_seconds']:.6f} |"
        )
    lines.append("")
    for x0 in (64, 1):
        selected = [row for row in summary if row["x0"] == x0]
        fastest = min(selected, key=lambda row: row["min_seconds"])
        slowest = max(selected, key=lambda row: row["min_seconds"])
        lines.append(
            f"For x0={x0}, {fastest['schedule']} is the fastest observed schedule "
            f"({fastest['min_seconds']:.6f} s); {slowest['schedule']} is the "
            f"slowest ({slowest['min_seconds']:.6f} s), a measured ratio of "
            f"{slowest['min_seconds'] / fastest['min_seconds']:.3f}."
        )
        overlaps = [row["schedule"] for row in selected
                    if row["schedule"] != fastest["schedule"]
                    and row["min_seconds"] <= fastest["max_seconds"]
                    and fastest["min_seconds"] <= row["max_seconds"]]
        if overlaps:
            lines.append(
                f"Its measured range overlaps with {', '.join(overlaps)}, so "
                "three repetitions do not establish a reliable advantage over "
                "those schedules."
            )
    lines += [
        "",
        "These timings are observed evidence for this computer and workload. "
        "Possible explanations are evaluated with the per-thread work measurements "
        "in step 13. Small chunks can improve work distribution but require more "
        "runtime scheduling operations; static scheduling has less assignment "
        "overhead but cannot react to blocks whose walks happen to take longer. "
        "A schedule with better measured work balance need not be faster if its "
        "scheduling overhead is larger.",
        "",
        "Every run reproduced the same integer hit and total-step counts for its "
        "starting position, so changing the schedule did not change the experiment.",
        "",
    ]
    (RESULTS / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return summary


if __name__ == "__main__":
    benchmark()
