#!/usr/bin/env python3
"""Validate a Shabyt array's logs and plot RMS errors against exact theory."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS = [12345, 23456, 34567, 45678, 56789, 67890, 78901, 89012, 90123, 101234]
SAMPLE_SIZES = [1000, 10000, 100000, 1000000]


def read_results(log_dir: Path, array_id: str) -> list[dict]:
    """Require exactly one valid result for each of the 40 array elements."""
    rows = []
    for task in range(40):
        path = log_dir / f"rw-sweep-{array_id}_{task}.out"
        lines = [line for line in path.read_text().splitlines() if line.startswith("RESULT ")]
        if len(lines) != 1:
            raise ValueError(f"{path}: expected one RESULT line, got {len(lines)}")
        row = dict(token.split("=", 1) for token in lines[0].split()[1:])
        for key in ("task_id", "L", "x0", "K", "N", "seed", "threads", "H", "tot_T"):
            row[key] = int(row[key])
        for key in ("P_hat", "T_hat", "seconds"):
            row[key] = float(row[key])
        expected = (task, SAMPLE_SIZES[task // 10], SEEDS[task % 10], 32, 8, 64, 1)
        observed = tuple(row[key] for key in ("task_id", "N", "seed", "L", "x0", "K", "threads"))
        if row["array_job_id"] != array_id or observed != expected:
            raise ValueError(f"Incorrect metadata in {path}")
        if not 0 <= row["H"] <= row["N"] or row["tot_T"] <= 0 or row["seconds"] <= 0:
            raise ValueError(f"Invalid counts or timing in {path}")
        probability = row["H"] / row["N"]
        duration = row["tot_T"] / row["N"]
        if not np.isclose(probability, row["P_hat"], rtol=1e-14, atol=0):
            raise ValueError(f"Probability disagrees with hit count in {path}")
        if not np.isclose(duration, row["T_hat"], rtol=1e-14, atol=0):
            raise ValueError(f"Mean duration disagrees with step count in {path}")
        row["P_hat"], row["T_hat"] = probability, duration
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a nonempty table with column names taken from its first row."""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def exact_variances(length: int, start: int) -> tuple[float, float]:
    """Compute single-walk variances; check duration theory via first-step equations."""
    probability = start / length
    mean = start * (length - start)
    variance_time = mean * (length * length - 2 - 2 * mean) / 3
    # E[T_i^2] = 1 + E[T_{i-1}] + E[T_{i+1}]
    #              + (E[T_{i-1}^2] + E[T_{i+1}^2]) / 2.
    interior = np.arange(1, length)
    means = np.arange(length + 1) * (length - np.arange(length + 1))
    matrix = np.eye(length - 1) - 0.5 * np.eye(length - 1, k=1) - 0.5 * np.eye(length - 1, k=-1)
    second_moments = np.linalg.solve(matrix, 1 + means[interior - 1] + means[interior + 1])
    if not np.isclose(second_moments[start - 1] - mean**2, variance_time):
        raise ValueError("First-step calculation disagrees with duration variance formula")
    return probability * (1 - probability), variance_time


def main() -> None:
    """Collect raw data, compute RMS errors over ten seeds, and save figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--array-id", required=True)
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = read_results(args.log_dir, args.array_id)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    variance_p, variance_t = exact_variances(32, 8)
    summary = []
    for size in SAMPLE_SIZES:
        group = [row for row in rows if row["N"] == size]
        rms_p = float(np.sqrt(np.mean([(row["P_hat"] - 0.25) ** 2 for row in group])))
        rms_t = float(np.sqrt(np.mean([(row["T_hat"] - 192) ** 2 for row in group])))
        theory_p, theory_t = np.sqrt(variance_p / size), np.sqrt(variance_t / size)
        summary.append({"N": size, "seeds": len(group), "rms_P": rms_p, "theory_P": theory_p,
                        "ratio_P": rms_p / theory_p, "rms_T": rms_t, "theory_T": theory_t,
                        "ratio_T": rms_t / theory_t})
    write_csv(args.output_dir / "runs.csv", rows)
    write_csv(args.output_dir / "rmse.csv", summary)
    slopes = {
        observable: float(np.polyfit(np.log10(SAMPLE_SIZES), np.log10([row[f"rms_{observable}"] for row in summary]), 1)[0])
        for observable in ("P", "T")
    }
    metadata = {"array_job_id": args.array_id, "L": 32, "x0": 8, "K": 64, "seeds": SEEDS,
                "sample_sizes": SAMPLE_SIZES, "exact_P": 0.25, "exact_T": 192,
                "single_walk_variance_P": variance_p, "single_walk_variance_T": variance_t,
                "reference": "sqrt(single_walk_variance / N); no fit to observed errors",
                "rms_definition": "sqrt(mean_over_10_seeds((estimate - exact_value)**2))",
                "descriptive_log_log_slopes": slopes,
                "caution": "Ten seeds give a noisy RMS estimate; reuse across N correlates the points."}
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    dense_n = np.geomspace(1000, 1000000, 200)
    for axis, observable, variance, label in zip(
        axes, ("P", "T"), (variance_p, variance_t),
        (r"RMS error of $\overline{P}$", r"RMS error of $\overline{T}$ (steps)"), strict=True
    ):
        axis.loglog(SAMPLE_SIZES, [row[f"rms_{observable}"] for row in summary], "o-",
                    color="#176b8a", linewidth=2, markersize=6, label="Measured: 10 seeds")
        axis.loglog(dense_n, np.sqrt(variance / dense_n), "--", color="#bd5728", linewidth=1.8,
                    label=r"Theory: $\sigma/\sqrt{N}$")
        axis.set(xlabel="Number of walks N", ylabel=label)
        axis.grid(True, which="both", alpha=0.18)
        axis.legend(frameon=False, fontsize=9)
    fig.suptitle("Random-walk statistical accuracy on Shabyt", fontsize=15)
    fig.text(0.5, 0.025, f"CPU partition | array {args.array_id} | L=32, x0=8, K=64 | GCC 14.3.0 | 1 thread/run",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.055, 1, 0.94))
    for extension in ("png", "pdf"):
        fig.savefig(args.output_dir / f"sweep_rmse.{extension}", dpi=200)
    plt.close(fig)
    print(json.dumps({"validated_elements": len(rows), "summary": summary, "slopes": slopes}, indent=2))


if __name__ == "__main__":
    main()
