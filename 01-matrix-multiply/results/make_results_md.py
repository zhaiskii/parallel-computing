import math
import os
import re

RES = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(RES, "..")

PEAK_BASE = 2.9 * 4 * 2 * 2
PEAK_BOOST = 4.3 * 4 * 2 * 2


def read_tsv(name):
    path = os.path.join(RES, name)
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            rows.append([float(p) for p in line.strip().split("\t")])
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
                runs.append((meta, [float(p) for p in line.split("\t")]))
    return runs


def machine_facts():
    facts = {}
    with open(os.path.join(RES, "machine.txt")) as f:
        for line in f:
            for key in ("Model name", "CPU max MHz", "CPU min MHz", "L1d cache", "L2 cache", "L3 cache"):
                if line.startswith(key):
                    facts[key] = line.split(":", 1)[1].strip()
            if line.startswith("Mem:"):
                facts["RAM"] = line.split()[1] + " total"
            if line.startswith("g++"):
                facts["compiler"] = line.strip()
                break
        f.seek(0)
        for line in f:
            if line.startswith("PRETTY_NAME"):
                facts["os"] = line.split("=")[1].strip().strip('"')
            if re.match(r"^\d+\.\d+\.\d+-.*generic", line):
                facts["kernel"] = line.strip()
    return facts


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---:"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def scaling_exponent(rows, nmin):
    pts = [(math.log(r[0]), math.log(r[1])) for r in rows if r[0] >= nmin]
    if len(pts) < 3:
        return float("nan")
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    return sxy / sxx


def main():
    facts = machine_facts()
    lines = []
    a = lines.append

    a("# Assignment 1 — Benchmark Results")
    a("")
    a("Produced by `bash results/run_suite.sh` (single-threaded: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`).")
    a("Raw data: the `.tsv` files in `results/` (open directly in any spreadsheet).")
    a("Figures: `results/figs/*.pdf`, regenerated with `~/venv/bin/python3 plot_results.py`.")
    a("Threading evidence: `results/threading_evidence.txt` (99% CPU with limits vs 1382% without).")
    a("")
    a("BLAS actually used: Method 4 links `-lblas` -> system **OpenBLAS** (see `ldd ./compiled_code`,")
    a("`update-alternatives --display libblas.so.3-x86_64-linux-gnu`); Method 6 uses **scipy-openblas 0.3.30**")
    a("bundled inside the numpy wheel (`numpy.show_config()`), numpy 2.4.1.")
    a("")

    a("## Machine (Task 4)")
    a("")
    a(md_table(["item", "value"], [
        ["CPU", facts.get("Model name", "?")],
        ["cores / threads", "8 / 16"],
        ["base / max clock", "2.9 GHz / " + f"{float(facts.get('CPU max MHz', 0)):.1f}" + " MHz"],
        ["L1d (per core)", "32 KiB"],
        ["L2 (per core)", "512 KiB"],
        ["L3 (total, 2 CCX)", facts.get("L3 cache", "?")],
        ["RAM", facts.get("RAM", "?")],
        ["compiler", facts.get("compiler", "?")],
        ["OS", facts.get("os", "?") + ", kernel " + facts.get("kernel", "?")],
    ]))
    a("")

    a("## Theoretical peak (Task 5)")
    a("")
    a("`P = f x w x 2 x u` with f = 2.9 GHz (base) or 4.3 GHz (max boost), w = 4 FP64/AVX2 register,")
    a("2 = one FMA counts as 2 flops, u = 2 FMA units per Zen 2 core:")
    a("")
    a(md_table(["", "base clock", "max boost"], [["P_peak (GFLOPS)", f"{PEAK_BASE:.1f}", f"{PEAK_BOOST:.1f}"]]))
    a("")

    a("## Verification vs BLAS (Task 3)")
    a("")
    rows = read_tsv("verify_cpp.tsv")
    a("C++ methods at n = 1000:")
    a("")
    a(md_table(["method", "epsilon"], [[f"M{int(r[0])}", f"{r[1]:.2e}"] for r in rows]))
    a("")
    rows = read_tsv("verify_py.tsv")
    a("Python methods at n = 300:")
    a("")
    a(md_table(["method", "epsilon"], [[f"M{int(r[0])}", f"{r[1]:.2e}"] for r in rows]))
    a("")

    a("## Block size (Tasks 6-7)")
    a("")
    a("Prediction `n_b <= sqrt(S/24)` (three blocks of 24 n_b^2 bytes must fit):")
    a("")
    a(md_table(["cache", "size", "predicted n_b"], [
        ["L1d", "32 KiB", f"{math.sqrt(32*1024/24):.0f}"],
        ["L2", "512 KiB", f"{math.sqrt(512*1024/24):.0f}"],
        ["L3", "8 MiB", f"{math.sqrt(8*1024*1024/24):.0f}"],
    ]))
    a("")
    blocks = read_tsv("blocks_n2000.tsv")
    top5 = sorted(blocks, key=lambda r: r[1])[:5]
    a(f"Measured (Method 3, n = 2000, sweep 8..512): best 5 block sizes:")
    a("")
    a(md_table(["n_b", "time (s)", "GFLOPS"], [[int(r[0]), f"{r[1]:.3f}", f"{r[2]:.2f}"] for r in top5]))
    a("")
    plateau = [r for r in blocks if 112 <= r[0] <= 256]
    if plateau:
        best = top5[0]
        pmean = sum(r[1] for r in plateau) / len(plateau)
        a(f"Best: **n_b = {int(best[0])}** ({best[2]:.2f} GFLOPS). Mean time over the plateau n_b in [112, 256]")
        a(f"is {pmean:.3f} s (within {100*(pmean/best[1]-1):.0f}% of the best), so the optimum is a broad")
        a(f"plateau around n_b ~ 120-180, consistent with the L2 prediction (~148), not L1 (~37).")
    a("")

    nb_chosen = open(os.path.join(RES, "chosen_nb.txt")).read().strip() if os.path.exists(os.path.join(RES, "chosen_nb.txt")) else "?"
    a(f"Method 3 benchmarks below use **n_b = {nb_chosen}**.")
    a("")

    a("## Benchmarks (Tasks 8-10)")
    a("")
    data = {m: read_tsv(f"bench_m{m}.tsv") for m in (1, 2, 3, 4, 6)}
    ns = [r[0] for r in data[1]]
    combined = []
    for n in ns:
        row = [int(n)]
        for m in (1, 2, 3, 4, 6):
            match = [r for r in data[m] if r[0] == n]
            if match:
                row += [f"{match[0][1]:.3e}", f"{match[0][2]:.2f}"]
            else:
                row += ["-", "-"]
        combined.append(row)
    a("Time (s) and GFLOPS per multiplication, single-threaded:")
    a("")
    hdr = ["n"]
    for m in (1, 2, 3, 4, 6):
        hdr += [f"t M{m} (s)", f"GF M{m}"]
    a(md_table(hdr, combined))
    a("")
    d5 = read_tsv("bench_m5.tsv")
    a("Method 5 (Python loops, small range, Task 9):")
    a("")
    a(md_table(["n", "time (s)", "GFLOPS", "reps"], [[int(r[0]), f"{r[1]:.3e}", f"{r[2]:.4f}", int(r[3])] for r in d5]))
    a("")

    a("## Scaling (Task 11)")
    a("")
    a("Least-squares exponent a in t ~ n^a over the upper decade (n >= 1000 for methods 1-4, 6;")
    a("all points for method 5):")
    a("")
    sc = [["M1", f"{scaling_exponent(data[1], 1000):.2f}"]]
    for m in (2, 3, 4, 6):
        sc.append([f"M{m}", f"{scaling_exponent(data[m], 1000):.2f}"])
    sc.append(["M5", f"{scaling_exponent(d5, 100):.2f}"])
    a(md_table(["method", "exponent a"], sc))
    a("")

    a("## Fraction of peak (Task 12)")
    a("")
    a(f"At the largest measured size per method, versus P_peak (base {PEAK_BASE:.1f}, boost {PEAK_BOOST:.1f} GFLOPS):")
    a("")
    frac = []
    for m in (1, 2, 3, 4, 6):
        g = data[m][-1][2]
        frac.append([f"M{m}", int(data[m][-1][0]), f"{g:.2f}", f"{100*g/PEAK_BASE:.1f}%", f"{100*g/PEAK_BOOST:.1f}%"])
    g5 = d5[-1][2]
    frac.append(["M5", int(d5[-1][0]), f"{g5:.4f}", f"{100*g5/PEAK_BASE:.2f}%", f"{100*g5/PEAK_BOOST:.2f}%"])
    a(md_table(["method", "n", "GFLOPS", "% of base peak", "% of boost peak"], frac))
    a("")
    a("M4/M6 exceed the base-clock peak (>100%): under single-core load the CPU boosts well above")
    a("2.9 GHz (52-57 GFLOPS implies a sustained ~3.6-4.0 GHz), so the boost-clock peak is the")
    a("physically meaningful ceiling for them.")
    a("")

    a("## Compiler flags (Task 13)")
    a("")
    runs = read_singles("flags.tsv")
    bins = ["-O0", "-O2", "-O3", "-O3 -march=native"]
    order = [(b, m) for b in bins for m in (1, 2)]
    frows = []
    if len(runs) == len(order):
        vals = {}
        for (b, m), (meta, parts) in zip(order, runs):
            vals[(b, int(float(meta.get("method", m))))] = parts[3]
        for b in bins:
            frows.append([b, f"{vals[(b,1)]:.3f}", f"{vals[(b,2)]:.3f}"])
        m1_o0, m1_nat = vals[(bins[0], 1)], vals[(bins[-1], 1)]
        m2_o0, m2_o2 = vals[(bins[0], 2)], vals[(bins[1], 2)]
        a(md_table(["flags", "M1 GFLOPS (n=1000)", "M2 GFLOPS (n=1000)"], frows))
        a("")
        a(f"M1 gains only x{m1_nat/m1_o0:.2f} from -O0 to -O3 -march=native, while M2 gains x{m2_o2/m2_o0:.2f} already")
        a("from -O0 to -O2: M2's contiguous inner loop vectorizes; M1's strided B access cannot.")
    else:
        a(f"(flags.tsv has {len(runs)} of {len(order)} entries)")
    a("")

    a("## Cache-conflict sizes (Task 15, optional)")
    a("")
    runs = read_singles("task15.tsv")
    if runs:
        trows = [[int(parts[0]), f"{parts[2]:.2f}", f"{parts[3]:.2f}"] for _, parts in runs]
        a(md_table(["n", "time (s)", "GFLOPS"], trows))
        a("")
        td = {int(parts[0]): parts[2] for _, parts in runs}
        if 1024 in td and 1023 in td and 1025 in td:
            worst = max(td[1023], td[1025])
            a(f"n = 1024 is x{td[1024]/worst:.2f} slower than its neighbours (cache conflict misses: at n = 1024")
            a("the row stride is 8192 B = power of two, so B's columns map to the same cache sets).")
    a("")

    a("## Reproducibility (spot check)")
    a("")
    runs = read_singles("repro.tsv")
    if runs:
        per = {}
        for meta, parts in runs:
            per.setdefault(int(float(meta.get("method", 0))), []).append(parts[2])
        rrows = []
        for m, ts in per.items():
            rrows.append([f"M{m}", *[f"{t:.3f}" for t in ts], f"{100*(max(ts)-min(ts))/min(ts):.1f}%"])
        a(md_table(["method", "run 1 (s)", "run 2 (s)", "run 3 (s)", "spread"], rrows))
        a("")

    a("## Key observations")
    a("")
    g = {m: data[m][-1][2] for m in (1, 2, 3, 4, 6)}
    a(f"- At n = 3000: M1 {g[1]:.2f} -> M2 {g[2]:.2f} -> M3 {g[3]:.2f} -> M4 {g[4]:.1f} GFLOPS;")
    a(f"  M2 is x{g[2]/g[1]:.1f} over M1, M3 adds x{g[3]/g[2]:.1f}, OpenBLAS is x{g[4]/g[3]:.1f} over M3.")
    a(f"- M6 (NumPy, {g[6]:.1f} GFLOPS) tracks M4 ({g[4]:.1f}): both are OpenBLAS underneath.")
    g1_300 = [r[2] for r in data[1] if r[0] == 300]
    if g1_300 and d5:
        g5_300 = [r[2] for r in d5 if r[0] == 300]
        if g5_300:
            a(f"- At n = 300 the same algorithm is {g1_300[0]/g5_300[0]:.0f}x faster in C++ (M1) than in Python (M5)")
            a(f"  ({g1_300[0]:.2f} vs {g5_300[0]:.4f} GFLOPS): the interpreter overhead dominates M5.")
    a("")

    out = os.path.join(RES, "RESULTS.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
