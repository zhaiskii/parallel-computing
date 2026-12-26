#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
PY="$HOME/venv/bin/python3"
mkdir -p results

echo "=== Task 3: verification ==="
./compiled_code verify 1000 | tee results/verify_cpp.tsv
$PY interpreted_code.py verify 300 | tee results/verify_py.tsv

echo "=== Task 7: block-size sweep (n=2000) ==="
./compiled_code blocks 2000 8 512 8 | tee results/blocks_n2000.tsv

NB=$(grep -v '^#' results/blocks_n2000.tsv | sort -t$'\t' -k2 -g | head -1 | cut -f1)
echo "chosen block size nb=$NB"
echo "$NB" > results/chosen_nb.txt

echo "=== Task 8: benchmarks n=100..3000 step 100 ==="
for m in 1 2 3 4; do
    ./compiled_code bench $m 100 3000 100 "$NB" | tee results/bench_m$m.tsv
done
$PY interpreted_code.py bench 6 100 3000 100 | tee results/bench_m6.tsv

echo "=== Task 9: Python loops n=20..300 step 20 ==="
$PY interpreted_code.py bench 5 20 300 20 | tee results/bench_m5.tsv

echo "=== Task 13: compiler flags at n=1000 ==="
for b in compiled_code_O0 compiled_code_O2 compiled_code_O3 compiled_code_native; do
    for m in 1 2; do
        ./$b single $m 1000 | tee -a results/flags.tsv
    done
done

echo "=== Task 15: cache-conflict sizes (Method 1) ==="
for n in 1023 1024 1025; do
    ./compiled_code single 1 $n | tee -a results/task15.tsv
done

echo "=== Reproducibility spot check ==="
for i in 1 2 3; do
    ./compiled_code single 2 1000 | tee -a results/repro.tsv
    ./compiled_code single 4 1000 | tee -a results/repro.tsv
done

echo "ALL DONE"
