#!/bin/bash
# PHYS 421 Assignment 4, Part A: implementation checks on the local machine
# (questions 1-4). These are correctness runs, not benchmarks.
# Output: results/part_a/*.csv, *.txt and results/part_a/equilibration/eps_N*.csv.
# The binary field files go to fields/ and are NOT committed.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
NP_FLAGS="${NP_FLAGS:---oversubscribe}"  # lets P=7 run on machines with fewer cores
out=results/part_a
mkdir -p bin fields "$out/equilibration"

make -s all  # bin/diffusion (-O3 -march=native) and bin/diffusion_O0

{
    echo "Date: $(date -Is)"
    echo "Host: $(hostname)"
    uname -srm
    lscpu | grep -E 'Model name|^CPU\(s\)|Thread\(s\) per core|L2 cache|L3 cache'
    echo "Compiler: $(mpicxx --version | head -1)"
    echo "MPI: $(mpirun --version | head -1)"
    echo "Build (optimized):   mpicxx -O3 -march=native -std=c++17 -Wall -Wextra diffusion.cpp -o bin/diffusion"
    echo "Build (unoptimized): mpicxx -O0 -std=c++17 -Wall -Wextra diffusion.cpp -o bin/diffusion_O0"
    echo "Instruction sets enabled by -march=native on this machine:"
    gcc -march=native -Q --help=target 2>/dev/null | grep -E '^\s+-m(arch|fma|avx2|avx512f)[= ]' || true
    sha256sum diffusion.cpp
} > "$out/environment.txt"
cat "$out/environment.txt"

# Extract key=value from the RESULT line of a run.
field() { awk -v k="$1" '/^RESULT/ {for (i = 1; i <= NF; i++) {split($i, a, "="); if (a[1] == k) print a[2]}}' "$2"; }

echo "== Q1: command-line validation (every case must be rejected with MPI_Abort) =="
: > "$out/validation_errors.txt"
check_reject() {
    local desc=$1
    shift
    local rc=0
    set +e
    "$@" > "$out/.tmp_err.txt" 2>&1
    rc=$?
    set -e
    {
        echo "## $desc"
        echo "\$ $*"
        echo "exit code: $rc"
        grep -E '^Error:' "$out/.tmp_err.txt" || echo "(no Error line printed)"
        echo
    } >> "$out/validation_errors.txt"
    if [[ $rc -eq 0 ]]; then
        echo "ERROR: command was accepted but should have been rejected: $*"
        exit 1
    fi
}
check_reject "N below 8"          mpirun $NP_FLAGS -np 2 bin/diffusion N=7 steps=10 D=0.1 init=mode
check_reject "P greater than N"   mpirun $NP_FLAGS -np 9 bin/diffusion N=8 steps=10 D=0.1 init=mode
check_reject "D above 1/4"        mpirun $NP_FLAGS -np 2 bin/diffusion N=16 steps=10 D=0.3 init=mode
check_reject "D equal to zero"    mpirun $NP_FLAGS -np 2 bin/diffusion N=16 steps=10 D=0 init=mode
check_reject "negative steps"     mpirun $NP_FLAGS -np 2 bin/diffusion N=16 steps=-5 D=0.1 init=mode
check_reject "unknown init"       mpirun $NP_FLAGS -np 2 bin/diffusion N=16 steps=10 D=0.1 init=blob
check_reject "non-integer N"      mpirun $NP_FLAGS -np 2 bin/diffusion N=1e2 steps=10 D=0.1 init=mode
check_reject "malformed argument" mpirun $NP_FLAGS -np 2 bin/diffusion N100 steps=10 D=0.1 init=mode
check_reject "missing D"          mpirun $NP_FLAGS -np 1 bin/diffusion N=100 steps=10 init=mode
rm -f "$out/.tmp_err.txt"
cat "$out/validation_errors.txt"

echo "== Q2: exact test (mode, N=100, D=0.1, 5000 steps, P=1..4) =="
echo "P,lines_per_rank,max_abs_error,M0,M_final" > "$out/exact_test.csv"
for P in 1 2 3 4; do
    f="$out/exact_N100_P$P.txt"
    mpirun $NP_FLAGS -np "$P" bin/diffusion N=100 steps=5000 D=0.1 init=mode | tee "$f"
    lines=$(awk '/^Lines per rank:/ {sub(/^Lines per rank: */, ""); gsub(/ /, "+"); print}' "$f")
    printf '%s,%s,%s,%s,%s\n' "$P" "$lines" "$(field maxerr "$f")" "$(field M0 "$f")" "$(field M "$f")" >> "$out/exact_test.csv"
done

echo "== Q3: bitwise reproducibility (squares, N=250, D=0.1, 10000 steps, P=1,2,3,4,7) =="
echo "P,lines_per_rank,M_final_17_digits,cmp_with_P1,sha256_prefix" > "$out/reproducibility.csv"
for P in 1 2 3 4 7; do
    f="$out/repro_N250_P$P.txt"
    bin_file="fields/squares_N250_P$P.bin"
    mpirun $NP_FLAGS -np "$P" bin/diffusion N=250 steps=10000 D=0.1 init=squares output="$bin_file" | tee "$f"
    if cmp -s fields/squares_N250_P1.bin "$bin_file"; then res=identical; else res=DIFFERENT; fi
    lines=$(awk '/^Lines per rank:/ {sub(/^Lines per rank: */, ""); gsub(/ /, "+"); print}' "$f")
    printf '%s,%s,%s,%s,%s\n' "$P" "$lines" "$(field M "$f")" "$res" "$(sha256sum "$bin_file" | cut -c1-16)" >> "$out/reproducibility.csv"
done
{
    echo "Pairwise comparison of the gathered final fields (N^2 = 62500 doubles each) with cmp:"
    for P in 2 3 4 7; do
        echo "\$ cmp fields/squares_N250_P1.bin fields/squares_N250_P$P.bin"
        if cmp fields/squares_N250_P1.bin "fields/squares_N250_P$P.bin"; then
            echo "  -> no output, exit code 0: identical"
        else
            echo "  -> exit code $?: DIFFERENT"
        fi
    done
    echo
    sha256sum fields/squares_N250_P[0-9].bin
    ls -l fields/squares_N250_P[0-9].bin
} > "$out/cmp_output.txt" 2>&1
cat "$out/cmp_output.txt"

echo "== Q3 (continued): -O0 build versus -O3 -march=native build, P=1 =="
mpirun $NP_FLAGS -np 1 bin/diffusion_O0 N=250 steps=10000 D=0.1 init=squares output=fields/squares_N250_P1_O0.bin | tee "$out/repro_N250_P1_O0.txt"
{
    echo "Build A: -O3 -march=native; build B: -O0. Same source, P=1, squares, N=250, D=0.1, 10000 steps."
    python3 field_diff.py fields/squares_N250_P1.bin fields/squares_N250_P1_O0.bin
    echo
    echo "M (-O3 -march=native) = $(field M "$out/repro_N250_P1.txt")"
    echo "M (-O0)               = $(field M "$out/repro_N250_P1_O0.txt")"
} > "$out/opt_flags_diff.txt"
cat "$out/opt_flags_diff.txt"

echo "== Q3 (continued): which optimization flag causes the difference? =="
# Same source: -O3 -march=native without FMA contraction, and plain -O3 without -march=native.
mpirun $NP_FLAGS -np 1 bin/diffusion_nofma N=250 steps=10000 D=0.1 init=squares \
    output=fields/squares_N250_P1_nofma.bin > "$out/repro_N250_P1_nofma.txt"
mpirun $NP_FLAGS -np 1 bin/diffusion_generic N=250 steps=10000 D=0.1 init=squares \
    output=fields/squares_N250_P1_generic.bin > "$out/repro_N250_P1_generic.txt"
{
    echo "build,flags,cmp_with_O3_native,cmp_with_O0,max_abs_diff_vs_O0,M_final"
    for v in "O3_native:-O3 -march=native:P1" "O0:-O0:P1_O0" \
             "O3_native_nofma:-O3 -march=native -ffp-contract=off:P1_nofma" "O3_generic:-O3 without -march=native:P1_generic"; do
        IFS=: read -r name flags suffix <<< "$v"
        file="fields/squares_N250_$suffix.bin"
        if cmp -s fields/squares_N250_P1.bin "$file"; then a=identical; else a=different; fi
        if cmp -s fields/squares_N250_P1_O0.bin "$file"; then b=identical; else b=different; fi
        d=$(python3 field_diff.py fields/squares_N250_P1_O0.bin "$file" | awk '/^max \|a - b\|/ {print $5}')
        echo "$name,$flags,$a,$b,$d,$(field M "$out/repro_N250_$suffix.txt")"
    done
} > "$out/opt_flags_matrix.csv"
column -s, -t < "$out/opt_flags_matrix.csv"

echo "== Q4: conservation and equilibration (squares, D=0.1, check every 20 steps, tol 1e-4) =="
P_EQ=4
echo "N,P,t_eq,t_eq_over_N2,max_rel_drift,eps_final,converged,safety_limit" > "$out/equilibration.csv"
for N in 32 64 128 256; do
    f="$out/equil_N$N.txt"
    limit=$((10 * N * N))
    mpirun $NP_FLAGS -np "$P_EQ" bin/diffusion N="$N" steps="$limit" D=0.1 init=squares check=20 tol=1e-4 \
        log="$out/equilibration/eps_N$N.csv" | tee "$f"
    teq=$(field teq "$f")
    ratio=$(awk -v t="$teq" -v n="$N" 'BEGIN {printf "%.6f", t / (n * n)}')
    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "$N" "$P_EQ" "$teq" "$ratio" "$(field drift "$f")" "$(field eps "$f")" \
        "$(field converged "$f")" "$limit" >> "$out/equilibration.csv"
done
# Cross-check: P=1 must give the same t_eq and the same eps(t) (bitwise reproducibility).
mpirun $NP_FLAGS -np 1 bin/diffusion N=128 steps=$((10 * 128 * 128)) D=0.1 init=squares check=20 tol=1e-4 \
    log="$out/equilibration/eps_N128_P1.csv" | tee "$out/equil_N128_P1.txt"
{
    echo "t_eq with P=4: $(field teq "$out/equil_N128.txt"); t_eq with P=1: $(field teq "$out/equil_N128_P1.txt")"
    if cmp -s <(cut -d, -f1,2 "$out/equilibration/eps_N128.csv") <(cut -d, -f1,2 "$out/equilibration/eps_N128_P1.csv"); then
        echo "eps(t) columns for N=128 are identical for P=1 and P=4"
    else
        echo "eps(t) columns for N=128 DIFFER between P=1 and P=4"
    fi
    echo "(the M column may differ in the last digits: MPI_Allreduce sums in a different order)"
} > "$out/equilibration/p1_vs_p4_check.txt"
cat "$out/equilibration/p1_vs_p4_check.txt"

echo
echo "== Summary tables =="
for t in exact_test reproducibility equilibration; do echo "--- $out/$t.csv"; column -s, -t < "$out/$t.csv"; done
echo "PART_A_COMPLETE"
