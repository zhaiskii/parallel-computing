#!/bin/bash
#SBATCH --job-name=a4-scaling
#SBATCH --partition=ZEN4
#SBATCH --qos=stud-zen4
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# PHYS 421 Assignment 4, question 7 on Irgetas: strong scaling on ONE node with
# P = 1, 2, 4, 8, 16, 32, 64 for N = 1024 and N = 4096 (squares, D = 0.1, 10 untimed
# warm-up steps, no checks, no output). Every configuration is measured three
# times; the analysis uses the shortest time.
# Usage:  mkdir -p logs && sbatch --export=ALL,STEPS_1024=<n>,STEPS_4096=<n> scaling_one_node.sh
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
STEPS_1024="${STEPS_1024:-25000}"  # placeholders: take both values from the pilot job
STEPS_4096="${STEPS_4096:-2000}"
PROCS="1 2 4 8 16 32 64"
REPS=3
module purge
module use /shared/opt/easybuild/modules/all   # the EasyBuild tree is not on the login node's MODULEPATH
module load foss/2025b                         # GCC 14.3.0, Open MPI 5.0.8, UCX 1.19
export OMPI_MCA_pml=ucx
node=$(hostname)
outdir="results/scaling1-${SLURM_JOB_ID}"
mkdir -p "$outdir/bin"
{
    printf 'Cluster: Irgetas\nPartition: %s\nJob ID: %s\nNode: %s\nDate: %s\nSTEPS_1024=%s STEPS_4096=%s\n' \
        "$SLURM_JOB_PARTITION" "$SLURM_JOB_ID" "$node" "$(date -Is)" "$STEPS_1024" "$STEPS_4096"
    module list 2>&1
    mpicxx --version | head -1
    mpirun --version | head -1
    grep Cpus_allowed_list /proc/self/status
    lscpu
    lscpu -e=CPU,CORE,SOCKET,NODE
} | tee "$outdir/environment.txt"
squeue -w "$SLURMD_NODENAME" -o "%i %u %a %C %t %M" 2>&1 | tee "$outdir/cotenants_at_start.txt" || true
cp diffusion.cpp scaling_one_node.sh "$outdir/"
sha256sum "$outdir/diffusion.cpp" | tee -a "$outdir/environment.txt"
set -x
mpicxx -O3 -march=native -std=c++17 -Wall -Wextra "$outdir/diffusion.cpp" -o "$outdir/bin/diffusion"
set +x

field() { awk -v k="$1" '/^RESULT/ {for (i = 1; i <= NF; i++) {split($i, a, "="); if (a[1] == k) print a[2]}}' "$2"; }
csv="$outdir/runs.csv"
printf 'cluster,partition,node,job_id,N,steps,P,nodes,ranks_per_node,rep,time_s,tcomm_max_s,tcomm_avg_s,M_final\n' > "$csv"

run_case() {  # N steps P rep
    local N=$1 steps=$2 P=$3 rep=$4
    local out="$outdir/N$N-P$P-rep$rep.txt"
    echo "RUN N=$N P=$P rep=$rep steps=$steps  $(date +%T)"
    mpirun -np "$P" --bind-to core --report-bindings "$outdir/bin/diffusion" \
        N="$N" steps="$steps" D=0.1 init=squares warmup=10 > "$out" 2>&1
    grep -q '^RESULT' "$out" || { echo "ERROR: no RESULT line in $out"; tail -20 "$out"; exit 1; }
    local seen
    seen=$(field P "$out")
    [[ "$seen" == "$P" ]] || { echo "ERROR: requested P=$P but the program saw P=$seen"; exit 1; }
    printf 'Irgetas,%s,%s,%s,%s,%s,%s,1,%s,%s,%s,%s,%s,%s\n' "$SLURM_JOB_PARTITION" "$node" "$SLURM_JOB_ID" \
        "$N" "$steps" "$P" "$P" "$rep" "$(field time "$out")" "$(field tcomm_max "$out")" \
        "$(field tcomm_avg "$out")" "$(field M "$out")" >> "$csv"
    grep '^RESULT' "$out"
}

for N in 1024 4096; do
    if [[ $N -eq 1024 ]]; then steps=$STEPS_1024; else steps=$STEPS_4096; fi
    for P in $PROCS; do
        for rep in $(seq 1 "$REPS"); do run_case "$N" "$steps" "$P" "$rep"; done
    done
done

awk -F, 'NR > 1 {k = $5 SUBSEP $7; if (!(k in best) || $11 < best[k]) {best[k] = $11; tc[k] = $12; tca[k] = $13}; st[k] = $6}
     END {print "N,P,steps,min_time_s,speedup,efficiency,tcomm_max_s,tcomm_avg_s,tcomm_fraction";
          split("1024 4096", Ns, " "); split("1 2 4 8 16 32 64", Ps, " ");
          for (a = 1; a <= 2; a++) {N = Ns[a]; t1 = best[N SUBSEP 1];
              for (b = 1; b <= 7; b++) {P = Ps[b]; k = N SUBSEP P; if (k in best)
                  printf "%d,%d,%d,%.6f,%.4f,%.4f,%.6f,%.6f,%.4f\n", N, P, st[k], best[k], t1 / best[k], t1 / best[k] / P, tc[k], tca[k], tc[k] / best[k]}}}' \
    "$csv" > "$outdir/summary.csv"
cat "$outdir/summary.csv"
echo "SCALING_COMPLETE"
