#!/bin/bash
#SBATCH --job-name=a4-twonode
#SBATCH --partition=ZEN4
#SBATCH --qos=stud-zen4
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# PHYS 421 Assignment 4, questions 5 and 9 on Irgetas (two nodes):
#   1. ping-pong with both ranks on one node, then with one rank per node (Q5)
#   2. for N = 1024 and 4096 with the SAME step counts as scaling_one_node.sh:
#      (a) P = 128 on two nodes, (b) P = 64 as 32 ranks per node, 3 repetitions each (Q9)
# Run this job on its own: no other jobs of yours at the same time.
# Usage:  mkdir -p logs && sbatch --export=ALL,STEPS_1024=<n>,STEPS_4096=<n> two_nodes.sh
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
STEPS_1024="${STEPS_1024:-25000}"  # placeholders: use the values of the one-node job
STEPS_4096="${STEPS_4096:-2000}"
REPS=3
module purge
module use /shared/opt/easybuild/modules/all   # the EasyBuild tree is not on the login node's MODULEPATH
module load foss/2025b                         # GCC 14.3.0, Open MPI 5.0.8, UCX 1.19
export OMPI_MCA_pml=ucx
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd+)
outdir="results/twonode-${SLURM_JOB_ID}"
mkdir -p "$outdir/bin"
{
    printf 'Cluster: Irgetas\nPartition: %s\nJob ID: %s\nNodes: %s\nDate: %s\nSTEPS_1024=%s STEPS_4096=%s\n' \
        "$SLURM_JOB_PARTITION" "$SLURM_JOB_ID" "$nodes" "$(date -Is)" "$STEPS_1024" "$STEPS_4096"
    module list 2>&1
    mpicxx --version | head -1
    mpirun --version | head -1
} | tee "$outdir/environment.txt"
squeue -w "$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd,)" -o "%i %u %a %C %t %M" 2>&1 | tee "$outdir/cotenants_at_start.txt" || true
# Plain (non-MPI) srun works on Irgetas; record both nodes' CPUs and allowed cores.
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 bash -c \
    'echo "== $(hostname) =="; grep Cpus_allowed_list /proc/self/status; lscpu; lscpu -e=CPU,CORE,SOCKET,NODE' \
    > "$outdir/nodes_lscpu.txt" 2>&1
cp diffusion.cpp pingpong.cpp two_nodes.sh "$outdir/"
sha256sum "$outdir/diffusion.cpp" "$outdir/pingpong.cpp" | tee -a "$outdir/environment.txt"
set -x
mpicxx -O3 -march=native -std=c++17 -Wall -Wextra "$outdir/diffusion.cpp" -o "$outdir/bin/diffusion"
mpicxx -O3 -march=native -std=c++17 -Wall -Wextra "$outdir/pingpong.cpp" -o "$outdir/bin/pingpong"
set +x

echo "== Q5(a): ping-pong, both ranks on the same node =="
mpirun -np 2 --map-by ppr:2:node --bind-to core --report-bindings "$outdir/bin/pingpong" \
    > "$outdir/pingpong_same_node.csv" 2> "$outdir/pingpong_same_node.bindings.txt"
cat "$outdir/pingpong_same_node.csv"
echo "== Q5(b): ping-pong, one rank per node =="
mpirun -np 2 --map-by ppr:1:node --bind-to core --report-bindings "$outdir/bin/pingpong" \
    > "$outdir/pingpong_two_nodes.csv" 2> "$outdir/pingpong_two_nodes.bindings.txt"
cat "$outdir/pingpong_two_nodes.csv"

field() { awk -v k="$1" '/^RESULT/ {for (i = 1; i <= NF; i++) {split($i, a, "="); if (a[1] == k) print a[2]}}' "$2"; }
csv="$outdir/runs.csv"
printf 'cluster,partition,node,job_id,N,steps,P,nodes,ranks_per_node,config,rep,time_s,tcomm_max_s,tcomm_avg_s,M_final\n' > "$csv"

run_case() {  # N steps config rep
    local N=$1 steps=$2 config=$3 rep=$4 P ppn
    local out="$outdir/N$N-$config-rep$rep.txt"
    case $config in
        P128) P=128; ppn=64; set -- -np 128 --bind-to core ;;
        P64x2) P=64; ppn=32; set -- -np 64 --map-by ppr:32:node --bind-to core ;;
        *) echo "unknown config $config"; exit 1 ;;
    esac
    echo "RUN N=$N config=$config rep=$rep steps=$steps  $(date +%T)"
    mpirun "$@" --report-bindings "$outdir/bin/diffusion" N="$N" steps="$steps" D=0.1 init=squares warmup=10 > "$out" 2>&1
    grep -q '^RESULT' "$out" || { echo "ERROR: no RESULT line in $out"; tail -20 "$out"; exit 1; }
    local seen
    seen=$(field P "$out")
    [[ "$seen" == "$P" ]] || { echo "ERROR: requested P=$P but the program saw P=$seen"; exit 1; }
    printf 'Irgetas,%s,%s,%s,%s,%s,%s,2,%s,%s,%s,%s,%s,%s,%s\n' "$SLURM_JOB_PARTITION" "$nodes" "$SLURM_JOB_ID" \
        "$N" "$steps" "$P" "$ppn" "$config" "$rep" "$(field time "$out")" "$(field tcomm_max "$out")" \
        "$(field tcomm_avg "$out")" "$(field M "$out")" >> "$csv"
    grep '^RESULT' "$out"
}

for N in 1024 4096; do
    if [[ $N -eq 1024 ]]; then steps=$STEPS_1024; else steps=$STEPS_4096; fi
    for config in P128 P64x2; do
        for rep in $(seq 1 "$REPS"); do run_case "$N" "$steps" "$config" "$rep"; done
    done
done

awk -F, 'NR > 1 {k = $5 SUBSEP $10; if (!(k in best) || $12 < best[k]) {best[k] = $12; tc[k] = $13; tca[k] = $14}; st[k] = $6; P[k] = $7}
     END {print "N,config,P,steps,min_time_s,tcomm_max_s,tcomm_avg_s,tcomm_fraction";
          split("1024 4096", Ns, " "); split("P128 P64x2", Cs, " ");
          for (a = 1; a <= 2; a++) for (b = 1; b <= 2; b++) {k = Ns[a] SUBSEP Cs[b]; if (k in best)
              printf "%d,%s,%d,%d,%.6f,%.6f,%.6f,%.4f\n", Ns[a], Cs[b], P[k], st[k], best[k], tc[k], tca[k], tc[k] / best[k]}}' \
    "$csv" > "$outdir/summary.csv"
cat "$outdir/summary.csv"
echo "TWONODE_COMPLETE"
