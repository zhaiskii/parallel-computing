#!/bin/bash
#SBATCH --job-name=rw-pilot
#SBATCH --partition=CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load GCC/14.3.0
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"
export OMP_DYNAMIC=FALSE
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_SCHEDULE=static
printf 'Cluster: Shabyt\nPartition: %s\nJob ID: %s\n' "$SLURM_JOB_PARTITION" "$SLURM_JOB_ID"
hostname
module list 2>&1
g++ --version
nproc
grep Cpus_allowed_list /proc/self/status
lscpu
env | sort | grep '^OMP_'
grep -n 'const int K = 64;' part_a.cpp
outdir="results/pilot-${SLURM_JOB_ID}"
mkdir -p "$outdir" bin
sha256sum part_a.cpp
set -x
g++ -O3 -march=native -std=c++17 -fopenmp part_a.cpp -o bin/part_a
set +x
printf 'job_id,node,phase,N,K,seed,seconds\n' > "$outdir/runs.csv"
node=$(hostname)
measure() {
    local phase=$1 count=$2
    echo "RUN phase=$phase L=128 x0=64 N=$count K=64 seed=12345"
    ./bin/part_a L=128 x0=64 N="$count" seed=12345 | tee "$outdir/$phase.txt"
    seconds=$(awk '/^Wall time \(s\):/ {print $4}' "$outdir/$phase.txt")
    awk -v t="$seconds" 'BEGIN {exit !(t > 0)}'
    printf '%s,%s,%s,%s,64,12345,%s\n' "$SLURM_JOB_ID" "$node" "$phase" "$count" "$seconds" >> "$outdir/runs.csv"
}
measure calibration-warmup 100000
measure calibration 100000
N=$(awk -v t="$seconds" 'BEGIN {n=int(100000*15/t/1000+0.5)*1000; if(n<1000)n=1000; if(n>100000000)n=100000000; printf "%.0f",n}')
for attempt in 1 2 3; do
    measure "attempt-${attempt}-warmup" "$N"
    best=1000000
    for rep in 1 2 3; do
        measure "attempt-${attempt}-rep-${rep}" "$N"
        best=$(awk -v a="$best" -v b="$seconds" 'BEGIN {print (a<b?a:b)}')
    done
    echo "PILOT_SUMMARY attempt=$attempt N=$N K=64 seed=12345 min_seconds=$best"
    if awk -v t="$best" 'BEGIN {exit !(t>=10 && t<=20)}'; then
        printf 'N=%s\nK=64\nSEED=12345\nPILOT_JOB_ID=%s\n' "$N" "$SLURM_JOB_ID" > "$outdir/selected.env"
        echo "SELECTED N=$N K=64 seed=12345 min_seconds=$best"
        exit 0
    fi
    N=$(awk -v n="$N" -v t="$best" 'BEGIN {n=int(n*15/t/1000+0.5)*1000; if(n<1000)n=1000; if(n>100000000)n=100000000; printf "%.0f",n}')
done
echo 'ERROR: No candidate reached the 10-20 second target.'
exit 1
