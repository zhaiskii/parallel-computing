#!/bin/bash
#SBATCH --job-name=rw-sweep
#SBATCH --partition=CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=500M
#SBATCH --time=00:03:00
#SBATCH --array=0-39%4
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load GCC/14.3.0

Ns=(1000 10000 100000 1000000)
seeds=(12345 23456 34567 45678 56789 67890 78901 89012 90123 101234)
i=$SLURM_ARRAY_TASK_ID
[[ "$i" -ge 0 && "$i" -lt 40 && "$SLURM_CPUS_PER_TASK" -eq 1 ]]
N=${Ns[$((i / 10))]}
seed=${seeds[$((i % 10))]}

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"
export OMP_DYNAMIC=FALSE
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_SCHEDULE=static

node=$(hostname)
printf 'Cluster: Shabyt\nPartition: %s\nNode: %s\nArray: %s\nElement: %s\nJob: %s\n' \
    "$SLURM_JOB_PARTITION" "$node" "$SLURM_ARRAY_JOB_ID" "$i" "$SLURM_JOB_ID"
module list 2>&1
nproc
grep Cpus_allowed_list /proc/self/status
env | sort | grep '^OMP_'
sha256sum sweep_source.cpp bin/sweep_part_b
outdir="results/sweep-${SLURM_ARRAY_JOB_ID}"
mkdir -p "$outdir"
./bin/sweep_part_b L=32 x0=8 N="$N" seed="$seed" | tee "$outdir/element-${i}.txt"

awk -v array="$SLURM_ARRAY_JOB_ID" -v task="$i" -v job="$SLURM_JOB_ID" \
    -v node="$node" -v n="$N" -v seed="$seed" '
    /^Actual OpenMP threads:/ {threads=$NF}
    /^Right-boundary hit count/ {h=$NF; have_h=1}
    /^Total step count/ {steps=$NF; have_steps=1}
    /^Wall time \(s\):/ {seconds=$NF}
    END {
        if (threads != 1 || !have_h || !have_steps || seconds <= 0) exit 1
        printf "RESULT cluster=Shabyt partition=CPU node=%s array_job_id=%s task_id=%s job_id=%s L=32 x0=8 K=64 N=%d seed=%d threads=%d H=%s tot_T=%s P_hat=%.17g T_hat=%.17g seconds=%.17g\n", node,array,task,job,n,seed,threads,h,steps,h/n,steps/n,seconds
    }' "$outdir/element-${i}.txt"

