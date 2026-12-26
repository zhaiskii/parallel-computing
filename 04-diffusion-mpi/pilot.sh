#!/bin/bash
#SBATCH --job-name=a4-pilot
#SBATCH --partition=ZEN4
#SBATCH --qos=stud-zen4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
# PHYS 421 Assignment 4, question 7 pilot on Irgetas: time the P=1 run per step
# for N=1024 and N=4096 and suggest step counts that make the single-process
# run take 20-40 s. Usage:  mkdir -p logs && sbatch pilot.sh
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module use /shared/opt/easybuild/modules/all   # the EasyBuild tree is not on the login node's MODULEPATH
module load foss/2025b                         # GCC 14.3.0, Open MPI 5.0.8, UCX 1.19
export OMPI_MCA_pml=ucx
outdir="results/pilot-${SLURM_JOB_ID}"
mkdir -p "$outdir/bin"
{
    printf 'Cluster: Irgetas\nPartition: %s\nJob ID: %s\nNode: %s\nDate: %s\n' \
        "$SLURM_JOB_PARTITION" "$SLURM_JOB_ID" "$(hostname)" "$(date -Is)"
    module list 2>&1
    mpicxx --version | head -1
    mpirun --version | head -1
    grep Cpus_allowed_list /proc/self/status
    lscpu
} | tee "$outdir/environment.txt"
cp diffusion.cpp pilot.sh "$outdir/"
sha256sum "$outdir/diffusion.cpp" | tee -a "$outdir/environment.txt"
set -x
mpicxx -O3 -march=native -std=c++17 -Wall -Wextra "$outdir/diffusion.cpp" -o "$outdir/bin/diffusion"
set +x
: > "$outdir/suggestion.txt"
for spec in "1024 2000" "4096 150"; do
    set -- $spec
    N=$1
    steps=$2
    mpirun -np 1 --bind-to core --report-bindings "$outdir/bin/diffusion" \
        N="$N" steps="$steps" D=0.1 init=squares warmup=10 2>&1 | tee "$outdir/pilot-N$N.txt"
    awk -v N="$N" -v s="$steps" \
        '/^RESULT/ {for (i = 1; i <= NF; i++) if ($i ~ /^time=/) {split($i, a, "="); t = a[2]}}
         END {per = t / s; printf "N=%d: %.6e s per step -> steps for 20 s: %d, 30 s: %d, 40 s: %d\n", \
                                  N, per, 20 / per, 30 / per, 40 / per}' "$outdir/pilot-N$N.txt" \
        | tee -a "$outdir/suggestion.txt"
done
echo "PILOT_COMPLETE. Next: sbatch --export=ALL,STEPS_1024=<n>,STEPS_4096=<n> scaling_one_node.sh"
