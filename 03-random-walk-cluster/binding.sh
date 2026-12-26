#!/bin/bash
#SBATCH --job-name=rw-binding
#SBATCH --partition=CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load GCC/14.3.0
printf 'Cluster: Shabyt\nPartition: %s\nJob ID: %s\nAllocated CPUs: %s\n' "$SLURM_JOB_PARTITION" "$SLURM_JOB_ID" "$SLURM_CPUS_PER_TASK"
node=$(hostname)
hostname
module list 2>&1
g++ --version
available_cpus=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
echo "nproc: $available_cpus"
grep Cpus_allowed_list /proc/self/status
[[ "$SLURM_CPUS_PER_TASK" -eq 64 && "$available_cpus" -eq 64 ]] || { echo 'ERROR: Expected 64 CPUs'; exit 1; }
outdir="results/binding-${SLURM_JOB_ID}"
mkdir -p "$outdir"
lscpu | tee "$outdir/lscpu.txt"
lscpu -e=CPU,CORE,SOCKET,NODE | tee "$outdir/cpu-map.txt"
cp part_b.cpp affinity.cpp binding.sh "$outdir/"
sha256sum "$outdir/part_b.cpp" "$outdir/affinity.cpp"
grep -n 'const int K = 64;' "$outdir/part_b.cpp"
set -x
g++ -O3 -march=native -std=c++17 -fopenmp "$outdir/part_b.cpp" -o "$outdir/part_b"
g++ -O3 -march=native -std=c++17 -fopenmp "$outdir/affinity.cpp" -o "$outdir/affinity"
set +x
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"
export OMP_DYNAMIC=FALSE
export OMP_PLACES=cores
export OMP_SCHEDULE=static
N=1336000
SEED=12345
printf 'cluster,partition,node,job_id,compiler,threads,binding,phase,rep,L,x0,N,K,seed,H,tot_T,seconds\n' > "$outdir/runs.csv"
for threads in 16 32; do
    export OMP_NUM_THREADS="$threads"
    for policy in close spread unset; do
        if [[ "$policy" == unset ]]; then unset OMP_PROC_BIND; else export OMP_PROC_BIND="$policy"; fi
        echo "CONFIGURATION threads=$threads binding=$policy"
        env | sort | grep -E '^(OMP_|GOMP_)'
        if [[ "$policy" == unset ]]; then echo 'OMP_PROC_BIND is unset'; fi
        echo 'Shell allocation boundary:'
        grep Cpus_allowed_list /proc/self/status
        OMP_DISPLAY_ENV=VERBOSE "$outdir/affinity" 2>&1 | tee "$outdir/affinity-${threads}-${policy}.txt"
        for rep in 0 1 2 3; do
            phase=timed
            [[ "$rep" -ne 0 ]] || phase=warmup
            output="$outdir/run-${threads}-${policy}-${phase}-${rep}.txt"
            echo "RUN threads=$threads binding=$policy phase=$phase rep=$rep L=128 x0=64 N=$N K=64 seed=$SEED"
            "$outdir/part_b" L=128 x0=64 N="$N" seed="$SEED" | tee "$output"
            seconds=$(awk '/^Wall time \(s\):/ {print $4}' "$output")
            hits=$(awk '/^Right-boundary hit count/ {print $NF}' "$output")
            steps=$(awk '/^Total step count/ {print $NF}' "$output")
            actual=$(awk '/^Actual OpenMP threads:/ {print $NF}' "$output")
            awk -v t="$seconds" 'BEGIN {exit !(t>0)}'
            [[ "$hits" == 668146 && "$steps" == 5477008818 && "$actual" == "$threads" ]] || { echo 'ERROR: Counts or team size differ'; exit 1; }
            printf 'Shabyt,%s,%s,%s,GCC-14.3.0,%s,%s,%s,%s,128,64,%s,64,%s,%s,%s,%s\n' "$SLURM_JOB_PARTITION" "$node" "$SLURM_JOB_ID" "$threads" "$policy" "$phase" "$rep" "$N" "$SEED" "$hits" "$steps" "$seconds" >> "$outdir/runs.csv"
        done
    done
done
awk -F, 'NR>1 && $8=="timed" {k=$6 SUBSEP $7;if(!(k in best)||$17<best[k])best[k]=$17;if($17>maximum[k])maximum[k]=$17} END {print "threads,binding,min_seconds,max_seconds,relative_to_close";split("close spread unset",p," ");for(m=16;m<=32;m*=2)for(i=1;i<=3;i++){k=m SUBSEP p[i];printf "%d,%s,%.9g,%.9g,%.9g\n",m,p[i],best[k],maximum[k],best[k]/best[m SUBSEP "close"]}}' "$outdir/runs.csv" > "$outdir/summary.csv"
cat "$outdir/summary.csv"
echo 'BINDING_COMPLETE: integer counts and team sizes verified for every run.'
