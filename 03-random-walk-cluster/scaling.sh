#!/bin/bash
#SBATCH --job-name=rw-scaling
#SBATCH --partition=CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=2G
#SBATCH --time=00:20:00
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
lscpu
lscpu -e=CPU,CORE,SOCKET,NODE
[[ "$SLURM_CPUS_PER_TASK" -eq 64 && "$available_cpus" -eq 64 ]] || { echo 'ERROR: Expected 64 CPUs'; exit 1; }
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_THREAD_LIMIT="$SLURM_CPUS_PER_TASK"
export OMP_DYNAMIC=FALSE
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_SCHEDULE=static
env | sort | grep '^OMP_'
N=1336000
K=64
SEED=12345
echo "Fixed parameters: L=128 x0=64 N=$N K=$K seed=$SEED; pilot job 10718"
outdir="results/scaling-${SLURM_JOB_ID}"
mkdir -p "$outdir"
cp part_a.cpp part_b.cpp scaling.sh "$outdir/"
grep -n 'const int K = 64;' "$outdir/part_a.cpp" "$outdir/part_b.cpp"
sha256sum "$outdir/part_a.cpp" "$outdir/part_b.cpp"
set -x
g++ -O3 -march=native -std=c++17 -fopenmp "$outdir/part_a.cpp" -o "$outdir/part_a"
g++ -O3 -march=native -std=c++17 -fopenmp "$outdir/part_b.cpp" -o "$outdir/part_b"
set +x
printf 'cluster,partition,node,job_id,compiler,mode,threads,schedule,binding,phase,rep,L,x0,N,K,seed,H,tot_T,seconds\n' > "$outdir/runs.csv"
ref_h=''
ref_steps=''
measure() {
    local mode=$1 threads=$2 phase=$3 rep=$4 executable output seconds hits steps actual
    [[ "$threads" -le "$SLURM_CPUS_PER_TASK" ]] || return 1
    export OMP_NUM_THREADS="$threads"
    executable="$outdir/part_b"
    [[ "$mode" != serial ]] || executable="$outdir/part_a"
    output="$outdir/${mode}-${threads}-${phase}-${rep}.txt"
    echo "RUN mode=$mode threads=$threads phase=$phase rep=$rep"
    env | sort | grep '^OMP_'
    "$executable" L=128 x0=64 N="$N" seed="$SEED" | tee "$output"
    seconds=$(awk '/^Wall time \(s\):/ {print $4}' "$output")
    hits=$(awk '/^Right-boundary hit count/ {print $NF}' "$output")
    steps=$(awk '/^Total step count/ {print $NF}' "$output")
    awk -v t="$seconds" 'BEGIN {exit !(t>0)}'
    [[ -n "$hits" && -n "$steps" ]] || return 1
    if [[ -z "$ref_h" ]]; then ref_h=$hits; ref_steps=$steps; fi
    [[ "$hits" == "$ref_h" && "$steps" == "$ref_steps" ]] || { echo 'ERROR: Integer counts differ'; return 1; }
    if [[ "$mode" == openmp ]]; then
        actual=$(awk '/^Actual OpenMP threads:/ {print $NF}' "$output")
        [[ "$actual" == "$threads" ]] || { echo 'ERROR: Wrong team size'; return 1; }
    fi
    printf 'Shabyt,%s,%s,%s,GCC-14.3.0,%s,%s,static,close,%s,%s,128,64,%s,%s,%s,%s,%s,%s\n' "$SLURM_JOB_PARTITION" "$node" "$SLURM_JOB_ID" "$mode" "$threads" "$phase" "$rep" "$N" "$K" "$SEED" "$hits" "$steps" "$seconds" >> "$outdir/runs.csv"
}
measure serial 1 warmup 0
for rep in 1 2 3; do measure serial 1 timed "$rep"; done
for threads in 1 2 4 8 16 32 48 64; do
    measure openmp "$threads" warmup 0
    for rep in 1 2 3; do measure openmp "$threads" timed "$rep"; done
done
awk -F, 'NR>1 && $10=="timed" {key=$6 SUBSEP $7; if(!(key in best)||$19<best[key])best[key]=$19} END {ts=best["serial" SUBSEP 1]; print "mode,threads,min_seconds,speedup,efficiency"; printf "serial,1,%.9g,1,1\n",ts; split("1 2 4 8 16 32 48 64",ms," "); for(i=1;i<=8;i++){m=ms[i];t=best["openmp" SUBSEP m];printf "openmp,%d,%.9g,%.9g,%.9g\n",m,t,ts/t,ts/t/m}}' "$outdir/runs.csv" > "$outdir/summary.csv"
cat "$outdir/summary.csv"
echo 'SCALING_COMPLETE: all integer counts and OpenMP team sizes verified.'
