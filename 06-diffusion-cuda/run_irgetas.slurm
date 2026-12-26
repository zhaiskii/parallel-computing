#!/bin/bash -l
# PHYS 421 assignment 6 on Irgetas (H100 GPUs): every measurement of the report.
# Submit from the directory with diffusion.cu:  sbatch run_irgetas.slurm
# "-l" in the first line makes the `module` command available inside the job.
# Output: a6_<jobid>.log (everything) and results/irgetas/*.txt, read by `python3 plot_results.py results/irgetas`.
# The whole class shares 4 GPUs and Irgetas is shared with research groups: expect to wait. Check with `squeue --me`.
#SBATCH --job-name=a6diff
#SBATCH --partition=H100
#SBATCH --qos=stud-h100          # your default QoS (stud-zen4) is CPU-only and is refused on H100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=a6_%j.log

module purge
module load CUDA/13.0.0
R=results/irgetas
mkdir -p $R
(date -u; echo "Slurm job $SLURM_JOB_ID on $(hostname)"; echo; nvidia-smi; echo; nvcc --version; echo
 g++ --version | head -1; echo; lscpu | head -20; echo; free -g) | tee $R/environment.txt

nvcc -O3 -arch=sm_90 diffusion.cu -o diffusion || exit 1
nvcc -O3 -arch=sm_90 -fmad=false diffusion.cu -o diffusion_nofma || exit 1
./diffusion info | tee $R/info.txt

# questions 4-7
./diffusion validate | tee $R/validate_fma.txt
./diffusion_nofma validate | tee $R/validate_nofma.txt

# questions 9-11: three rounds, SM and memory clocks logged every 100 ms
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,nounits \
    -i "${CUDA_VISIBLE_DEVICES:-0}" -lms 100 > $R/clocks.csv &
MON=$!
for rnd in 1 2 3; do
    echo "=== round $rnd"
    for N in 1024 4096; do
        for k in naive tiled; do ./diffusion bench $N $k 32 8; done
    done
done | tee $R/bench_fma.txt
kill $MON; wait $MON 2>/dev/null
tail -n +2 $R/clocks.csv | cut -d, -f2 | tr -d ' ' | grep -E '^[0-9]+$' | sort -n > $R/sm_clocks.tmp
n=$(wc -l < $R/sm_clocks.tmp)
echo "SM clock during the benchmark: min $(head -1 $R/sm_clocks.tmp), median $(sed -n "$(( (n + 1) / 2 ))p" $R/sm_clocks.tmp)," \
     "max $(tail -1 $R/sm_clocks.tmp) MHz ($n samples)" | tee -a $R/bench_fma.txt
rm $R/sm_clocks.tmp

# question 6: does -fmad=false change the speed?
for N in 1024 4096; do
    for k in naive tiled; do ./diffusion_nofma bench $N $k 32 8; done
done | tee $R/bench_nofma.txt

./diffusion checks 1024 | tee $R/checks.txt        # question 8
./diffusion floatmode | tee $R/floatmode.txt       # question 12
(./diffusion copy 4096; ./diffusion copy 1024) | tee $R/copy.txt   # question 13

# extra for question 10: block shapes, N = 4096
for s in "32 8" "32 4" "32 16" "32 32" "64 4" "128 2" "256 1" "16 16" "16 8" "8 8"; do
    for k in naive tiled; do ./diffusion bench 4096 $k $s; done
done | tee $R/blocks.txt
echo "done $(date -u)"
