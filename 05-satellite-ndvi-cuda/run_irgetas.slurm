#!/bin/bash -l
# PHYS 421 assignment 5 on Irgetas (H100 GPUs). Submit from the repository root with:  sbatch run_irgetas.slurm
# "-l" in the first line makes the `module` command available inside the job.
# Irgetas is shared with research groups: a job may wait in the queue for hours. Check with `squeue --me`.
# Results go to results/irgetas-<jobid>/, the job log to a5_<jobid>.log.
#SBATCH --job-name=a5ndvi
#SBATCH --partition=H100
#SBATCH --qos=stud-h100          # your default QoS (stud-zen4) is CPU-only and is refused on H100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=a5_%j.log

set -e
module purge
module load CUDA/13.0.0
echo "job $SLURM_JOB_ID on $(hostname), $(date -u)"
nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv

TILE=41UQQ
D=$PWD/data/$TILE
R=results/irgetas-$SLURM_JOB_ID
mkdir -p "$R"
nvcc -O3 -arch=sm_90 ndvi.cu -o ndvi
(date -u; echo; nvidia-smi; echo; nvcc --version; echo; lscpu | head -20) > "$R/environment.txt"
DATES=$(python3 -c "import json;print(' '.join(json.load(open('$D/meta.json'))['dates']))")
cd "$R"
for DATE in $DATES; do                                                      # Parts B-E
    ../../ndvi $D/${DATE}_B04.u16 $D/${DATE}_B08.u16 10980 10980 1000 results.csv | tee run_$DATE.txt
    mv ndvi_preview.pgm ndvi_${TILE}_${DATE}.pgm
    mv ndvi_preview_f16.pgm ndvi_${TILE}_${DATE}_f16.pgm; mv ndvi_preview_i8.pgm ndvi_${TILE}_${DATE}_i8.pgm
done
LATE=$DATE
for B in 32 64 128 256 512 1024; do                                         # Part C, block sizes
    ../../ndvi $D/${LATE}_B04.u16 $D/${LATE}_B08.u16 10980 10980 1000 results_block.csv $B bc | tee -a block_study.txt
done
rm -f ndvi_preview.pgm
set -- $DATES                                                               # Part F, change map
../../ndvi --change $D/${1}_B04.u16 $D/${1}_B08.u16 $D/${2}_B04.u16 $D/${2}_B08.u16 10980 10980 1000 change.csv | tee change.txt
mv delta_preview.pgm delta_${TILE}.pgm
echo "done $(date -u)"
