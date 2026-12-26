#!/bin/bash -l
# PHYS 421 assignment 7 on Irgetas (H100 GPUs). Make the data first, on the login node (see README.md), then:
#   sbatch run_irgetas.slurm B     hardware, the starter (question 3), Part B three times, data facts,
#                                  week and routes of January, Part D (CuPy)
#   sbatch run_irgetas.slurm C     Part C: every configuration three times, week and routes of the year
# "-l" in the first line makes the `module` command available inside the job.
#SBATCH --job-name=a7taxi
#SBATCH --partition=H100
#SBATCH --qos=stud-h100          # your default QoS (stud-zen4) is CPU-only and is refused on H100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=a7_%j.log
#SBATCH --exclude=g003           # on 21 Nov its GPU gave "CUDA error: initialization error" (job 51929)

PART=${1:-B}
PY=~/phys421_venv/bin/python
module purge
module load CUDA/13.0.0
echo "job $SLURM_JOB_ID, part $PART, on $(hostname), $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max,pcie.link.gen.current,pcie.link.width.current --format=csv
nvcc --version | tail -2
nvcc -O3 -arch=sm_90 taxi.cu -o taxi || exit 1

if [ "$PART" = B ]; then
    echo "=== hardware (question 1)"
    nvidia-smi -q | grep -A3 "PCI"
    lscpu | grep -E "^Model name|^CPU\(s\)"
    echo "=== the starter, unchanged (question 3)"
    nvcc -O3 -arch=sm_90 taxi_starter.cu -o taxi_starter && ./taxi_starter month taxi_2024-01.bin
    for r in 1 2 3; do
        echo "=== Part B, run $r"
        ./taxi month taxi_2024-01.bin
    done
    echo "=== data facts (questions 3 and 7)"
    $PY data_stats.py taxi_2024-01.bin
    echo "=== week and routes, January (question 9)"
    $PY week_routes.py taxi_2024-01 taxi_2024-01.bin
    echo "=== Part D: CuPy (question 14)"
    module load CUDA/12.9.1              # CuPy is the cupy-cuda12x wheel
    CUDA_PATH=$EBROOTCUDA $PY cupy_taxi.py taxi_2024-01.bin
elif [ "$PART" = C ]; then
    for r in 1 2 3; do
        echo "=== Part C, repetition $r"
        for ns in 1 2 4; do ./taxi year taxi_2024.bin 4194304 $ns; done
        for ns in 1 4; do ./taxi year taxi_2024.bin 4194304 $ns pageable; done
        for c in 65536 262144 1048576 16777216; do ./taxi year taxi_2024.bin $c 4; done
        for c in 65536 1048576 16777216; do ./taxi year taxi_2024.bin $c 1; done
    done
    echo "=== week and routes, the year (question 13)"
    $PY week_routes.py year taxi_2024.bin
fi
echo "done $(date)"
