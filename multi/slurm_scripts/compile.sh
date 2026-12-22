#!/bin/bash
#SBATCH --partition=compute
#SBATCH --job-name=COMPILEJOB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=3-0
#SBATCH --output=slurm_output/jobs/job_compilation_%j.out
#SBATCH --gres=gpu:1

echo Running on host `hostname`
echo Time is `date`

module load cuda/12.9

export CUDA_HOME=/apps/cuda/12.9
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

nvcc -O2 -g -DNDEBUG $1.cu -o $1.out

echo Time is `date`
