#!/bin/bash
#SBATCH --partition=compute
#SBATCH --job-name=RIGID_BODY
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=3-0
#SBATCH --output=job_%j.out
#SBATCH --gres=gpu:1

echo Running on host `hostname`
echo Time is `date`

module load cuda/12.9

export CUDA_HOME=/apps/cuda/12.9
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

nvcc md_mpc.cu -o md_mpc.out -O2

echo pe 40 beta -4 niter 100000000 nskip 100000 seed 5278

./md_mpc.out 40 -4 100000000 100000 5278

echo Time is `date`
