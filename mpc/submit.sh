#!/bin/bash
#SBATCH --partition=compute
#SBATCH --job-name=mpc2D
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --output=job.out

echo Running on host `hostname`
echo Start: `date`

module purge
module load cuda/12.9

# nvcc -std=c++17 mpc2D.cu -o mpc2D -lm
# echo Compilation Done

./mpc2D 10000000 0 69

echo End: `date`
