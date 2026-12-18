#!/bin/bash
#SBATCH --partition=compute
#SBATCH --job-name=TEST
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=3-0
#SBATCH --gres=gpu:1

echo Running on host `hostname`
echo Time is `date`

echo "Filename: $0"
echo "pe: $1"
echo "beta: $2"
echo "niter: $3"
echo "nskip: $4"
echo "seed: $5"
echo "id: $6"

echo Time is `date`

# echo "Script name: $0"
# echo "First arg $1"
# echo "Num $#"
# echo "All args: $@"
