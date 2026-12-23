#!/bin/bash
#SBATCH --partition=compute
#SBATCH --job-name=FLOW
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=3-0
#SBATCH --output=job_flow_%j.out

echo Running on host `hostname`
echo Time is `date`

module load anaconda3/2024.10
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate thesis

python flow_plot.py $@

echo Time is `date`
