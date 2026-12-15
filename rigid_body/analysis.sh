#!/bin/bash
#SBATCH --partition=compute
#SBATCH --job-name=ANALYSIS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=3-0
#SBATCH --output=job_analysis.out

echo Running on host `hostname`
echo Time is `date`

module load anaconda3/2024.10
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate thesis

python analysis_slurm.py $@


echo Time is `date`
