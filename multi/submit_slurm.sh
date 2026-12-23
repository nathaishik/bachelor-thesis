#!/bin/bash
#SBATCH --partition=compute
#SBATCH --job-name=SUBMISSIONJOB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=3-0
# Submit from the repo root: sbatch multi/submit_slurm.sh
#SBATCH --output=multi/slurm_output/job_submission_%j.out

echo Running on host `hostname`
echo Time is `date`

module load anaconda3/2024.10
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate thesis

python multi/slurm_scripts/main_slurm.py --betas 4 -4 2 -2 --pp_frac 0.1 0.25 0.5 0.75 0.9 --pe 20 --niter 200000000 --nskip 100000 --seed 123 --compile


echo Time is `date`
