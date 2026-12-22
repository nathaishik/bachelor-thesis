#!/bin/bash
#SBATCH --partition=compute
#SBATCH --job-name=SUBMISSIONJOB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=3-0
# Submit from the repo root: sbatch rigid_body/submit_slurm.sh
#SBATCH --output=rigid_body/slurm_output/job_submission_%j.out

echo Running on host `hostname`
echo Time is `date`

module load anaconda3/2024.10
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate thesis

python rigid_body/slurm_scripts/main_slurm.py --betas -4 -2 0 2 4 --pe 40 --niter 100000 --nskip 0 --seed 123 --passive


echo Time is `date`
