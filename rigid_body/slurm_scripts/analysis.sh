#!/bin/bash
#SBATCH --partition=compute
#SBATCH --job-name=ANALYSIS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=3-0
#SBATCH --output=slurm_output/jobs/job_analysis_%j.out

echo Running on host `hostname`
echo Time is `date`

module load anaconda3/2024.10
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate thesis

mkdir -p slurm_output
export ANALYSIS_ERRORFILE=slurm_output/analysiserror.log
python check_traj.py "$@"


echo Time is `date`
