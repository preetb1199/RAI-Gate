#!/bin/bash
# Example Slurm job for U-M Great Lakes. Edit the account, then: sbatch scripts/greatlakes.sbatch
#SBATCH --job-name=injd
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

module load python/3.11 cuda
source .venv/bin/activate
export OPENAI_API_KEY=${OPENAI_API_KEY:?set it in your environment}
python -m injd.cli train
python -m injd.cli eval
