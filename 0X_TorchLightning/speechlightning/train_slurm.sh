#!/bin/bash
# Example SLURM job. Submit from the repository root; Hydra overrides are passed through, e.g.
#   mkdir -p output/slurm_log
#   sbatch train_slurm.sh model=train_DeepVQE paths.data_dir=/path/to/data
# Partition and GPU type (--partition, --gres) are cluster-specific, adapt them to your site.

#SBATCH --time=2-00:00:00
#SBATCH --partition=gpu
#SBATCH --job-name=train
#SBATCH --mem=16000M
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --output=./output/slurm_log/slurm.%j.out

echo "Train job" $SLURM_JOB_ID "on" $(hostname)

HYDRA_FULL_ERROR=1 srun -l python ./speechlightning/hydra_runner.py "$@"
