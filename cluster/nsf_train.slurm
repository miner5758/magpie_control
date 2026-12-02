#!/usr/bin/env bash
# ACT training on one DeltaAI GH200 for a LeRobot dataset tag (v0, v1, ...).
# Copy to DeltaAI as ~/nsf_train.slurm, set --account below, then:
#   sbatch --job-name=act_<tag> --output=act_<tag>_%j.log ~/nsf_train.slurm <tag> <steps>
# Runs so far: v0 with 100000 steps (job 2621694, 2026-07-07: ~62 min, loss ~0.043, the
# version that worked) and v1 with 150000 steps. Without --job-name/--output the job is
# named "act" and logs to act_<jobid>.log.
# Env setup first — see docs/guides/DELTAAI_TRAINING.md step 5 (module 2.7.0 + cuda, venv, lerobot==0.4.4).
#SBATCH --account=bgcd-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --gpus-per-node=1
#SBATCH --job-name=act
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=act_%j.log
set -euo pipefail
TAG="${1:?usage: sbatch nsf_train.slurm <tag> <steps>}"
STEPS="${2:?usage: sbatch nsf_train.slurm <tag> <steps>}"
echo "ACT training: dataset magpie/${TAG}, ${STEPS} steps"
module purge
module load python/miniforge3_pytorch/2.7.0
module load cuda
source ~/lerobot_env/bin/activate
python -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=magpie/${TAG} \
  --dataset.root=$HOME/lerobot_${TAG} \
  --policy.type=act \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --output_dir=$HOME/act_${TAG}_run \
  --batch_size=8 \
  --steps=${STEPS} \
  --save_freq=10000 \
  --log_freq=200 \
  --wandb.enable=false
