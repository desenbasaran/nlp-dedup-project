#!/bin/bash
#SBATCH --job-name=dedup-evaluate
#SBATCH --partition=interactive_gpu
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
# TODO: Set an output path that exists before submission.
# TODO: Confirm account/QoS and resource requirements for your job.
set -euo pipefail

# TEMPLATE ONLY: activate the verified Python/CUDA environment and replace this
# guard with a command invoking scripts/evaluate.py and its configuration.
echo "Template only: configure environment and command before submitting." >&2
exit 1
