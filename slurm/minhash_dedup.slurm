#!/bin/bash
#SBATCH --job-name=dedup-minhash
# TODO: set a verified CPU partition (`sinfo -s`) and account/QoS if required.
#       sbatch rejects the placeholder below, so this cannot be submitted by accident.
#SBATCH --partition=TODO_SET_PARTITION
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/minhash_%j.out
# Resources are an estimate for ~300M tokens (texts held in RAM, 128 perms) and are
# unverified; check `sacct -j JOB_ID --format=JobID,Elapsed,MaxRSS` after a pilot run.
# Submit from the repo root so logs/ exists:  sbatch slurm/minhash_dedup.slurm [RUN_ID]
set -euo pipefail

RUN_ID="${1:-minhash-${SLURM_JOB_ID}}"

# TODO: activate the verified environment (needs numpy + tiktoken), e.g.
# source ~/venvs/dedup/bin/activate
# Compute nodes may lack internet: download the tokenizer once on the login node with the same
# TIKTOKEN_CACHE_DIR:  python -c "import tiktoken; tiktoken.get_encoding('gpt2')"
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-$HOME/.cache/tiktoken}"

# NLP_DEDUP_ROOT comes from the environment or .env. Rerunning with the same RUN_ID
# resumes: cached signatures are reused and finished settings are skipped.
python scripts/minhash_dedup.py \
  --config configs/dedup/minhash.json \
  --run-id "$RUN_ID" \
  --workers "${SLURM_CPUS_PER_TASK}"
