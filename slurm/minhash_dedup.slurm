#!/bin/bash
#SBATCH --job-name=dedup-minhash
#SBATCH --partition=interactive_cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8000M
#SBATCH --time=02:00:00
#SBATCH --output=logs/minhash_%j.out
# Verified on ARCH Skipjack (Dec 7, 2026). interactive_cpu allows 4 CPUs per user, 2000 MB per
# CPU and 4 h, so 4 CPUs / 8000M is the maximum (writing 8G = 8192M silently needs 5 CPUs and
# the job stays pending with QOSMaxCpuPerUserLimit). The full 250k-doc run (~328M tokens,
# 3 shingle sizes x 4 thresholds) took 7.5 min with these settings.
# Submit from the repo root so logs/ exists:  sbatch slurm/minhash_dedup.slurm [RUN_ID]
set -euo pipefail

RUN_ID="${1:-minhash-${SLURM_JOB_ID}}"

# Python environment with numpy + tiktoken (python3 -m venv ~/venvs/dedup && pip install numpy tiktoken).
source "${VENV:-$HOME/venvs/dedup}/bin/activate"
# Compute nodes may lack internet: download the tokenizer once on the login node with the same
# TIKTOKEN_CACHE_DIR:  python -c "import tiktoken; tiktoken.get_encoding('gpt2')"
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-$HOME/.cache/tiktoken}"

# NLP_DEDUP_ROOT comes from the environment or .env. Rerunning with the same RUN_ID
# resumes: cached signatures are reused and finished settings are skipped.
python scripts/minhash_dedup.py \
  --config configs/dedup/minhash.json \
  --run-id "$RUN_ID" \
  --workers "${SLURM_CPUS_PER_TASK}"
