#!/usr/bin/env bash
#SBATCH --job-name=exact-dedup
#SBATCH --partition=low
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=exact-dedup-%j.log

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this job from the exact_dedup directory}"
export RAYON_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

exec "${PYTHON:-python3}" exact_dedup.py \
    "${1:-../redpajama-fresh/sample_250000.jsonl}" \
    --tokenizer "${2:-./gpt2-tokenizer.json}" \
    --output-dir "${3:-./exact-dedup-results}"
