#!/bin/bash
#SBATCH --job-name=suffix-pilot
#SBATCH --partition=interactive_cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=suffix-pilot-%j.out
set -euo pipefail

script=${1:?Pass the path to scripts/suffix_dedup.py followed by its arguments}
shift
"${PYTHON:-python3}" "$script" "$@"
