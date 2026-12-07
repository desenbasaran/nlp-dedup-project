#!/bin/bash
#SBATCH --job-name=suffix-smoke
#SBATCH --partition=interactive_cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=suffix-smoke-%j.out

set -euo pipefail

lee_repo=${1:?Pass the absolute path to the cloned deduplicate-text-datasets repo}
if ! command -v cargo >/dev/null; then
    echo 'Cargo is missing. Load the Skipjack Rust environment before submitting.' >&2
    exit 1
fi

git -C "$lee_repo" rev-parse HEAD
cargo --version
cargo build --release --jobs "${SLURM_CPUS_PER_TASK:-2}" \
    --manifest-path "$lee_repo/Cargo.toml" --target-dir "$lee_repo/target"
tool="$lee_repo/target/release/dedup_dataset"

work_dir=$(mktemp -d "${SLURM_SUBMIT_DIR:-$PWD}/suffix-smoke-${SLURM_JOB_ID:-local}-XXXXXX")
printf 'Artifacts saved in %s\n' "$work_dir"
cd "$work_dir"

# Only REPEATED! occurs twice at length 9. Its neighboring bytes differ.
printf 'AxREPEATED!B\nCyREPEATED!D\nz' > toy.bin
"$tool" make --data-file toy.bin

for length in 9 10; do
    cache="./cache-$length"
    "$tool" self-similar --data-file toy.bin --length-threshold "$length" \
        --cache-dir "$cache" --num-threads 1
    "$tool" collect --data-file toy.bin --length-threshold "$length" \
        --cache-dir "$cache" | tee "collect-$length.txt"
done

awk 'out {print} $0 == "out" {out=1}' collect-9.txt > ranges-9.txt
diff -u <(printf '2 11\n15 24\n') ranges-9.txt
grep -q '^No duplicates found!' collect-10.txt
echo 'PASS: both 9-byte matches found, zero 10-byte matches.'
