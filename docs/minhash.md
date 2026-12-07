# MinHash + LSH near-deduplication (Person 2)

Script: `scripts/minhash_dedup.py`. Config: `configs/dedup/minhash.json`. Job: `slurm/minhash_dedup.slurm`.
Test: `python tests/test_minhash_dedup.py`.

## Method
1. **Normalize**: NFKC, lowercase, remove punctuation, split on whitespace.
2. **Shingle**: word n-grams (`ngrams`). A document shorter than n words is a single shingle.
3. **MinHash**: `num_perm` hash functions `h(x) = (a·x + b) mod (2^61−1)` over 32-bit shingle hashes,
   taking the minimum per document. Signatures are cached per n, so extra thresholds are cheap to add.
4. **LSH**: for each threshold t, choose bands b and rows r (b·r ≤ `num_perm`) that minimize the
   false-positive plus false-negative area under the S-curve 1−(1−s^r)^b. Documents sharing any
   band bucket become candidates.
5. **Verify** (`verify`): keep a candidate pair only if its signature-estimated Jaccard is ≥ t.
   Buckets larger than `max_pairwise` (boilerplate) are compared against their earliest member
   only, not pair by pair.
6. **Cluster**: union-find over the verified pairs. Keep the earliest document (input order) of
   each cluster and remove the rest.

## Running on ARCH (Skipjack)
One-time setup on the login node (it has internet; compute nodes may not):
```
python3 -m venv ~/venvs/dedup && source ~/venvs/dedup/bin/activate && pip install numpy tiktoken
export TIKTOKEN_CACHE_DIR=$HOME/.cache/tiktoken && python3 -c "import tiktoken; tiktoken.get_encoding('gpt2')"
cp .env.example .env            # set NLP_DEDUP_ROOT to where outputs should go
python3 tests/test_minhash_dedup.py
```
Then, from the repo root:
```
python3 scripts/minhash_dedup.py --config configs/dedup/minhash.json --run-id pilot-01 --max-docs 5000   # quick pilot
sbatch slurm/minhash_dedup.slurm minhash-full-01                                                         # full run
```
`configs/dedup/minhash.json` holds the settings of the full run (input: the 250k-doc
`download_data.py` sample, fields `text`/`doc_id`, gpt2, 3 shingle sizes × 4 thresholds); any
setting can be overridden on the command line, e.g. `--input other.jsonl --thresholds 0.8`.
`slurm/minhash_dedup.slurm` uses `interactive_cpu` with 4 CPUs and 8000M, the per-user maximum
(2000 MB per CPU; asking for `8G` needs 5 CPUs and the job never starts). The full run took
7.5 minutes. Relative input paths are resolved under `NLP_DEDUP_ROOT`. Running again with the
same run id resumes: cached tokens and signatures are reused and finished settings are skipped
(`--overwrite` redoes them).

Results of run `minhash-full-250k` are in `results/minhash/minhash-full-250k/`. Its corpora and
removed-doc lists are on ARCH under `/projects/dkhasha1/amahadi1/minhash-full/data/`.

## Outputs (setting = `minhash_n{n}_t{t}`)
| location | contents |
|---|---|
| `$NLP_DEDUP_ROOT/data/minhash/<run>/<setting>/train.bin` | kept docs' gpt2 tokens in input order, EOT (50256) after each doc, `uint16` (nanoGPT style) |
| `$NLP_DEDUP_ROOT/data/removed/minhash/<run>/<setting>.jsonl` | per removed doc: `doc_id`, `doc_index`, `kept_rep_id`, `est_jaccard_to_rep`, `cluster_size`, `n_tokens` (no text). This is the add-back pool |
| `$NLP_DEDUP_ROOT/data/interim/minhash/<run>/` | tokenization and signature cache (safe to delete) |
| `results/minhash/<run>/<setting>/stats.json` | counts, LSH b/r, candidate pairs, sha256 of outputs and inputs, git commit |
| `results/minhash/<run>/summary.csv`, `config_resolved.json` | one row per setting; the fully resolved config |

Read a corpus with `np.memmap(path, dtype=np.uint16, mode="r")`.

## Validation
`tests/make_minhash_fixture.py` builds a synthetic corpus of unique docs plus exact copies,
~1%-word edits and ~30%-word edits. The test checks that every exact copy is removed, that
30%-edited docs and originals are never removed, that no removed doc is linked to a different
source, that fewer light edits are caught as the threshold rises, and that `train.bin` matches the
stated token and document counts.

## Known limitations
- All document text is held in memory (a few GB for 300M tokens). Fine for this project's
  size, not for much larger corpora.
- In oversized buckets, members that match each other but not the bucket's earliest member can be
  missed.
- Which copy is kept is decided by input order, not by quality or length.
