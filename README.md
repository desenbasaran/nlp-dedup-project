# Deduplication in language model pretraining

A four-person NLP self-supervised learning project comparing raw RedPajama-Data-V2 with exact, MinHash/LSH, and suffix-array substring deduplication, plus duplicate add-back. This repository is a **scaffold**: scripts and batch jobs are intentionally nonfunctional until implemented and configured. No data, results, or models are supplied.

## Experimental design

Construct one shared, approximately 300M-token raw training sample, preserving natural duplication and document boundaries. Derive all variants from it and use one separate, unchanged held-out set. Pilot the pipeline on a small sample first. Only fetch the source shards needed, and record shard versions, sampling seeds, checksums, document IDs, source metadata, and tokenizer-based counts. The source schema must be verified before implementing the loader. JSONL is a candidate document format; any training-optimized format should remain separate. Preserve removed documents and substring spans linked to original IDs for add-back.

Compare raw, exact, MinHash at two thresholds, and suffix arrays at two minimum lengths. The proposed minimum also includes 10%, 25%, and 50% add-back to a chosen deduplicated corpus; reuse that corpus's run for 0%. Thresholds, lengths, add-back unit and base corpus remain undecided. Extra random seeds are optional. Keep architecture, tokenizer, initialization seed, optimizer, learning rate and schedule, batch size, context length, evaluation procedure and processed-token budget fixed across conditions. Smaller corpora may require more passes; the 300M source-token target is distinct from the training budget.

Report held-out perplexity, training and validation loss against processed tokens, documents and tokens removed, learning progress at the same budget, loss on duplicated versus unique passages, and train/evaluation overlap. Define the passage selection and overlap handling before comparing results. Do not invent results.

## Repository layout

- `configs/`: JSON templates with `null` for unresolved choices; component subdirectories are available as the project grows.
- `scripts/`: explicitly unfinished command-line entry points for data, methods, training, evaluation, and plotting. Reusable code may go in `src/nlp_dedup/`.
- `slurm/`: guarded batch templates; GPU requests follow the course example, while CPU settings and environment are unverified.
- `results/<method>/<run-id>/`: small, shareable actual configurations, dataset statistics, loss CSVs, and evaluation results. Use unique run IDs to avoid collisions; include processed tokens in both loss files.
- `figures/`: shareable comparative figures with source run references. `reports/`, `experiments/`, and `docs/` hold report sources, run notes, and decisions.
- `data/`: local data folders and small versioned manifests; `artifacts/`, `checkpoints/`, and `logs/` are local generated outputs. Large shared data and checkpoints belong on ARCH, not GitHub.
- `notebooks/` and `tests/`: exploratory work and small synthetic fixtures/tests.

Git tracks code, configurations, documentation, manifests, results, and figures; it ignores data contents, logs, checkpoints, and large generated artifacts. Never put corpus text or credentials into manifests. See [data guidance](data/README.md) and [experiment records](experiments/README.md).

## ARCH and shared storage

The proposed shared root is `/projects/dkhasha1/nlp-deduplication/`. The account owner has reported write access to its parent, but project authorization and all four members' access are **not confirmed**. Do not create it until those are confirmed. Copy `.env.example` to `.env` and set `NLP_DEDUP_ROOT` for your environment; scripts must explicitly read this setting once implemented. A local path can be used for pilot work. Each teammate keeps their own repository clone and points to the same shared data, avoiding four full copies.

Under the shared root, the proposed layout is `data/{source,raw,exact,minhash,suffix,removed,evaluation,addback}/` and `checkpoints/{raw,exact,minhash,suffix,addback}/`. Use run-specific subdirectories and never overwrite another job's outputs. Track durable locations and checksums in small manifests, without credentials.

The [course GPU guide](https://self-supervised.cs.jhu.edu/fa2026/files/readings/skipjack-gpu.html) documented `interactive_gpu`, `gpu:2g.20gb:1` (one approximately 20 GB A100 MIG instance), and a four-hour maximum when verified on October 20, 2026. Its example requests one CPU, 2 GB system RAM, and one hour; these are examples, not confirmed sufficient for this project. Verify current resources and your account before submitting. CPU partition, account/QoS, Python module, CUDA environment, and appropriate memory remain unverified. Templates exit immediately until completed; they are not ready to submit. Use CPU resources for preparation and deduplication where possible.

After implementation, activate the verified environment, submit a configured job with `sbatch slurm/train.slurm`, monitor with `squeue -u "$USER"`, and inspect completion with `sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed`. Configure unique output locations before submission. Long training runs must periodically checkpoint model, optimizer, scheduler, progress, processed tokens, random state, and data iterator state; implement and test resume before relying on it. No resume behavior exists yet.

## Collaboration and implementation order

1. Confirm shared access, environment, dependency versions, dataset schema and unresolved experimental settings. All teammates use compatible locked versions; `requirements.txt` lists unpinned candidates, not a tested environment.
2. Person 1: implement selective shard sampling, fixed evaluation split, pilot checks, raw baseline data, and exact deduplication. Person 2: implement memory-conscious MinHash/LSH and threshold experiments. Person 3: implement suffix-array processing and traceable removed spans. Person 4: implement the common training pipeline, checkpoint/resume, and add-back. Coordinate the shared data and result interfaces first.
3. Together implement overlap checks, common evaluation and plots; test each component on small synthetic data and the pilot sample before scaling. Run the agreed experiments only after verifying consistent settings and result formats.
4. Use branches and review changes on GitHub. Commit small actual metrics and figures with resolved configuration, code revision, data manifest, seed, and run ID; store large data and checkpoints on shared storage. Never commit secrets.

## Decisions still needed

Source snapshots, partitions, sampling and split strategy; pilot size; data schema and normalization; model architecture, size and tokenizer; initialization and sampling seeds; training budget, optimizer, learning rate, schedule, batch size and context length; MinHash shingles, LSH settings and thresholds; substring lengths and boundary behavior; add-back base, unit and selection; overlap and passage-selection protocols; checkpoint cadence; dependency versions; CPU/cluster environment and storage authorization. Resolve these explicitly rather than silently assigning values in code.
