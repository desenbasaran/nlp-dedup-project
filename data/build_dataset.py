"""Tokenize RedPajama documents and filter train/evaluation passage overlap."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory


def rows(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches():
            yield from batch.to_pylist()
    else:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def passages(paths, tokenizer, width, batch_size=32):
    for path in paths:
        batch = []
        for row_number, row in enumerate(rows(path), start=1):
            text = row["text"]
            if not text or not text.strip():
                continue
            meta = row.get("meta") or {}
            if isinstance(meta, str):
                meta = json.loads(meta)
            source = (
                row.get("red_pajama_subset") or meta.get("red_pajama_subset")
                or row.get("source") or meta.get("source") or str(path)
            )
            digest = hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
            document = {
                "input": str(path),
                "row": row_number,
                "doc_id": row.get("doc_id"),
                "document_hash": digest,
                "source": str(source),
                "language": meta.get("language"),
                "partition": meta.get("partition"),
            }
            batch.append((text, document))
            if len(batch) == batch_size:
                yield from tokenize(batch, tokenizer, width)
                batch.clear()
        if batch:
            yield from tokenize(batch, tokenizer, width)


def tokenize(batch, tokenizer, width):
    encodings = tokenizer.encode_batch([text for text, _ in batch], add_special_tokens=False)
    for (_, document), encoding in zip(batch, encodings):
        ids = encoding.ids
        for offset in range(0, len(ids) - width + 1, width):
            yield ids[offset:offset + width], {**document, "token_offset": offset}


def split_for(document_hash, seed):
    key = f"{seed}:{document_hash}".encode()
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 100
    if bucket < 5:
        return "validation"
    if bucket < 10:
        return "test"
    return "train"


def windows(tokens, size):
    for start in range(len(tokens) - size + 1):
        yield tuple(tokens[start:start + size])


def reservoir_add(sample, item, seen, capacity, rng):
    if len(sample) < capacity:
        sample.append(item)
    else:
        index = rng.randrange(seen)
        if index < capacity:
            sample[index] = item


def build(args, tokenizer, np, output):
    samples = {"validation": [], "test": []}
    seen = dict.fromkeys(samples, 0)
    eval_rng = random.Random(args.seed)
    stats = {"train_candidates": 0, "overlap_excluded": 0, "duplicates_excluded": 0}
    train_hashes = set()
    overlap_size = args.overlap_tokens
    dtype = np.dtype("<u4")

    with NamedTemporaryFile(dir=output) as staged_train:
        for split, path in (("validation", args.validation), ("test", args.test)):
            if path is None:
                continue
            for tokens, document in passages([path], tokenizer, args.passage_tokens):
                seen[split] += 1
                reservoir_add(samples[split], (tokens, document), seen[split],
                              args.eval_passages, eval_rng)

        with (output / "passages.jsonl").open("w", encoding="utf-8") as metadata:
            for tokens, document in passages(args.inputs, tokenizer, args.passage_tokens):
                split = "train" if args.validation else split_for(document["document_hash"], args.seed)
                if split != "train":
                    seen[split] += 1
                    reservoir_add(samples[split], (tokens, document), seen[split],
                                  args.eval_passages, eval_rng)
                    continue
                staged_train.write(np.asarray(tokens, dtype=dtype).tobytes())
                metadata.write(json.dumps(document) + "\n")
                stats["train_candidates"] += 1
        staged_train.flush()
        staged_train.seek(0)

        held_out = set()
        for split, sample in samples.items():
            kept = []
            with (output / f"{split}.jsonl").open("w", encoding="utf-8") as metadata:
                for tokens, document in sample:
                    spans = set(windows(tokens, overlap_size))
                    if spans & held_out:
                        continue
                    held_out.update(spans)
                    kept.append(tokens)
                    metadata.write(json.dumps(document) + "\n")
            if not kept:
                raise ValueError(f"Empty {split} split after overlap filtering.")
            np.save(output / f"{split}.npy", np.asarray(kept, dtype=dtype))
            stats[f"{split}_passages"] = len(kept)

        prefixes = {span[:2] for span in held_out}
        width = args.passage_tokens
        row_bytes = width * dtype.itemsize
        train_size = 0
        with (output / "train.tokens").open("wb") as data, \
                (output / "train.jsonl").open("w", encoding="utf-8") as metadata, \
                (output / "passages.jsonl").open(encoding="utf-8") as staged_metadata:
            for line in staged_metadata:
                raw = staged_train.read(row_bytes)
                tokens = np.frombuffer(raw, dtype=dtype).tolist()
                if any(
                    (tokens[i], tokens[i + 1]) in prefixes
                    and tuple(tokens[i:i + overlap_size]) in held_out
                    for i in range(width - overlap_size + 1)
                ):
                    stats["overlap_excluded"] += 1
                    continue
                digest = hashlib.sha256(raw).digest()
                if digest in train_hashes:
                    stats["duplicates_excluded"] += 1
                    continue
                train_hashes.add(digest)
                metadata.write(line)
                data.write(raw)
                train_size += 1
    (output / "passages.jsonl").unlink()

    manifest = {
        "inputs": [str(path) for path in args.inputs],
        "validation_input": str(args.validation) if args.validation else None,
        "test_input": str(args.test) if args.test else None,
        "tokenizer": str(args.tokenizer),
        "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        "seed": args.seed,
        "passage_tokens": width,
        "overlap_tokens": overlap_size,
        "train_shape": [train_size, width],
        "train_dtype": "<u4",
        "training_tokens": train_size * width,
        **stats,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Local JSONL or Parquet files.")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Local tokenizer.json used for training.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation", type=Path, help="Intact validation documents.")
    parser.add_argument("--test", type=Path, help="Intact test documents.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--passage-tokens", type=int, default=256)
    parser.add_argument("--overlap-tokens", type=int, default=32)
    parser.add_argument("--eval-passages", type=int, default=512, help="Candidate limit per held-out split.")
    args = parser.parse_args()
    args.inputs = sorted({path.resolve() for path in args.inputs})
    if bool(args.validation) != bool(args.test):
        parser.error("provide --validation and --test together")
    if args.validation:
        args.validation, args.test = args.validation.resolve(), args.test.resolve()
        if len({*args.inputs, args.validation, args.test}) != len(args.inputs) + 2:
            parser.error("training, validation, and test must use different files")
    if any(path.suffix not in {".jsonl", ".parquet"} for path in args.inputs):
        parser.error("inputs must be .jsonl or .parquet")
    if not 2 <= args.overlap_tokens <= args.passage_tokens:
        parser.error("--overlap-tokens must be between 2 and --passage-tokens")
    if args.seed < 0 or args.eval_passages < 1:
        parser.error("seed must be nonnegative and counts must be positive")
    if args.output_dir.exists():
        parser.error(f"output already exists: {args.output_dir}")

    try:
        import numpy as np
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir.parent) as staging:
            output = Path(staging) / "dataset"
            output.mkdir()
            result = build(args, tokenizer, np, output)
            output.rename(args.output_dir)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"Dataset build failed: {error}\n")

    print(f"Wrote {result['training_tokens']:,} training tokens to {args.output_dir}")


if __name__ == "__main__":
    main()
