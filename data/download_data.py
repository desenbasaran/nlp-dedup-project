"""Stream intact RedPajama V2 documents into train, validation, and test files."""

import argparse
import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

DATASET = "togethercomputer/RedPajama-Data-V2"
BUFFER_SIZE = 10_000
TRAIN_DOCUMENTS = 249_000


def stream(seed):
    from datasets import load_dataset

    dataset = load_dataset(DATASET, name="sample", split="train", streaming=True)
    for example in dataset.shuffle(seed=seed, buffer_size=BUFFER_SIZE):
        yield {
            "text": example["raw_content"],
            "doc_id": example.get("doc_id"),
            "meta": example.get("meta"),
            "quality_signals": example.get("quality_signals"),
        }


def metadata(row):
    meta = row.get("meta") or {}
    return json.loads(meta) if isinstance(meta, str) else meta


def stratum(meta):
    return meta.get("language") or "", meta.get("partition") or ""


def document_keys(row, meta):
    normalized = " ".join(row["text"].split())
    if not normalized:
        return set()
    keys = {("text", hashlib.sha256(normalized.encode()).digest())}
    for name, value in (
        ("doc_id", row.get("doc_id")),
        ("digest", meta.get("digest")),
        ("url", meta.get("url")),
    ):
        if value:
            keys.add((name, value))
    return keys


def index_train(path):
    counts = Counter()
    excluded = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            meta = metadata(row)
            counts[stratum(meta)] += 1
            excluded.update(document_keys(row, meta))
    return counts, excluded


def quotas(counts, size):
    total = sum(counts.values())
    allocated = {key: count * size // total for key, count in counts.items()}
    ranked = sorted(counts, key=lambda key: (-(counts[key] * size % total), key))
    for key in ranked[:size - sum(allocated.values())]:
        allocated[key] += 1
    return allocated


def write_row(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def extend_train(args):
    source = args.extend_from
    validation = args.output_dir / "validation.jsonl"
    test = args.output_dir / "test.jsonl"
    train = args.output_dir / f"sample_{args.sample}.jsonl"
    if train.exists():
        raise ValueError(f"Output already exists: {train}")

    held_out = set()
    for split in (validation, test):
        _, keys = index_train(split)
        held_out.update(keys)

    with TemporaryDirectory(dir=args.output_dir) as temporary:
        staging = Path(temporary) / train.name
        seen_ids = set()
        count = 0
        with source.open("rb") as existing, staging.open("wb") as output:
            for line in existing:
                row = json.loads(line)
                if row.get("doc_id"):
                    seen_ids.add(row["doc_id"])
                output.write(line if line.endswith(b"\n") else line + b"\n")
                count += 1
        if count >= args.sample:
            raise ValueError(f"{source} has {count:,} rows. Use a larger --sample.")

        print(f"Adding {args.sample - count:,} documents to {source}", flush=True)
        with staging.open("a", encoding="utf-8") as output:
            for row in stream(args.seed):
                doc_id = row.get("doc_id")
                if not doc_id or doc_id in seen_ids or not row["text"]:
                    continue
                keys = document_keys(row, metadata(row))
                if not keys or keys & held_out:
                    continue
                write_row(output, row)
                seen_ids.add(doc_id)
                count += 1
                if count == args.sample:
                    break
        if count != args.sample:
            raise ValueError(f"The stream ended after collecting {count:,} of {args.sample:,} documents.")
        train.hardlink_to(staging)

    return train, validation, test


def download_splits(args):
    output = args.output_dir
    train = output / f"sample_{args.sample}.jsonl"
    validation, test = output / "validation.jsonl", output / "test.jsonl"
    if validation.exists() or test.exists():
        raise ValueError("validation.jsonl or test.jsonl already exists. Choose a fresh output directory.")

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary)
        train_input = train
        if not train.is_file():
            train_input = staging / train.name
            print(f"Downloading {args.sample:,} training documents", flush=True)
            with train_input.open("w", encoding="utf-8") as handle:
                count = 0
                for row in stream(args.seed):
                    if not row["text"] or not row["text"].strip():
                        continue
                    write_row(handle, row)
                    count += 1
                    if count == args.sample:
                        break
            if count != args.sample:
                raise ValueError(f"Found only {count:,} training documents.")

        counts, excluded = index_train(train_input)
        if sum(counts.values()) != args.sample:
            raise ValueError(f"{train} has {sum(counts.values()):,} rows; expected {args.sample:,}.")
        sizes = {"validation": args.validation_size, "test": args.test_size}
        remaining = {name: quotas(counts, size) for name, size in sizes.items()}
        pending = sizes.copy()
        print(f"Sampling {args.validation_size:,} validation and {args.test_size:,} test documents",
              flush=True)
        with ExitStack() as stack:
            handles = {
                split: stack.enter_context((staging / f"{split}.jsonl").open("w", encoding="utf-8"))
                for split in sizes
            }
            for row in stream(args.seed + 1):
                if not row["text"]:
                    continue
                meta = metadata(row)
                key = stratum(meta)
                choices = [name for name in sizes if remaining[name].get(key, 0)]
                if not choices:
                    continue
                keys = document_keys(row, meta)
                if not keys or keys & excluded:
                    continue
                split = max(choices, key=lambda name: remaining[name][key] / sizes[name])
                write_row(handles[split], row)
                excluded.update(keys)
                remaining[split][key] -= 1
                pending[split] -= 1
                if not any(pending.values()):
                    break
        if any(pending.values()):
            raise ValueError(f"The stream ended before filling these split quotas: {pending}.")

        if train_input != train:
            train_input.replace(train)
        for path in (validation, test):
            (staging / path.name).replace(path)

    return train, validation, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("redpajama-sample"))
    parser.add_argument("--sample", type=int, default=TRAIN_DOCUMENTS, help="Total training document count.")
    parser.add_argument("--extend-from", type=Path, help="Existing training JSONL to extend using the current validation and test splits.")
    parser.add_argument("--validation-size", type=int, default=5_000)
    parser.add_argument("--test-size", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.sample, args.validation_size, args.test_size) < 1 or args.seed < 0:
        parser.error("Split sizes must be positive and the seed must be nonnegative.")
    try:
        paths = extend_train(args) if args.extend_from else download_splits(args)
        for path in paths:
            print(path)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"Download failed: {error}\n")


if __name__ == "__main__":
    main()
