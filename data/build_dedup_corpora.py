"""Build three document-level training corpora from one RedPajama JSONL file."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

SHINGLE_WORDS = 5
BANDS = 16
ROWS_PER_BAND = 4
SEED = 42
WORD = re.compile(r"\w+")


@lru_cache(maxsize=65_536)
def word_hash(word):
    return int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "little")


def shingles(text):
    words = WORD.findall(text.casefold())
    if len(words) < SHINGLE_WORDS:
        return np.array([], dtype=np.uint64)
    hashes = np.fromiter((word_hash(word) for word in words), dtype=np.uint64, count=len(words))
    width = len(hashes) - SHINGLE_WORDS + 1
    result = hashes[:width].copy()
    for offset in range(1, SHINGLE_WORDS):
        result *= np.uint64(0x9E3779B185EBCA87)
        result += hashes[offset:offset + width]
    return np.unique(result)


def minhash_bands(values, multipliers, offsets):
    signature = np.full(BANDS * ROWS_PER_BAND, np.iinfo(np.uint64).max, dtype=np.uint64)
    for start in range(0, len(values), 4096):
        block = values[start:start + 4096, None] * multipliers + offsets
        np.minimum(signature, block.min(axis=0), out=signature)
    for band, rows in enumerate(signature.reshape(BANDS, ROWS_PER_BAND)):
        yield band, rows.tobytes()


def build(source, output, threshold):
    rng = np.random.default_rng(SEED)
    size = BANDS * ROWS_PER_BAND
    multipliers = rng.bit_generator.random_raw(size) | np.uint64(1)
    offsets = rng.bit_generator.random_raw(size)
    buckets = defaultdict(list)
    seen_ids, seen_digests, seen_texts = set(), set(), set()
    total = exact_count = near_count = 0

    with (
        source.open("rb") as rows,
        source.open("rb") as lookup,
        (output / "exact_deduplicated.jsonl").open("wb") as exact,
        (output / "near_deduplicated.jsonl").open("wb") as near,
        (output / "exact_removed_documents.jsonl").open("w", encoding="utf-8") as exact_removed,
        (output / "near_removed_documents.jsonl").open("w", encoding="utf-8") as near_removed,
    ):
        @lru_cache(maxsize=512)
        def retained_shingles(position):
            lookup.seek(position)
            return shingles(json.loads(lookup.readline())["text"])

        while line := rows.readline():
            position = rows.tell() - len(line)
            total += 1
            row = json.loads(line)
            text = row["text"]
            meta = row.get("meta") or {}
            if isinstance(meta, str):
                meta = json.loads(meta) or {}
            doc_id = row.get("doc_id")
            digest = meta.get("digest")
            text_hash = hashlib.sha256(text.encode()).digest()
            duplicate = doc_id in seen_ids or digest in seen_digests or text_hash in seen_texts
            if doc_id:
                seen_ids.add(doc_id)
            if digest:
                seen_digests.add(digest)
            seen_texts.add(text_hash)
            if duplicate:
                removal = json.dumps({"doc_id": doc_id, "raw_row": total, "filter": "exact"}) + "\n"
                exact_removed.write(removal)
                near_removed.write(removal)
                continue

            exact.write(line)
            exact_count += 1
            values = shingles(text)
            bands = list(minhash_bands(values, multipliers, offsets)) if len(values) else []
            candidates = {candidate for band in bands for candidate in buckets[band]}
            for candidate in sorted(candidates):
                other = retained_shingles(candidate)
                if min(len(values), len(other)) < threshold * max(len(values), len(other)):
                    continue
                common = np.intersect1d(values, other, assume_unique=True).size
                if common >= threshold * (len(values) + len(other) - common):
                    near_removed.write(json.dumps({
                        "doc_id": doc_id,
                        "raw_row": total,
                        "filter": "near",
                    }) + "\n")
                    break
            else:
                near.write(line)
                near_count += 1
                for band in bands:
                    buckets[band].append(position)

    copyfile(source, output / "non_deduplicated.jsonl")
    manifest = {
        "source": str(source),
        "document_counts": {
            "non_deduplicated": total,
            "exact_deduplicated": exact_count,
            "near_deduplicated": near_count,
        },
        "exact_match_keys": ["doc_id", "meta.digest", "raw text SHA-256"],
        "near_match": {
            "method": "MinHash LSH with Jaccard verification on hashed word shingles",
            "shingle_words": SHINGLE_WORDS,
            "bands": BANDS,
            "rows_per_band": ROWS_PER_BAND,
            "seed": SEED,
            "jaccard_threshold": threshold,
            "representative": "first retained match in input order",
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Training JSONL with intact documents.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.8)
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")
    if args.output_dir.exists():
        parser.error(f"output already exists: {args.output_dir}")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temporary:
        staging = Path(temporary) / "corpora"
        staging.mkdir()
        manifest = build(args.source, staging, args.threshold)
        staging.rename(args.output_dir)
    print(json.dumps(manifest["document_counts"], indent=2))


if __name__ == "__main__":
    main()
