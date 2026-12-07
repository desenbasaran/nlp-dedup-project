"""Split RedPajama JSONL into first occurrences and exact text duplicates."""

import argparse
import hashlib
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

DEFAULT_TOKENIZER = Path(__file__).resolve().parent.parent / "gpt2-tokenizer.json"
BATCH_SIZE = 32
LOG_INTERVAL = 10_000


def percentage(removed, original):
    return 100 * removed / original if original else 0.0


def build(source, output, tokenizer, tokenizer_info):
    # Store one digest and token count per unique document, never the corpus text.
    seen = {}
    pending = {}
    kept_docs = removed_docs = removed_tokens = 0

    def count_pending():
        encodings = tokenizer.encode_batch(list(pending.values()), add_special_tokens=False)
        for digest, encoding in zip(pending, encodings):
            seen[digest] = len(encoding.ids)
        pending.clear()

    logging.info("Reading %s", source)
    with (
        source.open("rb") as rows,
        (output / "exact_deduplicated.jsonl").open("wb") as kept,
        (output / "exact_removed_documents.jsonl").open("wb") as removed,
    ):
        for line_number, line in enumerate(rows, start=1):
            if not line.strip():
                continue
            try:
                raw_text = json.loads(line)["text"]
                if not isinstance(raw_text, str):
                    raise ValueError("text must be a string")
                digest = hashlib.sha256(raw_text.encode("utf-8")).digest()
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f"{source}:{line_number}: invalid document: {error}") from error

            if digest in pending:
                count_pending()

            if digest in seen:
                removed.write(line)
                removed_docs += 1
                removed_tokens += seen[digest]
            else:
                kept.write(line)
                kept_docs += 1
                pending[digest] = raw_text
                if len(pending) == BATCH_SIZE:
                    count_pending()

            total = kept_docs + removed_docs
            if total % LOG_INTERVAL == 0:
                logging.info("Processed %s documents (%s duplicates)", f"{total:,}", f"{removed_docs:,}")

    if pending:
        count_pending()
    kept_tokens = sum(seen.values())
    original_docs = kept_docs + removed_docs
    original_tokens = kept_tokens + removed_tokens
    manifest = {
        "source": str(source),
        "exact_match_keys": ["raw text SHA-256 (UTF-8)"],
        **tokenizer_info,
        "document_counts": {
            "original": original_docs,
            "kept": kept_docs,
            "removed": removed_docs,
            "percent_removed": percentage(removed_docs, original_docs),
        },
        "token_counts": {
            "original": original_tokens,
            "remaining": kept_tokens,
            "removed": removed_tokens,
            "percent_removed": percentage(removed_tokens, original_tokens),
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Input JSONL with intact documents in source order.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to create for the results.")
    parser.add_argument(
        "--tokenizer", type=Path, default=DEFAULT_TOKENIZER,
        help="Training tokenizer.json (default: gpt2-tokenizer.json in the parent project).",
    )
    args = parser.parse_args()
    if args.output_dir.exists() or args.output_dir.is_symlink():
        parser.error(f"output already exists: {args.output_dir}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        from tokenizers import Tokenizer

        tokenizer_bytes = args.tokenizer.read_bytes()
        tokenizer = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        tokenizer_info = {
            "tokenizer": str(args.tokenizer),
            "tokenizer_sha256": hashlib.sha256(tokenizer_bytes).hexdigest(),
            "add_special_tokens": False,
        }
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir.parent) as temporary:
            staging = Path(temporary) / "corpus"
            staging.mkdir()
            manifest = build(args.source, staging, tokenizer, tokenizer_info)
            staging.rename(args.output_dir)
    except Exception as error:
        parser.exit(1, f"Exact deduplication failed: {error}\n")

    counts = manifest["document_counts"]
    logging.info(
        "Kept %s of %s documents and wrote %s duplicates to %s",
        f"{counts['kept']:,}", f"{counts['original']:,}", f"{counts['removed']:,}", args.output_dir,
    )


if __name__ == "__main__":
    main()
