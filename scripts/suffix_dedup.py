"""Run Lee et al.'s ExactSubstr on intact JSONL documents with GPT-2 tokens."""

import argparse
import hashlib
import json
import struct
import subprocess
from bisect import bisect_right
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory


def pack_documents(source, limit, tokenizer, packed):
    documents, boundaries = [], [0]
    with source.open(encoding="utf-8-sig") as rows, packed.open("wb") as binary:
        for row_number, line in enumerate(islice(rows, limit), 1):
            row = json.loads(line)
            tokens = tokenizer.encode(row["text"], add_special_tokens=False).ids
            if tokens:
                documents.append((row_number, row["doc_id"]))
                binary.write(struct.pack(f"<{len(tokens)}H", *tokens))
                boundaries.append(boundaries[-1] + len(tokens))
    if not documents:
        raise ValueError("The selected documents contain no tokens")
    return documents, boundaries


def matched_starts(cache, packed, width, minimum, boundaries):
    """Mark a token window when a second in-document occurrence exists."""
    entries = list(cache.glob(f"dups_{packed.name}_*"))
    if len(entries) != 1:
        raise ValueError(f"Expected one duplicate cache file, found {len(entries)}")
    offsets = entries[0]
    counts = offsets.with_name(offsets.name.replace("dups_", "sizes_", 1))
    token_count = boundaries[-1]
    marked = bytearray(token_count)
    with counts.open("rb") as groups, offsets.open("rb") as positions:
        for count_bytes in iter(lambda: groups.read(width), b""):
            if len(count_bytes) != width:
                raise ValueError("Truncated duplicate group size")
            count = int.from_bytes(count_bytes, "little")
            first = None
            for _ in range(count):
                position = positions.read(width)
                if len(position) != width:
                    raise ValueError("Truncated duplicate position")
                offset = int.from_bytes(position, "little")
                if offset >= 2 * token_count:
                    raise ValueError("Duplicate position is past the end of the corpus")
                if offset % 2:
                    continue
                start = offset // 2
                document_end = boundaries[bisect_right(boundaries, start)]
                if start + minimum > document_end:
                    continue
                if first is None:
                    first = start
                elif start != first:
                    marked[first] = 1
                    marked[start] = 1
        if positions.read(1):
            raise ValueError("Duplicate cache has unused positions")
    return marked


def merged_spans(marked, left, right, minimum):
    first = marked.find(b"\x01", left, right)
    if first < 0:
        return
    end = first + minimum
    start = marked.find(b"\x01", first + 1, right)
    while start >= 0:
        if start > end:
            yield first - left, end - left
            first = start
        end = start + minimum
        start = marked.find(b"\x01", start + 1, right)
    yield first - left, end - left


def write_variant(destination, packed, documents, boundaries, marked, manifest):
    destination.mkdir()
    before = boundaries[-1]
    after = kept = removed_spans = edited = 0
    with (
        packed.open("rb") as binary,
        (destination / "corpus.jsonl").open("w", encoding="utf-8") as corpus,
        (destination / "removed_spans.jsonl").open("w", encoding="utf-8") as removed,
    ):
        for index, (row, doc_id) in enumerate(documents):
            left, right = boundaries[index], boundaries[index + 1]
            length = right - left
            tokens = struct.unpack(f"<{length}H", binary.read(2 * length))
            surviving = []
            previous_end = 0
            for start, end in merged_spans(marked, left, right, manifest["minimum_tokens"]):
                surviving.extend(tokens[previous_end:start])
                removed.write(json.dumps({"doc_id": doc_id, "row": row,
                                          "start_token": start, "end_token": end}) + "\n")
                previous_end = end
                removed_spans += 1
            edited += previous_end > 0
            surviving.extend(tokens[previous_end:])
            if surviving:
                kept += 1
                after += len(surviving)
                corpus.write(json.dumps({"doc_id": doc_id, "row": row, "tokens": surviving}) + "\n")
    manifest.update(documents_before=len(documents), documents_after=kept,
                    documents_edited=edited, tokens_before=before, tokens_after=after,
                    tokens_removed=before - after, removed_spans=removed_spans)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest), flush=True)


def build_suffix_index(binary, packed, compact):
    table = packed.with_name(f"{packed.name}.table.bin")
    size = packed.stat().st_size
    if compact:
        from pydivsufsort import divsufsort

        if size >= 2**31:
            raise ValueError("The compact 32-bit suffix index supports pack files below 2 GiB")
        suffixes = divsufsort(packed.read_bytes())
        suffixes.astype("<i4", copy=False).tofile(table)
    else:
        subprocess.run([binary, "make", "--data-file", packed.name], cwd=packed.parent, check=True)
    width, remainder = divmod(table.stat().st_size, size)
    if remainder or not width:
        raise ValueError("Unexpected suffix table size")
    return width


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Intact JSONL with doc_id and text fields")
    parser.add_argument("--tokenizer", required=True, type=Path, help="Shared GPT-2 tokenizer.json")
    parser.add_argument("--tool", required=True, type=Path, help="Compiled dedup_dataset binary")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", required=True, type=int, help="Maximum number of input rows")
    parser.add_argument("--compact-index", action="store_true",
                        help="Build the same suffix order with a compact 32-bit index")
    parser.add_argument("--minimum-tokens", required=True, type=int, nargs="+")
    args = parser.parse_args()
    if min(args.limit, *args.minimum_tokens) < 1:
        parser.error("the row limit and token thresholds must be positive")
    if args.output_dir.exists():
        parser.error(f"output already exists: {args.output_dir}")

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    binary = args.tool.resolve(strict=True)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temporary:
        work = Path(temporary).resolve()
        packed = work / "tokens.bin"
        documents, boundaries = pack_documents(args.source, args.limit, tokenizer, packed)
        print(f"Building suffix index for {boundaries[-1]:,} tokens", flush=True)
        width = build_suffix_index(binary, packed, args.compact_index)
        output = work / "results"
        output.mkdir()
        for minimum in dict.fromkeys(args.minimum_tokens):
            cache = work / f"cache-{minimum}"
            subprocess.run([binary, "self-similar", "--data-file", packed.name,
                            "--cache-dir", cache.name, "--length-threshold", str(2 * minimum),
                            "--num-threads", "1"], cwd=work, check=True)
            marked = matched_starts(cache, packed, width, minimum, boundaries)
            write_variant(output / f"minimum-{minimum}", packed, documents, boundaries, marked, {
                "source": str(args.source.resolve()),
                "row_limit": args.limit,
                "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
                "minimum_tokens": minimum,
                "suffix_index_builder": "libdivsufsort" if args.compact_index else "lee_exactsubstr",
                "removal_policy": "all occurrences of repeated in-document token windows",
            })
            del marked
        output.rename(args.output_dir.resolve())


if __name__ == "__main__":
    main()
