"""End-to-end check of scripts/minhash_dedup.py on a synthetic corpus with known duplicates.

Run with `python tests/test_minhash_dedup.py` (or pytest). Needs numpy + tiktoken (gpt2
vocabulary downloaded or cached). Takes a few seconds.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(tmp):
    corpus = os.path.join(tmp, "corpus.jsonl")
    subprocess.run([sys.executable, os.path.join(REPO, "tests", "make_minhash_fixture.py"), corpus, "800"],
                   check=True)
    results = os.path.join(tmp, "results")
    subprocess.run([sys.executable, os.path.join(REPO, "scripts", "minhash_dedup.py"),
                    "--config", os.path.join(REPO, "configs", "dedup", "minhash.json"),
                    "--root", os.path.join(tmp, "root"), "--results-dir", results, "--run-id", "test",
                    "--input", corpus, "--text-field", "text", "--id-field", "id",
                    "--ngrams", "3", "5", "--thresholds", "0.5", "0.8", "0.95", "--workers", "2"],
                   check=True)
    return corpus, os.path.join(tmp, "root"), os.path.join(results, "test")


def test_minhash_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        corpus, root, results = run(tmp)
        meta = {}
        for line in open(corpus):
            r = json.loads(line)
            meta[r["id"]] = r
        n_exact = sum(r["kind"] == "exact" for r in meta.values())
        n_light = sum(r["kind"] == "light" for r in meta.values())

        removed_light = {}
        for n in (3, 5):
            for t in (0.5, 0.8, 0.95):
                name = f"minhash_n{n}_t{t:.2f}"
                stats = json.load(open(os.path.join(results, name, "stats.json")))
                removed = [json.loads(l) for l in open(os.path.join(root, "data", "removed", "minhash", "test",
                                                                     name + ".jsonl"))]
                kinds = [meta[r["doc_id"]]["kind"] for r in removed]
                # precision: every removed doc duplicates its kept representative's source
                assert all(meta[r["doc_id"]]["group"] == meta[r["kept_rep_id"]]["group"] for r in removed), name
                # recall on exact copies, and heavily edited docs are never removed
                assert kinds.count("exact") == n_exact, name
                assert "heavy" not in kinds and "orig" not in kinds, name
                removed_light[(n, t)] = kinds.count("light")
                # tokenized corpus matches the counts and has one EOT (gpt2: 50256) per kept doc
                toks = np.fromfile(os.path.join(root, "data", "minhash", "test", name, "train.bin"), dtype=np.uint16)
                assert len(toks) == stats["tokens_kept"], name
                assert int((toks == 50256).sum()) == stats["docs_kept"], name
                assert stats["docs_kept"] + stats["docs_removed"] == len(meta), name
        # lightly edited copies are caught at moderate thresholds and fewer are caught at stricter ones
        for n in (3, 5):
            assert removed_light[(n, 0.5)] == n_light
            assert removed_light[(n, 0.5)] >= removed_light[(n, 0.8)] >= removed_light[(n, 0.95)]
        assert os.path.exists(os.path.join(results, "summary.csv"))
        assert os.path.exists(os.path.join(results, "config_resolved.json"))


def test_load_corpus_ignores_bom():
    """Files written with a UTF-8 BOM (seen in the shared RedPajama samples) must load."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    from minhash_dedup import load_corpus

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "bom.jsonl")
        with open(path, "w", encoding="utf-8-sig") as f:  # writes the BOM at the file start
            f.write(json.dumps({"doc_id": "a", "text": "first doc"}) + "\n")
            f.write("﻿" + json.dumps({"doc_id": "b", "text": "second doc"}) + "\n")  # mid-file BOM
        texts, ids = load_corpus([path], "text", "doc_id")
        assert ids == ["a", "b"] and texts == ["first doc", "second doc"]


if __name__ == "__main__":
    test_load_corpus_ignores_bom()
    test_minhash_end_to_end()
    print("OK")
