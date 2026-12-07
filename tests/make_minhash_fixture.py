#!/usr/bin/env python3
"""Synthetic corpus with known duplicates, for checking minhash_dedup.py.

Writes N unique docs, plus for some of them an exact copy, a light edit (~1% of
words changed, Jaccard ~0.85-0.95 on 5-grams) and a heavy edit (~30% changed,
should NOT be caught at high thresholds). Each line has a "group" field naming
the source doc, so precision/recall can be checked afterwards.
"""
import json
import random
import sys

rng = random.Random(0)
VOCAB = [f"w{i}" for i in range(5000)]


def doc(n_words):
    return [rng.choice(VOCAB) for _ in range(n_words)]


def edit(words, frac):
    w = list(words)
    for i in rng.sample(range(len(w)), max(1, int(frac * len(w)))):
        w[i] = rng.choice(VOCAB)
    return w


out = sys.argv[1] if len(sys.argv) > 1 else "test_corpus.jsonl"
n_unique = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
with open(out, "w") as f:
    k = 0
    for g in range(n_unique):
        base = doc(rng.randint(150, 600))
        variants = [("orig", base)]
        if g % 4 == 0:
            variants.append(("exact", base))
        if g % 4 == 1:
            variants.append(("light", edit(base, 0.01)))
        if g % 4 == 2:
            variants.append(("heavy", edit(base, 0.30)))
        for kind, words in variants:
            f.write(json.dumps({"id": f"d{k}", "group": g, "kind": kind,
                                "text": " ".join(words).capitalize() + "."}) + "\n")
            k += 1
print(f"wrote {k} docs to {out}")
