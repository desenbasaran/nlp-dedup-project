#!/usr/bin/env python3
"""Identify near-duplicate documents with MinHash and LSH (Person 2).

Pipeline
  1. Read the shared base corpus (JSONL / JSONL.gz, one document per line).
  2. Tokenize every document once with the team tokenizer (cached).
  3. For each shingle size n: normalize text, build word n-gram shingles and
     compute a MinHash signature per document (cached per n).
  4. For each Jaccard threshold t: choose LSH (bands, rows) for t, find candidate
     pairs sharing a band bucket, verify them with the signature-estimated
     Jaccard >= t, cluster with union-find, keep the earliest document of each
     cluster and remove the rest.

Outputs for run <run_id> and setting minhash_n{n}_t{t}:
  $NLP_DEDUP_ROOT/data/minhash/<run_id>/<setting>/train.bin   kept tokens, EOT after each doc
  $NLP_DEDUP_ROOT/data/removed/minhash/<run_id>/<setting>.jsonl  removed-doc records (no text)
  $NLP_DEDUP_ROOT/data/interim/minhash/<run_id>/               tokenization + signature cache
  results/minhash/<run_id>/<setting>/stats.json                counts, LSH params, manifest
  results/minhash/<run_id>/summary.csv, config_resolved.json

Example:
  python scripts/minhash_dedup.py --config configs/dedup/minhash.json --run-id pilot-01
See docs/minhash.md for details.
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from multiprocessing import Pool

import numpy as np

MERSENNE_P = np.uint64((1 << 61) - 1)
MASK32 = np.uint64(0xFFFFFFFF)
SHINGLE_BASE = np.uint64(0x9E3779B97F4A7C15)  # odd 64-bit constant for rolling hash


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- I/O
def open_text(path: str):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def load_corpus(paths, text_field, id_field, max_docs=None):
    texts, ids = [], []
    for path in paths:
        with open_text(path) as f:
            for lineno, line in enumerate(f, 1):
                # A UTF-8 byte-order mark (U+FEFF) can start a file, or a line if files were
                # concatenated; json.loads rejects it, so drop it.
                line = line.lstrip("﻿")
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    raise SystemExit(f"{path}:{lineno}: invalid JSON ({e.msg} at column {e.colno})")
                text = rec.get(text_field)
                if text is None:
                    raise KeyError(f"{path}: record has no field '{text_field}' (keys: {list(rec)})")
                doc_id = rec.get(id_field) if id_field else None
                if doc_id is None:
                    doc_id = f"{os.path.basename(path)}:{len(texts)}"
                texts.append(text)
                ids.append(str(doc_id))
                if max_docs and len(texts) >= max_docs:
                    return texts, ids
    return texts, ids


# ---------------------------------------------------------------- tokenization
_TOK = None


def _get_tokenizer(name):
    global _TOK
    if _TOK is None:
        if name.startswith("hf:"):
            from transformers import AutoTokenizer
            hf = AutoTokenizer.from_pretrained(name[3:])
            eot = hf.eos_token_id
            _TOK = (lambda s: hf.encode(s, add_special_tokens=False), eot, len(hf))
        else:
            import tiktoken
            enc = tiktoken.get_encoding(name)
            _TOK = (lambda s: enc.encode_ordinary(s), enc.eot_token, enc.n_vocab)
    return _TOK


def _tok_worker(args):
    name, texts = args
    encode, eot, _ = _get_tokenizer(name)
    return [encode(t) + [eot] for t in texts]


def tokenize_all(texts, tokenizer, workers, cache_dir):
    """Tokenize every doc once. Returns (memmap of all tokens, offsets[n_docs+1])."""
    tok_path = os.path.join(cache_dir, "all_tokens.bin")
    off_path = os.path.join(cache_dir, "all_offsets.npy")
    meta_path = os.path.join(cache_dir, "tokenizer.json")
    if os.path.exists(off_path) and os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        if meta["tokenizer"] == tokenizer and meta["n_docs"] == len(texts):
            log(f"tokenization: using cache ({meta['n_tokens']:,} tokens)")
            offsets = np.load(off_path)
            return np.memmap(tok_path, dtype=meta["dtype"], mode="r"), offsets, meta["dtype"]

    _, _, vocab = _get_tokenizer(tokenizer)
    dtype = "uint16" if vocab <= 65536 else "uint32"
    chunks = [(tokenizer, texts[i:i + 1000]) for i in range(0, len(texts), 1000)]
    lengths = np.zeros(len(texts), dtype=np.int64)
    log(f"tokenization: {len(texts):,} docs with '{tokenizer}' on {workers} workers")
    with open(tok_path, "wb") as fout, Pool(workers) as pool:
        i = 0
        for batch in pool.imap(_tok_worker, chunks):
            for toks in batch:
                lengths[i] = len(toks)
                fout.write(np.asarray(toks, dtype=dtype).tobytes())
                i += 1
    offsets = np.zeros(len(texts) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    np.save(off_path, offsets)
    json.dump({"tokenizer": tokenizer, "n_docs": len(texts), "n_tokens": int(offsets[-1]),
               "dtype": dtype}, open(meta_path, "w"))
    log(f"tokenization: {offsets[-1]:,} tokens (incl. one EOT per doc)")
    return np.memmap(tok_path, dtype=dtype, mode="r"), offsets, dtype


# ---------------------------------------------------------------- shingling
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS = re.compile(r"\s+")


def normalize(text: str) -> list[str]:
    """NFKC, lowercase, drop punctuation, split on whitespace."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip().split(" ") if text.strip() else []


_WORD_CACHE: dict[str, int] = {}


def word_hash(w: str) -> int:
    h = _WORD_CACHE.get(w)
    if h is None:
        h = int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=8).digest(), "little")
        if len(_WORD_CACHE) < 2_000_000:
            _WORD_CACHE[w] = h
    return h


def shingle_hashes(words: list[str], n: int) -> np.ndarray:
    """Unique 32-bit hashes of the word n-grams of one document."""
    if not words:
        return np.zeros(1, dtype=np.uint64)  # empty doc -> single dummy shingle
    wh = np.fromiter((word_hash(w) for w in words), dtype=np.uint64, count=len(words))
    if len(wh) < n:  # short doc: the whole doc is one shingle
        n = len(wh)
    m = len(wh) - n + 1
    h = np.zeros(m, dtype=np.uint64)
    mult = np.uint64(1)
    with np.errstate(over="ignore"):  # uint64 wraparound is intended
        for j in range(n):
            h = h + wh[j:j + m] * mult
            mult = mult * SHINGLE_BASE
        h = (h ^ (h >> np.uint64(32))) & MASK32
    return np.unique(h)


# ---------------------------------------------------------------- MinHash
_PERM = None


def _init_perm(num_perm, seed):
    global _PERM
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 1 << 32, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, 1 << 32, size=num_perm, dtype=np.uint64)
    _PERM = (a[:, None], b[:, None])


def minhash(shingles: np.ndarray, chunk=8192) -> np.ndarray:
    """h_i(x) = ((a_i x + b_i) mod (2^61-1)) & 0xFFFFFFFF; signature = min over shingles."""
    a, b = _PERM
    sig = np.full(a.shape[0], np.uint64(0xFFFFFFFF), dtype=np.uint64)
    for s in range(0, len(shingles), chunk):  # chunk long docs to bound memory
        x = shingles[s:s + chunk][None, :]
        hv = ((a * x + b) % MERSENNE_P) & MASK32  # a,x,b < 2^32 -> no uint64 overflow
        np.minimum(sig, hv.min(axis=1), out=sig)
    return sig.astype(np.uint32)


def _sig_worker(args):
    texts, n = args
    return np.stack([minhash(shingle_hashes(normalize(t), n)) for t in texts])


def compute_signatures(texts, n, num_perm, seed, workers, cache_dir):
    path = os.path.join(cache_dir, f"sig_n{n}_p{num_perm}_s{seed}.npy")
    if os.path.exists(path):
        sig = np.load(path)
        if sig.shape[0] == len(texts):
            log(f"signatures n={n}: using cache")
            return sig
    log(f"signatures n={n}: {len(texts):,} docs, {num_perm} perms, {workers} workers")
    chunks = [(texts[i:i + 500], n) for i in range(0, len(texts), 500)]
    with Pool(workers, initializer=_init_perm, initargs=(num_perm, seed)) as pool:
        sig = np.concatenate(list(pool.imap(_sig_worker, chunks)), axis=0)
    np.save(path, sig)
    return sig


# ---------------------------------------------------------------- LSH
def _integrate(f, lo, hi, steps=200):
    xs = np.linspace(lo, hi, steps)
    return float(np.trapezoid(f(xs), xs)) if hasattr(np, "trapezoid") else float(np.trapz(f(xs), xs))


def optimal_bands_rows(threshold, num_perm, fp_weight=0.5, fn_weight=0.5):
    """Choose (b, r), b*r <= num_perm, minimizing weighted FP + FN area of the S-curve."""
    best, best_err = None, float("inf")
    for b in range(1, num_perm + 1):
        for r in range(1, num_perm // b + 1):
            fp = _integrate(lambda s: 1 - (1 - s ** r) ** b, 0.0, threshold)
            fn = _integrate(lambda s: (1 - s ** r) ** b, threshold, 1.0)
            err = fp_weight * fp + fn_weight * fn
            if err < best_err:
                best, best_err = (b, r), err
    return best


class UnionFind:
    def __init__(self, n):
        self.parent = np.arange(n, dtype=np.int64)

    def find(self, x):
        p = self.parent
        root = x
        while p[root] != root:
            root = p[root]
        while p[x] != root:
            p[x], x = root, p[x]
        return root

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx != ry:  # smaller index is the root -> earliest doc is the representative
            if rx < ry:
                self.parent[ry] = rx
            else:
                self.parent[rx] = ry


def lsh_dedup(sig, threshold, bands, rows, verify=True, max_pairwise=50, seed=0):
    """Return (representative[i], est_jaccard_to_rep[i], n_candidate_pairs)."""
    n_docs = sig.shape[0]
    uf = UnionFind(n_docs)
    rng = np.random.default_rng(seed + 12345)
    n_cand = 0

    def similar(i, j):
        return (not verify) or np.mean(sig[i] == sig[j]) >= threshold

    for band in range(bands):
        sub = sig[:, band * rows:(band + 1) * rows].astype(np.uint64)
        mult = rng.integers(1, 1 << 63, size=rows, dtype=np.uint64) | np.uint64(1)
        with np.errstate(over="ignore"):
            keys = (sub * mult).sum(axis=1)
        order = np.argsort(keys, kind="stable")
        sk = keys[order]
        starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])
        ends = np.r_[starts[1:], len(sk)]
        for s, e in zip(starts, ends):
            if e - s < 2:
                continue
            members = np.sort(order[s:e])
            if len(members) <= max_pairwise:  # all pairs in small buckets
                for x in range(len(members)):
                    for y in range(x + 1, len(members)):
                        n_cand += 1
                        if similar(members[x], members[y]):
                            uf.union(members[x], members[y])
            else:  # huge bucket (boilerplate): compare everyone to the earliest member
                anchor = members[0]
                for m in members[1:]:
                    n_cand += 1
                    if similar(anchor, m):
                        uf.union(anchor, m)

    rep = np.array([uf.find(i) for i in range(n_docs)], dtype=np.int64)
    est = (sig == sig[rep]).mean(axis=1)
    return rep, est, n_cand


# ---------------------------------------------------------------- outputs
# ---------------------------------------------------------------- outputs
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_file(path, bufsize=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def git_revision():
    try:
        rev = subprocess.check_output(["git", "-C", REPO_ROOT, "rev-parse", "HEAD"],
                                      stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(["git", "-C", REPO_ROOT, "status", "--porcelain", "--", "scripts", "configs"],
                                        stderr=subprocess.DEVNULL, text=True).strip() != ""
        return {"commit": rev, "uncommitted_changes": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "uncommitted_changes": None}


def write_setting(data_dir, removed_path, tokens, offsets, dtype, keep, rep, est, ids):
    """Write train.bin and the removed-doc records; return counts and checksums."""
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(os.path.dirname(removed_path), exist_ok=True)
    bin_path = os.path.join(data_dir, "train.bin")
    kept_tokens = 0
    if tokens is not None:
        with open(bin_path + ".tmp", "wb") as f:
            for i in np.flatnonzero(keep):
                seg = tokens[offsets[i]:offsets[i + 1]]
                f.write(np.asarray(seg, dtype=dtype).tobytes())
                kept_tokens += len(seg)
        os.replace(bin_path + ".tmp", bin_path)  # never leave a half-written corpus behind

    cluster_size = np.bincount(rep, minlength=len(rep))
    with open(removed_path, "w") as f:
        for i in np.flatnonzero(~keep):
            f.write(json.dumps({
                "doc_index": int(i), "doc_id": ids[i],
                "kept_rep_index": int(rep[i]), "kept_rep_id": ids[rep[i]],
                "est_jaccard_to_rep": round(float(est[i]), 4),
                "cluster_size": int(cluster_size[rep[i]]),
                "n_tokens": int(offsets[i + 1] - offsets[i]) if offsets is not None else None,
            }) + "\n")

    tokens_in = int(offsets[-1]) if offsets is not None else None
    return {
        "docs_in": int(len(keep)), "docs_kept": int(keep.sum()), "docs_removed": int((~keep).sum()),
        "frac_docs_removed": float((~keep).mean()),
        "tokens_in": tokens_in,
        "tokens_kept": int(kept_tokens) if tokens is not None else None,
        "frac_tokens_removed": float(1 - kept_tokens / max(1, tokens_in)) if tokens is not None else None,
        "n_dup_clusters": int((cluster_size > 1).sum()),
        "largest_cluster": int(cluster_size.max()),
        "token_dtype": dtype,
        "eot_appended_per_doc": tokens is not None,
        "train_bin": bin_path if tokens is not None else None,
        "train_bin_sha256": sha256_file(bin_path) if tokens is not None else None,
        "removed_records": removed_path,
        "removed_records_sha256": sha256_file(removed_path),
    }


# ---------------------------------------------------------------- config
DEFAULTS = {
    "input": None,            # list of paths/globs; relative paths are under NLP_DEDUP_ROOT
    "text_field": None,
    "id_field": None,
    "tokenizer": None,
    "ngrams": None,
    "thresholds": None,
    "num_perm": 128,
    "verify": True,
    "max_pairwise": 50,
    "seed": 0,
}
REQUIRED = ["input", "text_field", "tokenizer", "ngrams", "thresholds"]


def read_dotenv(path):
    env = {}
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def resolve_root(cli_root):
    root = cli_root or os.environ.get("NLP_DEDUP_ROOT") or read_dotenv(os.path.join(REPO_ROOT, ".env")).get("NLP_DEDUP_ROOT")
    if not root:
        raise SystemExit("Set NLP_DEDUP_ROOT (environment or .env, see .env.example) or pass --root.")
    return os.path.abspath(os.path.expanduser(root))


def resolve_inputs(patterns, root):
    paths = []
    for p in patterns:
        p = os.path.expanduser(p)
        if not os.path.isabs(p):
            p = os.path.join(root, p)
        matches = sorted(glob.glob(p))
        if not matches:
            raise SystemExit(f"Input not found: {p}")
        paths.extend(matches)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="JSON config (configs/dedup/minhash.json); CLI flags override it")
    ap.add_argument("--run-id", help="unique run id (default: minhash-<timestamp>); reuse one to resume")
    ap.add_argument("--root", help="shared storage root (default: $NLP_DEDUP_ROOT or .env)")
    ap.add_argument("--results-dir", default=os.path.join(REPO_ROOT, "results", "minhash"),
                    help="where small per-run results go (default: results/minhash in the repo)")
    ap.add_argument("--input", nargs="+", help="JSONL/JSONL.gz paths or globs")
    ap.add_argument("--text-field", help="JSON field with document text")
    ap.add_argument("--id-field", help="JSON field with a doc id (falls back to file:line)")
    ap.add_argument("--tokenizer", help="tiktoken encoding (e.g. gpt2) or hf:<model>")
    ap.add_argument("--ngrams", type=int, nargs="+", help="shingle sizes (words) to sweep")
    ap.add_argument("--thresholds", type=float, nargs="+", help="Jaccard thresholds to sweep")
    ap.add_argument("--num-perm", type=int, help="MinHash permutations")
    ap.add_argument("--no-verify", action="store_true", help="skip verifying LSH candidates (pure LSH)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-docs", type=int, help="only read the first N docs (pilot/debugging)")
    ap.add_argument("--workers", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, (os.cpu_count() or 2) - 1))))
    ap.add_argument("--skip-tokenize", action="store_true", help="only write removed records and stats")
    ap.add_argument("--overwrite", action="store_true", help="redo settings that already finished in this run")
    args = ap.parse_args()

    cfg = dict(DEFAULTS)
    if args.config:
        cfg.update({k: v for k, v in json.load(open(args.config)).items() if not k.startswith("_")})
    for key in ["input", "text_field", "id_field", "tokenizer", "ngrams", "thresholds", "num_perm", "seed"]:
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val
    if args.no_verify:
        cfg["verify"] = False
    missing = [k for k in REQUIRED if cfg.get(k) in (None, [])]
    if missing:
        raise SystemExit(f"Unresolved settings (null in config and not given on the command line): {missing}")

    root = resolve_root(args.root)
    inputs = resolve_inputs(cfg["input"], root)
    run_id = args.run_id or time.strftime("minhash-%Y%m%d-%H%M%S")
    data_root = os.path.join(root, "data", "minhash", run_id)
    removed_root = os.path.join(root, "data", "removed", "minhash", run_id)
    cache = os.path.join(root, "data", "interim", "minhash", run_id)
    results = os.path.join(args.results_dir, run_id)
    for d in (cache, results):
        os.makedirs(d, exist_ok=True)

    t0 = time.time()
    log(f"run {run_id}: {len(inputs)} input file(s), root {root}")
    texts, ids = load_corpus(inputs, cfg["text_field"], cfg["id_field"], args.max_docs)
    log(f"loaded {len(texts):,} documents")

    resolved = {
        "run_id": run_id, "condition": "minhash", "config": cfg, "config_file": args.config,
        "max_docs": args.max_docs, "storage_root": root,
        "inputs": [{"path": p, "bytes": os.path.getsize(p), "sha256": sha256_file(p)} for p in inputs],
        "docs_loaded": len(texts), "code": git_revision(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    json.dump(resolved, open(os.path.join(results, "config_resolved.json"), "w"), indent=2)

    if args.skip_tokenize:
        tokens, offsets, dtype = None, None, None
    else:
        tokens, offsets, dtype = tokenize_all(texts, cfg["tokenizer"], args.workers, cache)

    rows_out = []
    for n in cfg["ngrams"]:
        sig = None
        for t in cfg["thresholds"]:
            name = f"minhash_n{n}_t{t:.2f}"
            stats_path = os.path.join(results, name, "stats.json")
            if os.path.exists(stats_path) and not args.overwrite:
                log(f"{name}: already done in this run, skipping (use --overwrite to redo)")
                rows_out.append(json.load(open(stats_path)))
                continue
            if sig is None:
                sig = compute_signatures(texts, n, cfg["num_perm"], cfg["seed"], args.workers, cache)
            b, r = optimal_bands_rows(t, cfg["num_perm"])
            ts = time.time()
            rep, est, n_cand = lsh_dedup(sig, t, b, r, verify=cfg["verify"],
                                         max_pairwise=cfg["max_pairwise"], seed=cfg["seed"])
            keep = rep == np.arange(len(rep))
            stats = {"run_id": run_id, "setting": name, "shingle_n": n, "threshold": t,
                     "num_perm": cfg["num_perm"], "bands": b, "rows": r, "verified": cfg["verify"],
                     "candidate_pairs": int(n_cand), "tokenizer": cfg["tokenizer"], "seed": cfg["seed"],
                     "parent_inputs": [i["sha256"] for i in resolved["inputs"]], "code": resolved["code"]}
            stats.update(write_setting(os.path.join(data_root, name), os.path.join(removed_root, name + ".jsonl"),
                                       tokens, offsets, dtype, keep, rep, est, ids))
            os.makedirs(os.path.dirname(stats_path), exist_ok=True)
            json.dump(stats, open(stats_path, "w"), indent=2)
            tok_msg = f", {100 * stats['frac_tokens_removed']:.2f}% tokens" if tokens is not None else ""
            log(f"{name}: b={b} r={r}  removed {stats['docs_removed']:,}/{stats['docs_in']:,} docs "
                f"({100 * stats['frac_docs_removed']:.2f}%){tok_msg}  [{time.time() - ts:.1f}s]")
            rows_out.append(stats)

    cols = ["setting", "shingle_n", "threshold", "bands", "rows", "candidate_pairs", "docs_in",
            "docs_removed", "frac_docs_removed", "tokens_in", "tokens_kept", "frac_tokens_removed",
            "n_dup_clusters", "largest_cluster"]
    summary_path = os.path.join(results, "summary.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows_out)
    log(f"done in {time.time() - t0:.1f}s -> {summary_path}")


if __name__ == "__main__":
    sys.exit(main())
