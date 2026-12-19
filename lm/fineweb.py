"""FineWeb-Edu (sample/10BT) -> GPT-2 BPE tokens (uint16).

    python -m lm.fineweb            # download + tokenize (train from 000-004, val/test from 013)

Train: files 000..004 (~3.7B tokens). Validation and test both come from file 013, which shares no
documents with the training files. The first VAL_TOK tokens go to validation.bin, the next TEST_TOK
to test.bin. Documents are separated by <|endoftext|> (50256), as in GPT-2.
SHA-256 of every downloaded file is written to datasets/fineweb_edu/SOURCES.md.
"""
import hashlib
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "datasets" / "fineweb_edu"
REPO = "HuggingFaceFW/fineweb-edu"
TRAIN_FILES = [f"sample/10BT/{i:03d}_00000.parquet" for i in range(5)]
HOLD_FILE = "sample/10BT/013_00000.parquet"
VAL_TOK, TEST_TOK = 10_000_000, 10_000_000
EOT = 50256

_enc = None


def _tok(texts):
    global _enc
    if _enc is None:
        import tiktoken
        _enc = tiktoken.get_encoding("gpt2")
    out = []
    for t in texts:
        out.extend(_enc.encode_ordinary(t))
        out.append(EOT)
    return np.asarray(out, dtype=np.uint16)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def download(path):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(REPO, path, repo_type="dataset", local_dir=DIR / "raw"))


def _tok_group(args):
    """Worker: reads one row group of a parquet file on its own and tokenizes it (fully parallel)."""
    path, rg = args
    import pyarrow.parquet as pq_
    texts = pq_.ParquetFile(path).read_row_group(rg, columns=["text"]).column("text").to_pylist()
    return _tok(texts)


def tokenize_file(pq, out_f, pool, limit=None):
    import pyarrow.parquet as pq_
    ng = pq_.ParquetFile(pq).num_row_groups
    n = 0
    for k, arr in enumerate(pool.imap(_tok_group, [(str(pq), rg) for rg in range(ng)], chunksize=2)):
        if limit is not None and n + len(arr) > limit:
            arr = arr[: limit - n]
        out_f.write(arr.tobytes())
        n += len(arr)
        if limit is not None and n >= limit:
            return n
        if (k + 1) % 50 == 0:
            print(f"   {pq.name} grupa {k + 1}/{ng}: {n / 1e6:.0f} M tokena", flush=True)
    return n


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    files = [download(p) for p in TRAIN_FILES + [HOLD_FILE]]
    with open(DIR / "SOURCES.md", "w") as s:
        s.write(f"# FineWeb-Edu ({REPO}), sample/10BT\n\n| fajl | SHA-256 |\n|---|---|\n")
        for p in files:
            s.write(f"| {p.name} | {sha256(p)} |\n")
    with Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        # val/test come from a separate file (013)
        import pyarrow.parquet as pq_
        tmp = DIR / "hold.bin"
        if (DIR / "test.bin").exists() and (DIR / "validation.bin").exists():
            print("val/test već postoje", flush=True)
            tmp = None
        if tmp is not None:
          with open(tmp, "wb") as f:
            n = tokenize_file(files[-1], f, pool, limit=VAL_TOK + TEST_TOK)
          hold = np.fromfile(tmp, dtype=np.uint16)
          hold[:VAL_TOK].tofile(DIR / "validation.bin")
          hold[VAL_TOK:VAL_TOK + TEST_TOK].tofile(DIR / "test.bin")
          tmp.unlink()
          print(f"val {VAL_TOK:,}  test {min(TEST_TOK, n - VAL_TOK):,} tokena", flush=True)
        total = 0
        with open(DIR / "train.bin.part", "wb") as f:
            for p in files[:-1]:
                total += tokenize_file(p, f, pool)
                print(f"== {p.name} gotov, ukupno {total / 1e9:.2f} B tokena", flush=True)
        os.replace(DIR / "train.bin.part", DIR / "train.bin")
    print(f"GOTOVO: trening {total:,} tokena", flush=True)


if __name__ == "__main__":
    sys.exit(main())
