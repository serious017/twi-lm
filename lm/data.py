"""WikiText-103 (raw), GPT-2 BPE via tiktoken -> uint16 binary files.

Source: huggingface.co/datasets/Salesforce/wikitext, config wikitext-103-raw-v1
(Merity et al., 2016). SHA-256 of the parquet files goes to datasets/SOURCES.md.

    python -m lm.data        # writes datasets/wikitext103/{train,validation,test}.bin
"""
import glob
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parents[1] / "datasets" / "wikitext103"


def tokenize_split(split):
    import pyarrow.parquet as pq
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    files = sorted(glob.glob(str(DIR / f"{split}-*.parquet")))
    lines = []
    for f in files:
        lines += pq.read_table(f, columns=["text"]).column("text").to_pylist()
    # the text is kept as one continuous stream (like the standard word-level version). Articles
    # are separated by their " = Title = " headings, so the model still sees the boundaries
    text = "".join(lines)
    chunks = [text[i:i + 1_000_000] for i in range(0, len(text), 1_000_000)]
    ids = []
    for part in enc.encode_ordinary_batch(chunks, num_threads=8):
        ids.extend(part)
    arr = np.array(ids, dtype=np.uint16)
    arr.tofile(DIR / f"{split}.bin")
    return len(arr)


def load(split, data="wikitext103"):
    d = DIR if data == "wikitext103" else DIR.parent / data
    return np.memmap(d / f"{split}.bin", dtype=np.uint16, mode="r")


if __name__ == "__main__":
    for s in ("validation", "test", "train"):
        print(s, tokenize_split(s), "tokena", flush=True)
