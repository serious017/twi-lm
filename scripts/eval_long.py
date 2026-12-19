"""Perplexity of saved models on long windows (16k, 32k), no training.
The model code is imported from --root so the architecture matches what was trained (point it at
the FoX tree for FoX). Windows don't overlap and the test split (fineweb_edu) is the same as in
lm.train. 8192 is there as a sanity check against the training log.

    python -I eval_long.py --root . --ckpt X.pt --pos twi --d 768 --layers 12 \
        --heads 12 --qk_dc 30 --L 8192 16384 32768 --out results_long32k/results.jsonl
"""
import argparse, json, math, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--pos", required=True)
ap.add_argument("--name", default=""); ap.add_argument("--d", type=int, default=384); ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--heads", type=int, default=6); ap.add_argument("--d_state", type=int, default=128)
ap.add_argument("--ctx", type=int, default=512); ap.add_argument("--align", type=int, default=32)
ap.add_argument("--qk_dc", type=int, default=0); ap.add_argument("--L", type=int, nargs="+", default=[16384, 32768])
ap.add_argument("--tokens", type=int, default=1000000); ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, a.root)
import torch
import lm.model as M
from lm.data import load
import numpy as np


@torch.no_grad()
def evaluate2(model, data, L, dev, max_tokens):
    """Like lm.train.evaluate, but one pass gives the mean over all tokens and over the last 512."""
    n = min((len(data) - 1) // L, max(1, max_tokens // L))
    tot = cnt = tl = cl = 0.0
    for s in range(n):
        seg = torch.from_numpy(data[s * L:s * L + L + 1].astype(np.int64)).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(seg[None, :-1], seg[None, 1:]).float()
        tot += loss.sum().item(); cnt += loss.numel()
        tl += loss[-512:].sum().item(); cl += 512
    return tot / cnt, tl / cl
M.USE_FAST = a.pos == "twi"
M.QK_DC = a.qk_dc or None
dev = torch.device("cuda")
m = M.build(a.pos, d=a.d, n_layer=a.layers, n_head=a.heads, d_state=a.d_state, ctx=a.ctx, align=a.align or None)
sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)
sd = sd.get("model", sd)
m.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd.items()})
m.to(dev).eval()
test = load("test", "fineweb_edu")
for L in a.L:
    t0 = time.time()
    try:
        lo, ll = evaluate2(m, test, L, dev, a.tokens)
        ppl, last = math.exp(lo), math.exp(ll)
    except torch.cuda.OutOfMemoryError:
        ppl = last = float("nan")
        torch.cuda.empty_cache()
    r = dict(name=a.name or a.pos, pos=a.pos, ckpt=a.ckpt, L=L, test_ppl=round(ppl, 3), last512=round(last, 3),
             tokens=a.tokens, sec=round(time.time() - t0))
    print(json.dumps(r), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(r) + "\n")
