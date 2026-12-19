"""Extra metrics for a saved model: zero-shot tasks and passkey retrieval.

    python -m lm.evaluate --ckpt results_a100/ckpt/twi_s1.pt --pos twi --d 768 --layers 12 --heads 12 \
        --ctx 1024 --tasks lambada hellaswag piqa arc_easy passkey --out results_a100/eval.jsonl

Zero-shot scoring works like lm-eval-harness. Every candidate gets the summed log-prob of its
continuation, acc picks the highest sum and acc_norm the highest sum divided by the length of the
continuation in characters.
LAMBADA counts as correct when every token of the last word is predicted greedily. We also report
perplexity on the last word.
Passkey: a five-digit number hidden at depth d in repeated filler text of length L. We report greedy
accuracy and the mean log-prob of the number's tokens, which still tells you something when the
accuracy is 0.
"""
import argparse
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lm.model import build

ROOT = Path(__file__).resolve().parents[1]
ZS = ROOT / "datasets" / "zeroshot"
_enc = None


def enc(s):
    global _enc
    if _enc is None:
        import tiktoken
        _enc = tiktoken.get_encoding("gpt2")
    return _enc.encode_ordinary(s)


@torch.no_grad()
def cont_logprobs(model, pairs, dev, bs=16):
    """pairs: list of (ctx_ids, cont_ids). Returns [(summed log p of the continuation, all greedy hits)]."""
    out = []
    for i in range(0, len(pairs), bs):
        chunk = pairs[i:i + bs]
        seqs = [c + t for c, t in chunk]
        T = max(len(s) for s in seqs) - 1
        x = torch.zeros(len(seqs), T, dtype=torch.long)
        for j, s in enumerate(seqs):
            x[j, :len(s) - 1] = torch.tensor(s[:-1])
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            logits = model(x.to(dev)).float()
        lp = F.log_softmax(logits, -1)
        for j, (c, t) in enumerate(chunk):
            pos = torch.arange(len(c) - 1, len(c) - 1 + len(t), device=dev)
            tt = torch.tensor(t, device=dev)
            out.append((lp[j, pos, tt].sum().item(), bool((lp[j, pos].argmax(-1) == tt).all())))
    return out


def multiple_choice(model, items, dev):
    """items: (ctx_str, [continuations], index of the right one)."""
    pairs, meta = [], []
    for ctx, conts, gold in items:
        c = enc(ctx)
        for k, t in enumerate(conts):
            pairs.append((c, enc(t)))
            meta.append(len(t))
    res = cont_logprobs(model, pairs, dev)
    acc = accn = 0
    p = 0
    for ctx, conts, gold in items:
        s = [res[p + k][0] for k in range(len(conts))]
        sn = [res[p + k][0] / max(1, meta[p + k]) for k in range(len(conts))]
        acc += int(np.argmax(s) == gold)
        accn += int(np.argmax(sn) == gold)
        p += len(conts)
    return dict(acc=acc / len(items), acc_norm=accn / len(items), n=len(items))


def _pq(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def task_lambada(model, dev, limit):
    rows = _pq(ZS / "lambada_openai/default/test/default.parquet")[:limit]
    pairs = []
    for r in rows:
        ctx, last = r["text"].rsplit(" ", 1)
        pairs.append((enc(ctx), enc(" " + last)))
    res = cont_logprobs(model, pairs, dev)
    ntok = sum(len(t) for _, t in pairs)
    return dict(acc=sum(ok for _, ok in res) / len(res), ppl=math.exp(-sum(lp for lp, _ in res) / ntok),
                n=len(res))


def _hs_pre(t):
    t = t.strip().replace(" [title]", ". ")
    t = re.sub(r"\[.*?\]", "", t)
    return t.replace("  ", " ")


def task_hellaswag(model, dev, limit):
    import ast
    items = []
    for r in _pq(ZS / "hellaswag/data/validation-00000-of-00001.parquet")[:limit]:
        ends = r["endings"] if isinstance(r["endings"], list) else ast.literal_eval(r["endings"])
        ctx = _hs_pre(r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize())
        items.append((ctx, [" " + _hs_pre(e) for e in ends], int(r["label"])))
    return multiple_choice(model, items, dev)


def task_piqa(model, dev, limit):
    items = [(f"Question: {r['goal']}\nAnswer:", [" " + r["sol1"], " " + r["sol2"]], int(r["label"]))
             for r in _pq(ZS / "piqa/plain_text/validation/0000.parquet")[:limit]]
    return multiple_choice(model, items, dev)


def task_arc_easy(model, dev, limit):
    import ast
    items = []
    for r in _pq(ZS / "ai2_arc/ARC-Easy/test-00000-of-00001.parquet")[:limit]:
        ch = r["choices"] if isinstance(r["choices"], dict) else ast.literal_eval(r["choices"])
        labels = list(ch["label"])
        if r["answerKey"] not in labels:
            continue
        items.append((f"Question: {r['question']}\nAnswer:", [" " + t for t in ch["text"]],
                      labels.index(r["answerKey"])))
    return multiple_choice(model, items, dev)


FILLER = " The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
HEAD = ("There is an important info hidden inside a lot of irrelevant text. Find it and memorize it. "
        "I will quiz you about the important information there.")


@torch.no_grad()
def task_passkey(model, dev, lengths, trials=20, seed=0):
    rnd = random.Random(seed)
    f_ids, h_ids = enc(FILLER), enc(HEAD)
    q_ids = enc(" What is the pass key? The pass key is")
    out = {}
    for L in lengths:
        accs, lps = [], []
        for t in range(trials):
            key = str(rnd.randint(10000, 99999))
            k_ids = enc(f" The pass key is {key}. Remember it. {key} is the pass key.")
            ans = enc(" " + key)
            n_fill = max(1, (L - len(h_ids) - len(k_ids) - len(q_ids) - len(ans)) // len(f_ids))
            depth = (t + 0.5) / trials                            # depths spread evenly from 2.5% to 97.5%
            a = int(n_fill * depth)
            ctx = h_ids + f_ids * a + k_ids + f_ids * (n_fill - a) + q_ids
            (lp, ok), = cont_logprobs(model, [(ctx, ans)], dev, bs=1)
            accs.append(ok)
            lps.append(lp / len(ans))
        out[L] = dict(acc=float(np.mean(accs)), mean_logprob_per_token=float(np.mean(lps)), n=trials)
        print(f"  passkey L={L}: acc {out[L]['acc']:.2f}  log p/token {out[L]['mean_logprob_per_token']:.3f}",
              flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pos", required=True)
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--d_state", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--align", type=int, default=0)
    ap.add_argument("--qk_dc", type=int, default=0, help="kao u lm.train (350M: 30); utiče i na širinu MLP-a baseline-a")
    ap.add_argument("--tasks", nargs="+", default=["lambada", "hellaswag", "piqa", "arc_easy", "passkey"])
    ap.add_argument("--limit", type=int, default=0, help="0 = ceo skup")
    ap.add_argument("--passkey_L", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384, 32768])
    ap.add_argument("--yarn", action="store_true", help="RoPE/hibrid: YaRN za dužine > ctx (passkey)")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    import lm.model as M
    if a.device != "cpu":
        M.USE_FAST = a.pos == "twi"
    M.QK_DC = a.qk_dc or None
    model = build(a.pos, d=a.d, n_layer=a.layers, n_head=a.heads, d_state=a.d_state, ctx=a.ctx,
                  align=a.align or None)
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd)
    model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd.items()})
    model.to(dev).eval()
    lim = a.limit or None
    res = dict(ckpt=a.ckpt, pos=a.pos, yarn=a.yarn)
    fns = dict(lambada=task_lambada, hellaswag=task_hellaswag, piqa=task_piqa, arc_easy=task_arc_easy)
    for t in a.tasks:
        if t == "passkey":
            model.set_yarn(a.yarn)
            res["passkey"] = task_passkey(model, dev, a.passkey_L)
            model.set_yarn(False)
        else:
            res[t] = fns[t](model, dev, lim)
            print(f"{a.pos} {t}: {res[t]}", flush=True)
    if a.out:
        with open(ROOT / a.out, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
