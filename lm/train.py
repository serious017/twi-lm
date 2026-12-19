"""Train on short context, evaluate perplexity on longer ones ("train short, test long").

    python -m lm.train --pos twi --steps 12000 --seed 1

Evaluation follows the ALiBi paper. The test set is cut into non-overlapping windows of length L
and perplexity is taken over all tokens. Appends a row to results_lm/results.jsonl and saves the model.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from lm.data import load
from lm.model import build, non_emb_params

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def evaluate(model, data, L, device, max_tokens=None, last_only=0):
    """Mean loss per token over non-overlapping windows of length L.
    With last_only > 0 only the last `last_only` positions of every window are scored, so the same
    tokens get measured with contexts of different length. That says more about how well the model
    uses long context."""
    model.eval()
    n = (len(data) - 1) // L
    if max_tokens:
        n = min(n, max(1, max_tokens // L))
    tot, cnt = 0.0, 0
    for s in range(n):
        seg = torch.from_numpy(data[s * L:s * L + L + 1].astype(np.int64)).to(device)
        with torch.autocast(device.type if isinstance(device, torch.device) else device, dtype=torch.bfloat16):
            loss = model(seg[None, :-1], seg[None, 1:])
        if last_only:
            loss = loss[-last_only:]
        tot += loss.sum().item()
        cnt += loss.numel()
    model.train()
    return tot / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", default="twi", choices=["rope", "alibi", "nope", "twi", "hybrid", "hybrid_alibi", "kerple", "fire"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro", type=int, default=4, help="broj pod-batch-eva (isti efektivni batch)")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--eval_L", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192])
    ap.add_argument("--eval_tokens", type=int, default=0, help="0 = ceo test skup")
    ap.add_argument("--out", default="results_lm")
    ap.add_argument("--flex", action="store_true", help="FlexAttention za TWI faznu pažnju (brže, isto)")
    ap.add_argument("--compile", action="store_true", help="torch.compile svakog bloka (za SVE modele)")
    ap.add_argument("--fast", action="store_true", help="TWI: spojene projekcije (ista matematika, brže)")
    ap.add_argument("--fast2", action="store_true",
                    help="TWI: kao --fast, ali q/k/v bez permutacija (ista matematika)")
    ap.add_argument("--fast3", action="store_true",
                    help="TWI: kao --fast2 (uključuje ga), plus spojeni Triton kerneli rezonatora (ista matematika)")
    ap.add_argument("--chunk", type=int, default=0, help="TWI: dužina bloka skena (0 = podrazumevano 32)")
    ap.add_argument("--scan", default="chunk", choices=["chunk", "matrix", "triton"],
                    help="TWI sken: chunk (petlja prenosa), matrix (bez petlje), triton (spojeni kernel)")
    ap.add_argument("--time_budget", type=float, default=0,
                    help="sekunde čistog treninga (bez validacije, bez prvih 10 koraka kompajliranja); "
                         "kosinusni raspored ide po VREMENU; 0 = po koracima")
    ap.add_argument("--data", default="wikitext103", choices=["wikitext103", "fineweb_edu"])
    ap.add_argument("--d_state", type=int, default=128)
    ap.add_argument("--rec_every", type=int, default=1, help="TWI blok u svakom k-tom sloju, ostali NoPE")
    ap.add_argument("--qk_dc", type=int, default=0, help="kompleksna q/k dim. po glavi TWI pažnje (0 = d_state//glave)")
    ap.add_argument("--align", type=int, default=0, help="širina MLP-a baseline-a, višekratnik (0 = tačno)")
    ap.add_argument("--center", default="batch", choices=["batch", "ema"],
                    help="TWI/hibrid: centriranje ulaza rezonatora (ema = strogo kauzalno i u treningu)")
    ap.add_argument("--ckpt_min", type=float, default=0, help="kontrolna tačka na svakih N minuta (0 = ne)")
    ap.add_argument("--resume", action="store_true", help="nastavi od poslednje kontrolne tačke")
    ap.add_argument("--val_every", type=int, default=500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device)
    import lm.model as _m
    if a.flex:
        _m.USE_FLEX = True
    import twi.scan as _S
    _S.CARRY_MATRIX = a.scan == "matrix"
    _m.USE_TRITON_SCAN = a.scan == "triton"
    if a.fast:
        _m.USE_FAST = True
    if a.fast3:
        a.fast2 = True
        _m.USE_FAST3 = True
    if a.fast2:
        _m.USE_FAST2 = True
    _m.QK_DC = a.qk_dc or None
    _m.REC_EVERY = a.rec_every
    train, val, test = load("train", a.data), load("validation", a.data), load("test", a.data)
    model = build(a.pos, d=a.d, n_layer=a.layers, n_head=a.heads, d_state=a.d_state, ctx=a.ctx,
                  align=a.align or None).to(dev)
    model.set_center(a.center)
    if a.chunk:
        for b in model.blocks:
            if hasattr(b, "rec"):
                b.rec.chunk = a.chunk
    if a.compile:                                   # same math, fewer kernels
        for b in model.blocks:
            if a.pos == "twi" and (a.fast or a.fast2):
                b.forward = torch.compile(b.forward)    # no flex: compile the whole block
            elif a.pos == "twi":
                # don't compile the whole TWI block. FlexAttention inside an outer compile needs a bf16
                # atomic_add that RTX 30xx (sm_86) doesn't have, and flex compiles its own kernel anyway
                b.rec.forward = torch.compile(b.rec.forward)
                b.fast_rec = torch.compile(b.fast_rec)
                b.attn_pre = torch.compile(b.attn_pre)
                b.seg1, b.seg2 = torch.compile(b.seg1), torch.compile(b.seg2)
                b.mlp.forward = torch.compile(b.mlp.forward)
            else:
                b.forward = torch.compile(b.forward)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    other = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    rng = np.random.default_rng(a.seed)
    print(f"{a.pos} s{a.seed}: ne-embedding parametri {non_emb_params(model):,}", flush=True)
    t0, hist = time.time(), []
    budget = a.time_budget
    train_clock, t_last = 0.0, None             # pure training time (no validation, no compilation)
    max_steps = 10 ** 9 if budget else a.steps
    step, start = -1, 0
    run = f"{a.pos}_s{a.seed}"
    ck_dir = ROOT / a.out / "ckpt"
    ck_last = ck_dir / f"{run}_last.pt"
    if a.resume and ck_last.exists():
        ck = torch.load(ck_last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start, train_clock, hist = ck["step"] + 1, ck["train_clock"], ck["hist"]
        rng.bit_generator.state = ck["rng"]; torch.set_rng_state(ck["torch_rng"])
        print(f"NASTAVAK od koraka {start}, trening-sat {train_clock:.0f}s", flush=True)
    t_ck = time.time()

    def save_ckpt(step):
        ck_dir.mkdir(parents=True, exist_ok=True)
        tmp = ck_last.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, train_clock=train_clock,
                        hist=hist, rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                        args=vars(a)), tmp)
        tmp.replace(ck_last)

    for step in range(start, max_steps):
        if a.ckpt_min and time.time() - t_ck > a.ckpt_min * 60 and step > start:
            if t_last is not None:
                train_clock += time.time() - t_last
            save_ckpt(step - 1)
            t_ck = time.time()
            if t_last is not None:
                t_last = time.time()                # checkpointing doesn't count against the budget
        if budget:
            if step == start + 10:
                t_last = time.time()            # the clock starts after compilation (same for every model)
            elif t_last is not None:
                now = time.time(); train_clock += now - t_last; t_last = now
            if train_clock >= budget:
                break
            prog = min(train_clock / budget, 1.0)
        else:
            prog = step / a.steps
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = max(lr, a.lr * 0.01)
        ix = rng.integers(0, len(train) - a.ctx - 1, a.batch)
        xb = torch.from_numpy(np.stack([train[i:i + a.ctx + 1].astype(np.int64) for i in ix])).to(dev)
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for xm in xb.chunk(a.micro):
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                lm_ = model(xm[:, :-1], xm[:, 1:]).mean() * (len(xm) / len(xb))
            lm_.backward()
            loss = loss + lm_.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if not torch.isfinite(loss):
            print("NaN gubitak, prekid", flush=True)
            break
        if step % a.val_every == 0 or (not budget and step == a.steps - 1):
            if t_last is not None:
                train_clock += time.time() - t_last
            vl = evaluate(model, val, a.ctx, dev, max_tokens=200_000)
            hist.append(dict(step=step, train=loss.item(), val=vl, sec=time.time() - t0, clock=train_clock))
            print(f"  {a.pos} s{a.seed} step {step} train {loss.item():.3f} val {vl:.3f} "
                  f"ppl {math.exp(vl):.1f} ({time.time() - t0:.0f}s, trening-sat {train_clock:.0f}s)", flush=True)
            if t_last is not None:
                t_last = time.time()            # validation doesn't count against the budget
    res = dict(pos=a.pos, seed=a.seed, data=a.data, d_state=a.d_state, align=a.align, center=a.center, flex=a.flex, compile=a.compile, fast=a.fast, fast2=a.fast2, fast3=a.fast3, scan=a.scan, chunk=a.chunk or None, steps=(step + 1) if budget else a.steps, time_budget=budget, train_clock=train_clock, ctx=a.ctx, lr=a.lr, batch=a.batch, micro=a.micro, d=a.d,
               layers=a.layers, params_non_emb=non_emb_params(model), train_sec=time.time() - t0, hist=hist,
               val_ppl={}, test_ppl={}, test_ppl_last512={})
    for L in a.eval_L:
        vl = evaluate(model, val, L, dev, max_tokens=a.eval_tokens or None)
        tl = evaluate(model, test, L, dev, max_tokens=a.eval_tokens or None)
        tl_last = evaluate(model, test, L, dev, max_tokens=a.eval_tokens or None, last_only=512)
        res["val_ppl"][L], res["test_ppl"][L], res["test_ppl_last512"][L] = (
            math.exp(vl), math.exp(tl), math.exp(tl_last))
        print(f"EVAL {a.pos} s{a.seed} L={L} val_ppl={math.exp(vl):.2f} test_ppl={math.exp(tl):.2f} "
              f"last512={math.exp(tl_last):.2f}", flush=True)
    if a.pos in ("rope", "hybrid"):                # YaRN, the strongest training-free extension for RoPE
        model.set_yarn(True)
        res["test_ppl_yarn"] = {}
        for L in a.eval_L:
            if L > a.ctx:
                tl = evaluate(model, test, L, dev, max_tokens=a.eval_tokens or None)
                res["test_ppl_yarn"][L] = math.exp(tl)
                print(f"EVAL_YARN {a.pos} s{a.seed} L={L} test_ppl={math.exp(tl):.2f}", flush=True)
        model.set_yarn(False)
    o = ROOT / a.out
    (o / "ckpt").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), o / "ckpt" / f"{a.pos}_s{a.seed}.pt")
    if ck_last.exists():
        ck_last.unlink()
    with open(o / "results.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
