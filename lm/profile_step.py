"""Profile one training step (CUDA kernels) for TWI and RoPE with the same settings as lm.train.

    python -m lm.profile_step --pos twi [--fast]
"""
import argparse
import time

import torch
from torch.profiler import ProfilerActivity, profile

import lm.model as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", default="twi")
    ap.add_argument("--micro_bs", type=int, default=4)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--chunk", type=int, default=0, help="TWI: dužina bloka skena (0 = podrazumevano 32)")
    ap.add_argument("--scan", default="chunk", choices=["chunk", "matrix", "triton"],
                    help="TWI sken: chunk (petlja prenosa), matrix (bez petlje), triton (spojeni kernel)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ctx", type=int, default=512)
    a = ap.parse_args()
    M.USE_FLEX = True
    import twi.scan as _S
    _S.CARRY_MATRIX = a.scan == "matrix"
    M.USE_TRITON_SCAN = a.scan == "triton"
    if a.fast:
        M.USE_FAST = True
    torch.manual_seed(0)
    m = M.build(a.pos, d=a.d, n_layer=a.layers, n_head=a.heads, ctx=a.ctx).cuda()
    print("ne-embedding parametri", M.non_emb_params(m))
    if a.chunk:
        for b in m.blocks:
            if hasattr(b, "rec"):
                b.rec.chunk = a.chunk
    for b in m.blocks:
        if a.pos == "twi" and a.fast:
            b.forward = torch.compile(b.forward)
        elif a.pos == "twi":
            b.rec.forward = torch.compile(b.rec.forward)
            b.mlp.forward = torch.compile(b.mlp.forward)
            b.fast_rec = torch.compile(b.fast_rec)
            b.attn_pre = torch.compile(b.attn_pre)
            b.seg1, b.seg2 = torch.compile(b.seg1), torch.compile(b.seg2)
        else:
            b.forward = torch.compile(b.forward)
    x = torch.randint(0, 50257, (a.micro_bs, a.ctx + 1), device="cuda")

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m(x[:, :-1], x[:, 1:]).mean()
        loss.backward()

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(a.steps):
        step()
    torch.cuda.synchronize()
    print(f"{a.pos}{' fast' if a.fast else ''} scan={a.scan} chunk={a.chunk or 'model'}: {(time.time() - t) / a.steps * 1000:.1f} ms po pod-batch-u "
          f"(x4 = korak)", flush=True)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            step()
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=18, max_name_column_width=70))


if __name__ == "__main__":
    main()
