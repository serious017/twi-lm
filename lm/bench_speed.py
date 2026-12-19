"""Timing of the parts of a TWI block (forward + backward), to see what is worth optimizing.

    python -m lm.bench_speed
"""
import time

import torch

import lm.model as M


def timeit(fn, n=10, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n * 1000


def main():
    dev = "cuda"
    torch.manual_seed(0)
    B, T, d = 4, 512, 384
    x = torch.randn(B, T, d, device=dev, requires_grad=True)
    blk = M.Block(d, 6, 4 * d, "twi", 128, 512).to(dev)
    rblk = M.Block(d, 6, 4 * d, "rope", 128, 512).to(dev)

    def step(f):
        def run():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = f()
            (y[0] if isinstance(y, tuple) else y).float().sum().backward()
        return run

    h = blk.ln_r(x).float()
    with torch.no_grad():
        _, H, _, _ = blk.rec(h)
    H = (H[0].detach(), H[1].detach())
    res = {
        "rope blok (ceo)": step(lambda: rblk(x)),
        "twi blok (ceo)": step(lambda: blk(x)),
        "twi rezonator": step(lambda: blk.rec(blk.ln_r(x).float())),
        "twi fazna pažnja": step(lambda: blk.attn(blk.ln1(x), H)),
        "mlp": step(lambda: blk.mlp(blk.ln2(x))),
    }
    for chunk in (32, 64, 128, 256):
        blk.rec.chunk = chunk
        res[f"rezonator chunk={chunk}"] = step(lambda: blk.rec(blk.ln_r(x).float()))
    blk.rec.chunk = 64
    M.USE_FLEX = True
    res["twi blok (flex)"] = step(lambda: blk(x))
    res["twi fazna pažnja (flex)"] = step(lambda: blk.attn(blk.ln1(x), H))
    import copy
    rec_c = copy.deepcopy(blk.rec)
    rec_c.forward = torch.compile(rec_c.forward)
    res["rezonator (compile)"] = step(lambda: rec_c(blk.ln_r(x).float()))
    with torch.no_grad():
        a = blk.rec(blk.ln_r(x).float())[0]
        b = rec_c(blk.ln_r(x).float())[0]
    print("rezonator compile max razlika", (a - b).abs().max().item(), "skala", a.abs().max().item())
    for k, f in res.items():
        print(f"{k:28s} {timeit(f):7.2f} ms", flush=True)


if __name__ == "__main__":
    main()
