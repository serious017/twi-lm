"""Re-evaluate the perplexity of a saved model (no training)."""
import argparse, math
import torch
import lm.model as M
from lm.data import load
from lm.train import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt"); ap.add_argument("--pos"); ap.add_argument("--data", default="fineweb_edu")
ap.add_argument("--d", type=int, default=768); ap.add_argument("--layers", type=int, default=12)
ap.add_argument("--heads", type=int, default=12); ap.add_argument("--ctx", type=int, default=1024)
ap.add_argument("--align", type=int, default=32); ap.add_argument("--L", type=int, nargs="+")
ap.add_argument("--tokens", type=int, default=300000)
a = ap.parse_args()
M.USE_FAST = a.pos == "twi"
dev = torch.device("cuda")
m = M.build(a.pos, d=a.d, n_layer=a.layers, n_head=a.heads, ctx=a.ctx, align=a.align).to(dev)
m.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
test = load("test", a.data)
for L in a.L:
    print(f"REEVAL {a.pos} L={L} test_ppl={math.exp(evaluate(m, test, L, dev, max_tokens=a.tokens)):.2f}", flush=True)
