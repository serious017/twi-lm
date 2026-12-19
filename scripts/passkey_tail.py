"""Passkey up to the full length without running out of memory. Same metric and same keys as
lm/evaluate.py, the only difference is that logits are computed at the answer positions only
(the full 50k x 16k tensor doesn't fit in 8 GB). lm/evaluate.py is left as it is, this file just
swaps in its own cont_logprobs for bs=1."""
import sys, json, torch, torch.nn.functional as F
sys.path.insert(0, ".")
import lm.evaluate as E


@torch.no_grad()
def cont_logprobs_tail(model, pairs, dev, bs=1):
    out = []
    for c, t in pairs:
        s = c + t
        x = torch.tensor([s[:-1]], device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            h = model.emb(x)
            for b in model.blocks:
                h = b(h)
            h = model.ln(h)[:, len(c) - 1:len(c) - 1 + len(t)]
            logits = model.head(h).float()
        lp = F.log_softmax(logits, -1)[0]
        tt = torch.tensor(t, device=dev)
        r = torch.arange(len(t), device=dev)
        out.append((lp[r, tt].sum().item(), bool((lp.argmax(-1) == tt).all())))
    return out


E.cont_logprobs = cont_logprobs_tail
if __name__ == "__main__":
    E.main()
