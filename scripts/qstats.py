import sys, math, json, torch, numpy as np
sys.path.insert(0, '.')
import lm.model as M
from lm.data import load
M.QK_DC = 30
model = M.build("twi", d=768, n_layer=12, n_head=12, d_state=128, ctx=512, align=32)
sd = torch.load("results_125m_long2/ckpt/twi_s1.pt", map_location="cpu")
sd = sd.get("model", sd)
model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd.items()})
model = model.cuda().eval()
rec_tau, rec_lam, att_tau = {}, {}, {}
for li, b in enumerate(model.blocks):
    r = b.rec
    def hook_rec(mod, inp, out, li=li):
        y, H, tau, lam = out
        rec_tau.setdefault(li, []).append(tau.detach().float().cpu())
        rec_lam[li] = lam.detach().float().cpu()
    r.register_forward_hook(hook_rec)
    at = b.attn
    orig = at.horizon
    def hz(x, orig=orig, li=li):
        t = orig(x)
        att_tau.setdefault(li, []).append(t.detach().float().cpu())
        return t
    at.horizon = hz
test = load("test", "fineweb_edu")
L, n = 2048, 4
idx = torch.from_numpy(np.array(test[:L * n], dtype=np.int64)).view(n, L).cuda()
with torch.no_grad():
    for i in range(n):
        model(idx[i:i + 1])
out = {}
for li in sorted(rec_tau):
    tau = torch.cat(rec_tau[li], 0).reshape(-1, 128)           # tokens x N
    lam = rec_lam[li]
    q = lam[None] / tau
    th = torch.cat(att_tau[li], 0).reshape(-1, 12)
    out[li] = dict(
        tau_med_per_ch=tau.median(0).values.tolist(),
        tau_cv_per_ch=(tau.std(0) / tau.mean(0)).tolist(),
        lam=lam.tolist(),
        q_med_per_ch=q.median(0).values.tolist(),
        q_sample=q[::64].flatten()[::7].tolist(),
        att_tau_med=th.median(0).values.tolist(),
        att_tau_p10=th.quantile(0.1, 0).tolist(),
        att_tau_p90=th.quantile(0.9, 0).tolist(),
    )
json.dump(out, open("/tmp/qstats_125m.json", "w"))
print("ok", {li: (round(float(np.median(v["q_med_per_ch"])), 3), round(float(np.median(v["tau_med_per_ch"])), 1)) for li, v in out.items()})
