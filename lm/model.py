"""Small decoder-only LMs for a "train short, test long" comparison of how position is handled.

All variants share one skeleton: pre-LN blocks, tied embeddings and the same number of
non-embedding parameters to within ~1% (the baselines get a wider MLP to match TWI).

  rope    Transformer + RoPE (Su et al. 2021), what most current LLMs use
  alibi   Transformer + ALiBi (Press et al. 2022), the usual pick for length extrapolation
  nope    Transformer with no position information (Kazemnejad et al. 2023)
  kerple  Transformer + KERPLE-log (Chi et al. 2022)
  fire    Transformer + FIRE (Li et al. 2023)
  twi     TWI block: resonator bank (input-dependent tau, oscillation) + phase-coherent
          attention (query-dependent horizon, one free head) + MLP. There is no positional
          embedding, order comes from the phase of the resonators.

Attention runs over chunks of queries, so evaluation at 8k tokens still fits in 8 GB.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from twi.layers import PhaseAttention, TWIRecurrence, rope

QCHUNK = 1024
USE_FLEX = False       # FlexAttention for the phase attention (CUDA only). Same math, roughly 8x faster. Turned on by --flex.
USE_FAST = False       # --fast: fused projections (fewer kernels), projections in bf16, scan in fp32
USE_FAST2 = False      # --fast2: like --fast, but q2/k2/v come out of one matmul already in their final layout (no permutes)
USE_FAST3 = False      # --fast3: like --fast2, plus gates, centering and the resonator scan fused into Triton kernels
REC_EVERY = 1   # TWI block (resonator + phase attention) in every k-th layer, NoPE attention in the rest (1 = every layer)
QK_DC = None    # complex q/k dims per head (None means d_state // heads, which is what all runs used)
USE_TRITON_SCAN = False   # fused Triton scan (one kernel forward, one backward)
_FLEX = {}
# Ablations, picked with the TWI_ABL environment variable (comma separated), e.g. TWI_ABL=nophase
#   nophase   : omega = 0 (the resonator only decays, no phase rotation)
#   fixedtau  : tau doesn't depend on the token (only the learned per-channel bias)
#   nostateqk : q/k of the phase attention get nothing from the resonator state (x only)
#   nohorizon : no -(t-s)/tau_att term (all heads free)
#   nofree    : no free head (every head has a horizon)
import os as _os
ABL = set(filter(None, _os.environ.get('TWI_ABL', '').split(',')))


def _flex():
    if "fn" not in _FLEX:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        _FLEX["fn"] = torch.compile(flex_attention)
        _FLEX["mask"] = create_block_mask
    return _FLEX["fn"], _FLEX["mask"]


def _causal(b, h, qi, ki):
    return qi >= ki


def flex_phase_attention(q, k, v, tau, free_heads):
    """score = q.k / sqrt(dim q) - (t - s) / tau[b, h, t], causal (no penalty on free heads).
    The bias is computed inside the kernel in fp32, no T x T matrix is built. q and k are
    zero-padded to a power of two, which leaves the dot product alone. The scale stays
    1/sqrt(original dim)."""
    fn, mk = _flex()
    B, H, T, D = q.shape
    E = 1 << (D - 1).bit_length()
    if E != D:
        q, k = F.pad(q, (0, E - D)), F.pad(k, (0, E - D))
    key = (T, q.device)
    if key not in _FLEX:
        _FLEX[key] = mk(_causal, None, None, T, T, device=q.device)

    # the kernel works in blocks of 128, so query indices in the last block can run past T.
    # pad tau with 1.0 (those rows get thrown away) so the reads stay in bounds
    rem = (-T) % 128
    if rem:
        tau = F.pad(tau, (0, rem), value=1.0)

    def score_mod(s, b, h, qi, ki):
        pen = (qi - ki).to(torch.float32) / tau[b, h, qi]
        return s - torch.where(h < free_heads, torch.zeros_like(pen), pen)

    return fn(q, k, v, score_mod=score_mod, block_mask=_FLEX[key], scale=1.0 / math.sqrt(D))


def chunked_attention(q, k, v, bias_fn=None):
    """Causal attention over chunks of queries. bias_fn(i, j) returns an extra (B|1, H, j-i, T) bias or None."""
    T = q.shape[-2]
    if bias_fn is None and T <= QCHUNK:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out = []
    idx = torch.arange(T, device=q.device)
    for i in range(0, T, QCHUNK):
        j = min(T, i + QCHUNK)
        causal = idx[None, :] <= idx[i:j, None]                   # (j-i, T)
        mask = torch.zeros(j - i, T, device=q.device, dtype=q.dtype).masked_fill(~causal, float("-inf"))
        if bias_fn is not None:
            mask = mask + bias_fn(i, j).to(q.dtype)
        out.append(F.scaled_dot_product_attention(q[:, :, i:j], k[:, :, :j], v[:, :, :j],
                                                  attn_mask=mask[..., :j]))
    return torch.cat(out, 2)


def alibi_slopes(h):
    return torch.tensor([2 ** (-8 * (i + 1) / h) for i in range(h)])


class Attention(nn.Module):
    def __init__(self, d, h, pos, ctx=None):
        super().__init__()
        self.h, self.pos = h, pos
        self.train_ctx, self.yarn = ctx, False                     # yarn is only used at eval time
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        if pos == "alibi":
            self.register_buffer("slopes", alibi_slopes(h), persistent=False)
        elif pos == "kerple":
            # KERPLE-log (Chi et al. 2022): bias = -r1 * log(1 + r2 * (t - s)), r1, r2 > 0 learned per head.
            # init r1 = 1 and r2 = the ALiBi slopes, so the heads start with different ranges
            self.k_r1 = nn.Parameter(torch.full((h,), math.log(math.e - 1)))           # softplus^-1(1)
            self.k_r2 = nn.Parameter(torch.log(torch.expm1(alibi_slopes(h))))
        elif pos == "fire":
            # FIRE (Li et al. 2023): bias = f(psi(t - s) / psi(max(L, t))), psi(x) = log(c x + 1),
            # f is an MLP 1 -> 32 -> H with ReLU, c and L are learned (init c = 1, L = ctx).
            self.f_mlp = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, h))
            self.f_c = nn.Parameter(torch.tensor(math.log(math.e - 1)))
            self.f_L = nn.Parameter(torch.tensor(float(ctx or 512)))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        bias_fn = None
        if self.pos == "rope":
            q, k = rope(q, self.train_ctx, self.yarn), rope(k, self.train_ctx, self.yarn)
        elif self.pos == "alibi":
            idx = torch.arange(T, device=x.device, dtype=torch.float32)

            def bias_fn(i, j):
                return -(idx[i:j, None] - idx[None, :]).clamp(min=0) * self.slopes[None, :, None, None]
        elif self.pos == "kerple":
            idx = torch.arange(T, device=x.device, dtype=torch.float32)
            r1, r2 = F.softplus(self.k_r1.float()), F.softplus(self.k_r2.float())

            def bias_fn(i, j):
                dist = (idx[i:j, None] - idx[None, :]).clamp(min=0)
                return -r1[None, :, None, None] * torch.log1p(r2[None, :, None, None] * dist)
        elif self.pos == "fire":
            idx = torch.arange(T, device=x.device, dtype=torch.float32)
            c = F.softplus(self.f_c.float())

            def bias_fn(i, j):
                dist = (idx[i:j, None] - idx[None, :]).clamp(min=0)
                den = torch.log(c * torch.maximum(self.f_L.float().abs(), idx[i:j, None]) + 1)
                z = (torch.log(c * dist + 1) / den)[..., None]                    # (j-i, T, 1)
                return self.f_mlp(z.to(self.f_mlp[0].weight.dtype)).permute(2, 0, 1)[None].float()
        y = chunked_attention(q, k, v, bias_fn)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class LMPhaseAttention(PhaseAttention):
    """Same math as twi.layers.PhaseAttention, but with SDPA over chunks of queries (CUDA)."""

    def forward(self, x, H):
        B, T, _ = x.shape
        hr, hi = H
        rms = torch.sqrt((hr * hr + hi * hi).mean(-1, keepdim=True) + 1e-6)
        hr, hi = (hr / rms).to(x.dtype), (hi / rms).to(x.dtype)
        qr, qi = self.q(hr, hi)
        kr, ki = self.k(hr, hi)
        qxr, qxi = self.qx(x).chunk(2, -1)
        kxr, kxi = self.kx(x).chunk(2, -1)
        qr, qi, kr, ki = qr + qxr, qi + qxi, kr + kxr, ki + kxi

        def heads(a, d):
            return a.view(B, T, self.h, d).transpose(1, 2)

        q = torch.cat([heads(qr, self.dc), heads(qi, self.dc)], -1)
        k = torch.cat([heads(kr, self.dc), heads(ki, self.dc)], -1)
        v = heads(self.v(x), self.dh)
        with torch.autocast(x.device.type, enabled=False):         # tau always stays in fp32
            tau = self.horizon(x.float()).transpose(1, 2)          # (B,H,T)
        idx = torch.arange(T, device=x.device, dtype=torch.float32)
        f = self.free_heads

        def bias_fn(i, j):
            dist = (idx[i:j, None] - idx[None, :]).clamp(min=0)     # (j-i, T), causality goes into the mask
            b = -dist / tau[:, :, i:j, None]
            if f:
                b = torch.cat([torch.zeros_like(b[:, :f]), b[:, f:]], 1)
            return b

        # SDPA scales by 1/sqrt(dim(q)) = 1/sqrt(2*dc), same as the original implementation
        if USE_FLEX and x.is_cuda:
            y = flex_phase_attention(q, k, v, tau.contiguous(), f)
        else:
            y = chunked_attention(q, k, v, bias_fn)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


# ----------------------------------------------------------------------------- fast path (--fast)
# Same parameters and same math as TWIRecurrence + LMPhaseAttention. What changes:
#  * all input projections of the resonator are one matmul (fused weights), in bf16 under autocast,
#    only tau, gain, the gate and the complex scan stay in fp32
#  * the complex q and k projections of the state become one real matmul [hr, hi] @ [[Wr, Wi], [-Wi, Wr]]
#  * qx, kx, v and the horizon projection are one matmul over x
from twi.scan import complex_diag_scan  # noqa: E402


def fast_rec(r, x):
    """r: TWIRecurrence (linear input, gates, center, exp tau). x: (B,T,d) -> (y, (hr, hi))."""
    N = r.tau_bias.shape[0]
    W = torch.cat([r.amp.weight, r.phase.weight, r.tau_proj.weight, r.in_gate.weight], 0)
    z = F.linear(x, W)                                              # (B,T,4N), bf16 under autocast
    if USE_FAST3 and x.is_cuda:
        from lm.triton_rec import fused_rec
        with torch.autocast(x.device.type, enabled=False):
            hr, hi = fused_rec(r, z)
        y = r.out(torch.cat([hr, hi], -1))
        y = y * F.silu(r.out_gate(x))
        return y, (hr, hi)
    a_r, a_i, zt, zg = z.float().split(N, -1)
    if 'fixedtau' in ABL:
        zt = torch.zeros_like(zt)
    tz = (r.tau_bias + zt).clamp(max=12.0)
    tau = r.tau_min + torch.exp(tz)
    lr = -1.0 / tau
    gain = torch.sqrt((-torch.expm1(2 * lr)).clamp(min=1e-10))
    g = torch.sigmoid(zg + r.in_gate.bias)
    ur, ui = gain * a_r * g, gain * a_i * g
    if r.center:
        ur, ui = r._center(ur, ui)
    lam = r.wavelength()
    omega = 2 * math.pi / lam
    if 'nophase' in ABL:
        omega = torch.zeros_like(omega)
    with torch.autocast(x.device.type, enabled=False):
        if USE_TRITON_SCAN and x.is_cuda:
            from lm.triton_scan import fused_scan
            if USE_FAST2:
                # same clamp as complex_diag_scan (lr >= -60/chunk), so this is the same function as --fast
                lr = lr.clamp(min=-60.0 / r.chunk)
            hr, hi = fused_scan(lr, omega, ur, ui)
        else:
            hr, hi = complex_diag_scan(lr, omega, ur, ui, chunk=r.chunk)
    y = r.out(torch.cat([hr, hi], -1))
    y = y * F.silu(r.out_gate(x))
    return y, (hr, hi)


def fast_attn(at, x, H, pre=None):
    """at: LMPhaseAttention, x: (B,T,d), H = (hr, hi) in fp32. pre: attn_pre, possibly compiled."""
    B, T, _ = x.shape
    q, k, v, tau = (pre or attn_pre)(at, x, H)
    if x.is_cuda and USE_FLEX:
        y = flex_phase_attention(q, k, v, tau, at.free_heads)
    else:                                                            # reference path (CPU, tests)
        idx = torch.arange(T, device=x.device, dtype=torch.float32)
        f = at.free_heads

        def bias_fn(i, j):
            b = -(idx[i:j, None] - idx[None, :]).clamp(min=0) / tau[:, :, i:j, None]
            if f:
                b = torch.cat([torch.zeros_like(b[:, :f]), b[:, f:]], 1)
            return b
        y = chunked_attention(q, k, v, bias_fn)
    return at.o(y.transpose(1, 2).reshape(B, T, -1))


def _ref_core(q, k, v, tau, f):
    T = q.shape[2]
    idx = torch.arange(T, device=q.device, dtype=torch.float32)

    def bias_fn(i, j):
        b = -(idx[i:j, None] - idx[None, :]).clamp(min=0) / tau[:, :, i:j, None]
        if f:
            b = torch.cat([torch.zeros_like(b[:, :f]), b[:, f:]], 1)
        return b
    return chunked_attention(q, k, v, bias_fn)


def attn_pre(at, x, H):
    """Everything before the attention kernel (projections, heads, horizon). Returns q, k, v (B,H,T,*) and fp32 tau (B,H,T)."""
    B, T, _ = x.shape
    hr, hi = H
    rms = torch.sqrt((hr * hr + hi * hi).mean(-1, keepdim=True) + 1e-6)
    hs = torch.cat([hr / rms, hi / rms], -1)                        # (B,T,2N)
    Wq_r, Wq_i, Wk_r, Wk_i = at.q.wr.weight, at.q.wi.weight, at.k.wr.weight, at.k.wi.weight
    # Re: h_r Wr^T - h_i Wi^T, Im: h_r Wi^T + h_i Wr^T
    Ws = torch.cat([torch.cat([Wq_r, -Wq_i], 1), torch.cat([Wq_i, Wq_r], 1),
                    torch.cat([Wk_r, -Wk_i], 1), torch.cat([Wk_i, Wk_r], 1)], 0)     # (4M, 2N)
    zs = F.linear(hs, Ws)
    if 'nostateqk' in ABL:
        zs = torch.zeros_like(zs)
    Wx = [at.qx.weight, at.kx.weight, at.v.weight, at.hz_proj.weight]
    rows = sum(w.shape[0] for w in Wx)
    padn = (-rows) % 64                                              # aligned widths give faster GEMM kernels
    Wx = torch.cat(Wx + [Wx[0].new_zeros(padn, Wx[0].shape[1])], 0)
    bx = torch.cat([at.qx.bias, at.kx.bias, at.v.bias, at.hz_proj.weight.new_zeros(at.h + padn)])
    zx = F.linear(x, Wx, bx)
    M_ = at.h * at.dc
    d = at.v.weight.shape[0]
    qr, qi, kr, ki = zs.split(M_, -1)
    qxr, qxi, kxr, kxi, v, hz, _ = zx.split([M_, M_, M_, M_, d, at.h, padn], -1)
    qr, qi, kr, ki = qr + qxr, qi + qxi, kr + kxr, ki + kxi

    def heads(a, dd):
        return a.reshape(B, T, at.h, dd).transpose(1, 2)

    q = torch.cat([heads(qr, at.dc), heads(qi, at.dc)], -1)
    k = torch.cat([heads(kr, at.dc), heads(ki, at.dc)], -1)
    v = heads(v, at.dh)
    tau = (at.tau_min + softplus_f(at.hz_bias + hz.float())).transpose(1, 2).contiguous()   # (B,H,T)
    return q, k, v, tau


def qk_bias_augment(q, k, v, tau, free_heads):
    """Fold the horizon into the dot product. This is exact because softmax ignores a constant shift per row:

        -(t - s)/tau_t = -t/tau_t + s/tau_t, and -t/tau_t is the same for the whole row, so it drops out.

    So score = scale * (q.k + q_e.k_e). k_e holds the key position s in base 64 (two digits up to
    T = 4096, three up to 262144, every digit <= 63 so bf16 stores it exactly) and q_e holds
    r = 1/(tau_t * scale) times the matching powers of 64. r is rounded once and 64^k r is exact,
    so the only error is a relative change of the row's tau by at most 2^-8, with no noise per key.
    Free heads get q_e = 0. After that it is ordinary causal attention (FlashAttention).
    q and k are zero-padded to the width of v because the flash kernel wants that."""
    B, H, T, D = q.shape
    Dv = v.shape[-1]
    scale = 1.0 / math.sqrt(D)
    # base-64 digits, each <= 63 so bf16 keeps them exact: 2 digits up to T = 4096
    # (same as the old code) and 3 up to T = 262144. The old split had s_hi = s // 64 > 256 for s > 16384.
    nd = 2 if T <= 4096 else 3
    pos = torch.arange(T, device=q.device)
    digits = [(pos // 64 ** (nd - 1 - i)) % 64 for i in range(nd)]          # most significant first
    k_e = torch.stack(digits, -1).to(k.dtype)                              # (T,nd), exact
    r = (1.0 / (tau * scale)).to(q.dtype)                                  # (B,H,T), rounded once
    if free_heads:
        r = torch.cat([torch.zeros_like(r[:, :free_heads]), r[:, free_heads:]], 1)
    q_e = torch.stack([r * 64 ** (nd - 1 - i) for i in range(nd)], -1)     # 64^k r is exact
    pad = Dv - D - nd
    assert pad >= 0, "dimenzija q/k mora biti <= dim(v) - 3"
    zq = q.new_zeros(B, H, T, pad)
    q2 = torch.cat([q, q_e, zq], -1)
    k2 = torch.cat([k, k_e.expand(B, H, T, nd).to(k.dtype), zq.to(k.dtype)], -1)
    return q2, k2, scale


def attn_qkv2(at, x, H):
    """--fast2: same math as attn_pre + qk_bias_augment, without the slow permutes.

    The weight rows are only reordered (same values) so that both matmuls give, per token, the
    layout [Re (dc) | Im (dc)] for every head. q2/k2 are put together as (B,T,H,dh) by a coalesced
    elementwise kernel, and (B,H,T,dh) is just a transposed view that SDPA/flash takes without a copy.
      q2 head: [Re | Im | 4096 r, 64 r, r | 0...]   r = 1/(tau_t * scale), 0 on free heads
      k2 head: [Re | Im | s//4096, (s//64)%64, s%64 | 0...]   (integers, exact in bf16)
    There are always three base-64 digits. For T <= 4096 the top one is 0, so q.k is the same as
    with the two-digit version.
    Returns q2, k2, v as (B,H,T,dh) and the scale 1/sqrt(2 dc)."""
    B, T, _ = x.shape
    hr, hi = H
    h, dc, dh = at.h, at.dc, at.dh
    M_ = h * dc
    d = at.v.weight.shape[0]
    P = dh - 2 * dc
    assert P >= 3, "fast2: 2*dc + 3 <= dim glave"
    rms = torch.sqrt((hr * hr + hi * hi).mean(-1, keepdim=True) + 1e-6)
    hs = torch.cat([hr / rms, hi / rms], -1)                        # (B,T,2N)
    Wq_r, Wq_i, Wk_r, Wk_i = at.q.wr.weight, at.q.wi.weight, at.k.wr.weight, at.k.wi.weight

    def per_head(re, im):                                            # (M_,K),(M_,K) -> (2M_,K), interleaved per head
        return torch.stack([re.view(h, dc, -1), im.view(h, dc, -1)], 1).reshape(2 * M_, -1)

    Ws = torch.cat([per_head(torch.cat([Wq_r, -Wq_i], 1), torch.cat([Wq_i, Wq_r], 1)),
                    per_head(torch.cat([Wk_r, -Wk_i], 1), torch.cat([Wk_i, Wk_r], 1))], 0)   # (4M_, 2N)
    zs = F.linear(hs, Ws)
    if 'nostateqk' in ABL:
        zs = torch.zeros_like(zs)
    Wqx, Wkx, bqx, bkx = at.qx.weight, at.kx.weight, at.qx.bias, at.kx.bias
    rows = 4 * M_ + d + h
    padn = (-rows) % 64
    Wx = torch.cat([per_head(Wqx[:M_], Wqx[M_:]), per_head(Wkx[:M_], Wkx[M_:]), at.v.weight,
                    at.hz_proj.weight, Wqx.new_zeros(padn, Wqx.shape[1])], 0)
    bx = torch.cat([per_head(bqx[:M_, None], bqx[M_:, None])[:, 0], per_head(bkx[:M_, None], bkx[M_:, None])[:, 0],
                    at.v.bias, bqx.new_zeros(h + padn)])
    zx = F.linear(x, Wx, bx)
    qkx, v, hz, _ = zx.split([4 * M_, d, h, padn], -1)
    qk = (zs + qkx).view(B, T, 2, h, 2 * dc)
    scale = 1.0 / math.sqrt(2 * dc)
    tau = at.tau_min + softplus_f(at.hz_bias + hz.float())          # (B,T,h) fp32
    r = (1.0 / (tau * scale)).to(qk.dtype)                          # rounded once, same as before
    if at.free_heads:
        r = torch.where(torch.arange(h, device=x.device) < at.free_heads, torch.zeros_like(r), r)
    qe = torch.stack([r * 4096.0, r * 64.0, r], -1)                  # 64^k r is exact in bf16
    pos = torch.arange(T, device=x.device)
    ke = torch.stack([pos // 4096, (pos // 64) % 64, pos % 64], -1).to(qk.dtype)     # (T,3), exact
    zp = qk.new_zeros(B, T, h, P - 3)
    q2 = torch.cat([qk[:, :, 0], qe, zp], -1)                        # (B,T,h,dh), coalesced
    k2 = torch.cat([qk[:, :, 1], ke[None, :, None].expand(B, T, h, 3), zp], -1)
    v = v.view(B, T, h, dh)
    return q2.transpose(1, 2), k2.transpose(1, 2), v.transpose(1, 2), scale


def softplus_f(z):
    return F.relu(z) + torch.log1p(torch.exp(-z.abs()))


class MLP(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.fc, self.proj = nn.Linear(d, hidden, bias=False), nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    def __init__(self, d, h, hidden, pos, d_state, ctx):
        super().__init__()
        self.pos = pos
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        if pos in ("hybrid", "hybrid_alibi"):
            # control: TWI resonator + plain RoPE attention (no phase attention), like the Griffin/Jamba hybrids
            span = 4.0 * ctx
            self.rec = TWIRecurrence(d, d_state, tau_min=1.0, tau_max=span, lam_min=2.0, lam_max=span,
                                     center=True, gates=True, tau_param="exp", tau_init=(4.0, span),
                                     input_mode="linear", chunk=64)
            self.ln_r = nn.LayerNorm(d)
            self.attn = Attention(d, h, "rope" if pos == "hybrid" else "alibi", ctx)
        elif pos == "twi":
            span = 4.0 * ctx
            self.rec = TWIRecurrence(d, d_state, tau_min=1.0, tau_max=span, lam_min=2.0, lam_max=span,
                                     center=True, gates=True, tau_param="exp", tau_init=(4.0, span),
                                     input_mode="linear", chunk=64)
            self.ln_r = nn.LayerNorm(d)
            self.attn = LMPhaseAttention(d, d_state, h, tau_min=1.0, tau_max=span, free_heads=1, dc=QK_DC)
            self.fast_rec = lambda z: fast_rec(self.rec, z)        # can be swapped for torch.compile
            self.attn_pre = attn_pre
            self.seg1, self.seg2 = self._seg1, self._seg2          # can be swapped for torch.compile
        else:
            self.attn = Attention(d, h, pos, ctx)
        self.mlp = MLP(d, hidden)

    def _seg1(self, x):
        y, H = fast_rec(self.rec, self.ln_r(x))
        x = x + y.to(x.dtype)
        q, k, v, tau = attn_pre(self.attn, self.ln1(x), H)
        return x, q, k, v, tau

    def _seg2(self, x, y):
        B, T, _ = x.shape
        x = x + self.attn.o(y.transpose(1, 2).reshape(B, T, -1))
        return x + self.mlp(self.ln2(x))

    def forward(self, x):
        if self.pos == "twi" and USE_FAST2:
            y, H = fast_rec(self.rec, self.ln_r(x))
            x = x + y.to(x.dtype)
            q2, k2, v, sc = attn_qkv2(self.attn, self.ln1(x), H)
            y = F.scaled_dot_product_attention(q2, k2, v, is_causal=True, scale=sc)
            return self.seg2(x, y)
        if self.pos == "twi" and USE_FAST:
            # two (compiled) pieces around the attention kernel, everything except the flex kernel gets fused
            x, q, k, v, tau = self.seg1(x)
            fh = self.attn.free_heads
            if 'nohorizon' in ABL:
                fh = self.attn.h
            elif 'nofree' in ABL:
                fh = 0
            q2, k2, sc = qk_bias_augment(q, k, v, tau, fh)
            # v is a slice of the fused projection (stride 894) and flash wants aligned memory, hence contiguous
            y = F.scaled_dot_product_attention(q2, k2, v.contiguous(), is_causal=True, scale=sc)
            return self.seg2(x, y)
        elif self.pos == "twi":
            with torch.autocast(x.device.type, enabled=False):     # scan in fp32
                y, H, _, _ = self.rec(self.ln_r(x).float())
            x = x + y.to(x.dtype)
            x = x + self.attn(self.ln1(x), H)
        elif self.pos in ("hybrid", "hybrid_alibi"):
            y, _ = fast_rec(self.rec, self.ln_r(x))
            x = x + y.to(x.dtype)
            x = x + self.attn(self.ln1(x))
        else:
            x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class LM(nn.Module):
    def __init__(self, pos="rope", vocab=50257, d=384, n_layer=6, n_head=6, d_state=128, ctx=512,
                 hidden=None):
        super().__init__()
        self.pos = pos
        hidden = hidden or 4 * d
        self.emb = nn.Embedding(vocab, d)
        kinds = [pos if (pos != "twi" or i % REC_EVERY == 0) else "nope" for i in range(n_layer)]
        self.blocks = nn.ModuleList(Block(d, n_head, hidden, kd, d_state, ctx) for kd in kinds)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight                         # tied embeddings
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear) and m.weight.dim() == 2 and m.weight.shape[0] == 50257:
            return
        if isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def set_center(self, mode):
        """"batch" (default, the one we tested) or "ema" (strictly causal during training too)."""
        for b in self.blocks:
            if hasattr(b, "rec"):
                b.rec.center_mode = mode

    def set_yarn(self, on):
        """YaRN for RoPE and the hybrid when evaluating past the training length (no extra training)."""
        for b in self.blocks:
            if isinstance(b.attn, Attention):
                b.attn.yarn = on

    def forward(self, idx, targets=None):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        x = self.ln(x)
        if targets is None:
            return self.head(x)
        # loss in pieces: logits over 50k words for 8k tokens don't fit in 8 GB at once
        out = [F.cross_entropy(self.head(x[:, i:i + 1024]).float().reshape(-1, self.head.out_features),
                               targets[:, i:i + 1024].reshape(-1), reduction="none")
               for i in range(0, x.shape[1], 1024)]
        return torch.cat([o.view(x.shape[0], -1) for o in out], 1).reshape(-1)


def non_emb_params(m):
    return sum(p.numel() for n, p in m.named_parameters() if not n.startswith(("emb", "head")))


def build(pos, d=384, n_layer=6, n_head=6, d_state=128, ctx=512, align=None):
    """Baselines get a wider MLP so their non-embedding parameter count matches TWI.
    align=64 rounds the MLP width to a multiple of 64 (faster GEMM for the baselines, under 0.2%
    difference in parameters). Used for the A100 configs, the 13M runs were done without it."""
    if pos == "twi":
        return LM("twi", d=d, n_layer=n_layer, n_head=n_head, d_state=d_state, ctx=ctx)
    target = non_emb_params(LM("twi", d=d, n_layer=n_layer, n_head=n_head, d_state=d_state, ctx=ctx,
                               vocab=8))
    base = non_emb_params(LM(pos, d=d, n_layer=n_layer, n_head=n_head, d_state=d_state, ctx=ctx, vocab=8,
                             hidden=4 * d))
    per_unit = 2 * d * n_layer                                     # parameters per unit of MLP width
    hidden = 4 * d + round((target - base) / per_unit)
    if align:
        hidden = int(round(hidden / align) * align)
    return LM(pos, d=d, n_layer=n_layer, n_head=n_head, d_state=d_state, ctx=ctx, hidden=hidden)
