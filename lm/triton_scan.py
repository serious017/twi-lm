"""Fused complex scan for the TWI resonator: the whole scan in one GPU kernel, forward and backward.

Per-channel recurrence (real arithmetic):
    a_t = e^{lr_t} (cos w + i sin w)
    h_t = a_t h_{t-1} + u_t

Gradient (derived by hand, checked against autograd in `test_scan_backward_math`):
    G_t   = dL/dh_t (total) = g_t + conj(a_{t+1}) G_{t+1}
    du_t  = G_t
    dar_t = Gr_t hr_{t-1} + Gi_t hi_{t-1},   dai_t = Gi_t hr_{t-1} - Gr_t hi_{t-1}
    dlr_t = dar_t ar_t + dai_t ai_t,         dw   += dai_t ar_t - dar_t ai_t

Each program (b, block of channels) walks through time sequentially in fp32 registers.
Input reads don't depend on the state, so they overlap and the kernel ends up memory bound,
like an elementwise op.
"""
import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                    # e.g. no CUDA on this machine
    HAVE_TRITON = False


# ----------------------------------------------------------------------- reference (CPU, tests)
def scan_fwd_ref(lr, w, ur, ui):
    B, T, N = ur.shape
    c, s = torch.cos(w), torch.sin(w)
    hr, hi = ur.new_zeros(B, N), ur.new_zeros(B, N)
    Hr, Hi = [], []
    for t in range(T):
        m = torch.exp(lr[:, t]); ar, ai = m * c, m * s
        hr, hi = ar * hr - ai * hi + ur[:, t], ar * hi + ai * hr + ui[:, t]
        Hr.append(hr); Hi.append(hi)
    return torch.stack(Hr, 1), torch.stack(Hi, 1)


def scan_bwd_ref(lr, w, hr, hi, gr, gi):
    B, T, N = hr.shape
    c, s = torch.cos(w), torch.sin(w)
    Gr, Gi = hr.new_zeros(B, N), hr.new_zeros(B, N)
    dlr, dur, dui = torch.zeros_like(hr), torch.zeros_like(hr), torch.zeros_like(hr)
    dw = hr.new_zeros(N)
    an_r, an_i = hr.new_zeros(B, N), hr.new_zeros(B, N)      # a_{t+1}
    for t in range(T - 1, -1, -1):
        # G_t = g_t + conj(a_{t+1}) G_{t+1}
        Gr, Gi = gr[:, t] + an_r * Gr + an_i * Gi, gi[:, t] + an_r * Gi - an_i * Gr
        dur[:, t], dui[:, t] = Gr, Gi
        m = torch.exp(lr[:, t]); ar, ai = m * c, m * s
        pr = hr[:, t - 1] if t > 0 else torch.zeros_like(Gr)
        pi = hi[:, t - 1] if t > 0 else torch.zeros_like(Gr)
        dar, dai = Gr * pr + Gi * pi, Gi * pr - Gr * pi
        dlr[:, t] = dar * ar + dai * ai
        dw += (dai * ar - dar * ai).sum(0)
        an_r, an_i = ar, ai
    return dlr, dw, dur, dui


# ----------------------------------------------------------------------- Triton kernels
if HAVE_TRITON:
    @triton.jit
    def _fwd(LR, W, UR, UI, HR, HI, T, N, BLOCK: tl.constexpr):
        b = tl.program_id(0)
        n = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        msk = n < N
        w = tl.load(W + n, mask=msk, other=0.0)
        c, s = tl.cos(w), tl.sin(w)
        hr = tl.zeros([BLOCK], dtype=tl.float32)
        hi = tl.zeros([BLOCK], dtype=tl.float32)
        base = b * T * N + n
        for t in range(T):
            off = base + t * N
            m = tl.exp(tl.load(LR + off, mask=msk, other=0.0))
            ar, ai = m * c, m * s
            ur = tl.load(UR + off, mask=msk, other=0.0)
            ui = tl.load(UI + off, mask=msk, other=0.0)
            hr, hi = ar * hr - ai * hi + ur, ar * hi + ai * hr + ui
            tl.store(HR + off, hr, mask=msk)
            tl.store(HI + off, hi, mask=msk)

    @triton.jit
    def _bwd(LR, W, HR, HI, GR, GI, DLR, DW, DUR, DUI, T, N, BLOCK: tl.constexpr):
        b = tl.program_id(0)
        n = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        msk = n < N
        w = tl.load(W + n, mask=msk, other=0.0)
        c, s = tl.cos(w), tl.sin(w)
        Gr = tl.zeros([BLOCK], dtype=tl.float32)
        Gi = tl.zeros([BLOCK], dtype=tl.float32)
        anr = tl.zeros([BLOCK], dtype=tl.float32)
        ani = tl.zeros([BLOCK], dtype=tl.float32)
        dw = tl.zeros([BLOCK], dtype=tl.float32)
        base = b * T * N + n
        for k in range(T):
            t = T - 1 - k
            off = base + t * N
            gr = tl.load(GR + off, mask=msk, other=0.0)
            gi = tl.load(GI + off, mask=msk, other=0.0)
            Gr, Gi = gr + anr * Gr + ani * Gi, gi + anr * Gi - ani * Gr
            tl.store(DUR + off, Gr, mask=msk)
            tl.store(DUI + off, Gi, mask=msk)
            m = tl.exp(tl.load(LR + off, mask=msk, other=0.0))
            ar, ai = m * c, m * s
            pm = msk & (t > 0)
            pr = tl.load(HR + off - N, mask=pm, other=0.0)
            pi = tl.load(HI + off - N, mask=pm, other=0.0)
            dar, dai = Gr * pr + Gi * pi, Gi * pr - Gr * pi
            tl.store(DLR + off, dar * ar + dai * ai, mask=msk)
            dw += dai * ar - dar * ai
            anr, ani = ar, ai
        tl.store(DW + b * N + n, dw, mask=msk)


BLOCK_N = 32


class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, lr, w, ur, ui):
        lr, ur, ui = lr.float().contiguous(), ur.float().contiguous(), ui.float().contiguous()
        w = w.float().contiguous()
        B, T, N = ur.shape
        hr, hi = torch.empty_like(ur), torch.empty_like(ur)
        grid = (B, triton.cdiv(N, BLOCK_N))
        _fwd[grid](lr, w, ur, ui, hr, hi, T, N, BLOCK=BLOCK_N)
        ctx.save_for_backward(lr, w, hr, hi)
        return hr, hi

    @staticmethod
    def backward(ctx, gr, gi):
        lr, w, hr, hi = ctx.saved_tensors
        B, T, N = hr.shape
        gr = torch.zeros_like(hr) if gr is None else gr.float().contiguous()
        gi = torch.zeros_like(hr) if gi is None else gi.float().contiguous()
        dlr, dur, dui = torch.empty_like(hr), torch.empty_like(hr), torch.empty_like(hr)
        dw = hr.new_empty(B, N)
        grid = (B, triton.cdiv(N, BLOCK_N))
        _bwd[grid](lr, w, hr, hi, gr, gi, dlr, dw, dur, dui, T, N, BLOCK=BLOCK_N)
        return dlr, dw.sum(0), dur, dui


def fused_scan(lr, w, ur, ui):
    """Same signature and result as twi.scan.complex_diag_scan (no clamp, exact recurrence)."""
    return _Scan.apply(lr, w, ur, ui)
