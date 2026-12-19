"""--fast3: the TWI recurrent branch (gates + centering + scan) as fused Triton kernels.

Computes the same function as fast_rec (--fast2 + Triton scan) after the input matmul z = x W^T:
    a_r, a_i, zt, zg = z.float().split(N)
    tz = clamp(tau_bias + zt, max=12);  tau = tau_min + exp(tz);  lr = -1/tau
    gain = sqrt(clamp(-expm1(2 lr), min=1e-10));  g = sigmoid(zg + b_g)
    u = gain * a * g;   u <- u - m   (m is the batch mean when training with "batch", the running mean otherwise)
    h_t = e^{clamp(lr,lo)} e^{i w} h_{t-1} + u_t
Only the execution differs. Intermediates (tau, lr, gain, g, u, ...) never go to memory, they are
recomputed from z in registers, forward and backward. We read z (bf16) instead of five fp32 arrays.

Kernels:
  _k_usum       (training) partial column sums of u -> batch mean (deterministic)
  _k_fwd        forward scan, u computed from z on the fly
  _k_bwd        backward scan: G = dL/du_c, dL/dlr (the part through the scan), dw, column sums of G
  _k_gates_bwd  elementwise backward down to dz (plus the centering correction G - mean(G)), bias sums
The gradient is derived by hand. tests/test_lm.py checks it against an fp64 reference.
"""
import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _u(Z, base, msk, tb, gb, tau_min, N):
    a_r = tl.load(Z + base, mask=msk, other=0.0).to(tl.float32)
    a_i = tl.load(Z + base + N, mask=msk, other=0.0).to(tl.float32)
    zt = tl.load(Z + base + 2 * N, mask=msk, other=0.0).to(tl.float32)
    zg = tl.load(Z + base + 3 * N, mask=msk, other=0.0).to(tl.float32)
    tz = tl.minimum(tb + zt, 12.0)
    tau = tau_min + libdevice.exp(tz)
    lr = tl.div_rn(-1.0, tau)
    gain = tl.sqrt_rn(tl.maximum(-libdevice.expm1(2.0 * lr), 1e-10))
    g = tl.sigmoid(zg + gb)
    return lr, gain * a_r * g, gain * a_i * g


@triton.jit
def _k_usum(Z, TB, GB, PSR, PSI, M, N, tau_min, RB: tl.constexpr, BN: tl.constexpr):
    pr = tl.program_id(0)
    rows = pr * RB + tl.arange(0, RB)
    n = tl.arange(0, BN)
    nm = n < N
    msk = (rows < M)[:, None] & nm[None, :]
    tb = tl.load(TB + n, mask=nm, other=0.0)[None, :]
    gb = tl.load(GB + n, mask=nm, other=0.0)[None, :]
    _, ur, ui = _u(Z, rows[:, None] * (4 * N) + n[None, :], msk, tb, gb, tau_min, N)
    tl.store(PSR + pr * N + n, tl.sum(tl.where(msk, ur, 0.0), 0), mask=nm)
    tl.store(PSI + pr * N + n, tl.sum(tl.where(msk, ui, 0.0), 0), mask=nm)


@triton.jit
def _k_fwd(Z, TB, GB, W, MR, MI, HR, HI, T, N, tau_min, lo, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    n = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    nm = n < N
    w = tl.load(W + n, mask=nm, other=0.0)
    c, s = tl.cos(w), tl.sin(w)
    tb = tl.load(TB + n, mask=nm, other=0.0)
    gb = tl.load(GB + n, mask=nm, other=0.0)
    mr = tl.load(MR + n, mask=nm, other=0.0)
    mi = tl.load(MI + n, mask=nm, other=0.0)
    hr = tl.zeros([BLOCK], dtype=tl.float32)
    hi = tl.zeros([BLOCK], dtype=tl.float32)
    for t in range(T):
        row = b * T + t
        lr, ur, ui = _u(Z, row * (4 * N) + n, nm, tb, gb, tau_min, N)
        m = tl.exp(tl.maximum(lr, lo))
        ar, ai = m * c, m * s
        hr, hi = ar * hr - ai * hi + (ur - mr), ar * hi + ai * hr + (ui - mi)
        tl.store(HR + row * N + n, hr, mask=nm)
        tl.store(HI + row * N + n, hi, mask=nm)


@triton.jit
def _k_bwd(Z, TB, W, HR, HI, GR, GI, DUR, DUI, DLR, DW, SGR, SGI, T, N, tau_min, lo,
           BLOCK: tl.constexpr):
    b = tl.program_id(0)
    n = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    nm = n < N
    w = tl.load(W + n, mask=nm, other=0.0)
    c, s = tl.cos(w), tl.sin(w)
    tb = tl.load(TB + n, mask=nm, other=0.0)
    Gr = tl.zeros([BLOCK], dtype=tl.float32)
    Gi = tl.zeros([BLOCK], dtype=tl.float32)
    anr = tl.zeros([BLOCK], dtype=tl.float32)
    ani = tl.zeros([BLOCK], dtype=tl.float32)
    dw = tl.zeros([BLOCK], dtype=tl.float32)
    sgr = tl.zeros([BLOCK], dtype=tl.float32)
    sgi = tl.zeros([BLOCK], dtype=tl.float32)
    for k in range(T):
        t = T - 1 - k
        row = b * T + t
        off = row * N + n
        gr = tl.load(GR + off, mask=nm, other=0.0)
        gi = tl.load(GI + off, mask=nm, other=0.0)
        Gr, Gi = gr + anr * Gr + ani * Gi, gi + anr * Gi - ani * Gr
        tl.store(DUR + off, Gr, mask=nm)
        tl.store(DUI + off, Gi, mask=nm)
        sgr += Gr
        sgi += Gi
        zt = tl.load(Z + row * (4 * N) + 2 * N + n, mask=nm, other=0.0).to(tl.float32)
        lr = tl.div_rn(-1.0, tau_min + libdevice.exp(tl.minimum(tb + zt, 12.0)))
        m = tl.exp(tl.maximum(lr, lo))
        ar, ai = m * c, m * s
        pm = nm & (t > 0)
        pr = tl.load(HR + off - N, mask=pm, other=0.0)
        pi = tl.load(HI + off - N, mask=pm, other=0.0)
        dar, dai = Gr * pr + Gi * pi, Gi * pr - Gr * pi
        tl.store(DLR + off, tl.where(lr >= lo, dar * ar + dai * ai, 0.0), mask=nm)
        dw += dai * ar - dar * ai
        anr, ani = ar, ai
    tl.store(DW + b * N + n, dw, mask=nm)
    tl.store(SGR + b * N + n, sgr, mask=nm)
    tl.store(SGI + b * N + n, sgi, mask=nm)


@triton.jit
def _k_gates_bwd(Z, TB, GB, DUR, DUI, DLR, MGR, MGI, DZ, PTB, PGB, M, N, tau_min,
                 RB: tl.constexpr, BN: tl.constexpr):
    pr = tl.program_id(0)
    rows = pr * RB + tl.arange(0, RB)
    n = tl.arange(0, BN)
    nm = n < N
    msk = (rows < M)[:, None] & nm[None, :]
    base = rows[:, None] * (4 * N) + n[None, :]
    off = rows[:, None] * N + n[None, :]
    tb = tl.load(TB + n, mask=nm, other=0.0)[None, :]
    gb = tl.load(GB + n, mask=nm, other=0.0)[None, :]
    a_r = tl.load(Z + base, mask=msk, other=0.0).to(tl.float32)
    a_i = tl.load(Z + base + N, mask=msk, other=0.0).to(tl.float32)
    zt = tl.load(Z + base + 2 * N, mask=msk, other=0.0).to(tl.float32)
    zg = tl.load(Z + base + 3 * N, mask=msk, other=0.0).to(tl.float32)
    tzp = tb + zt
    e = libdevice.exp(tl.minimum(tzp, 12.0))
    tau = tau_min + e
    lr = tl.div_rn(-1.0, tau)
    em = libdevice.expm1(2.0 * lr)
    cp = -em
    gain = tl.sqrt_rn(tl.maximum(cp, 1e-10))
    g = tl.sigmoid(zg + gb)
    dur = tl.load(DUR + off, mask=msk, other=0.0) - tl.load(MGR + n, mask=nm, other=0.0)[None, :]
    dui = tl.load(DUI + off, mask=msk, other=0.0) - tl.load(MGI + n, mask=nm, other=0.0)[None, :]
    sa = dur * a_r + dui * a_i
    gg = gain * g
    dzg = sa * gain * g * (1.0 - g)
    dc = tl.where(cp >= 1e-10, sa * g * 0.5 / gain, 0.0)
    dlr = tl.load(DLR + off, mask=msk, other=0.0) - 2.0 * dc * (em + 1.0)
    dzt = tl.where(tzp <= 12.0, dlr / (tau * tau) * e, 0.0)
    dzt = tl.where(msk, dzt, 0.0)
    dzg = tl.where(msk, dzg, 0.0)
    ty = DZ.dtype.element_ty
    tl.store(DZ + base, (dur * gg).to(ty), mask=msk)
    tl.store(DZ + base + N, (dui * gg).to(ty), mask=msk)
    tl.store(DZ + base + 2 * N, dzt.to(ty), mask=msk)
    tl.store(DZ + base + 3 * N, dzg.to(ty), mask=msk)
    tl.store(PTB + pr * N + n, tl.sum(dzt, 0), mask=nm)
    tl.store(PGB + pr * N + n, tl.sum(dzg, 0), mask=nm)


BLOCK_N = 32      # channels per scan program (same as lm.triton_scan)
RB = 16           # (b,t) rows per program in the elementwise kernels


class _Rec(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, tb, gb, w, mr_in, mi_in, mode, tau_min, lo):
        """mode: 0 = batch mean (subtracted and returned), 1 = given mean
        (ema/eval; in training with mode==1 the batch mean is still computed for the running mean),
        2 = given mean and no sums at all (eval)."""
        B, T, N4 = z.shape
        N = N4 // 4
        z = z.contiguous()
        tb, gb, w = tb.float().contiguous(), gb.float().contiguous(), w.float().contiguous()
        M = B * T
        BN = triton.next_power_of_2(N)
        if mode in (0, 1):
            nb = triton.cdiv(M, RB)
            psr = z.new_empty(nb, N, dtype=torch.float32)
            psi = torch.empty_like(psr)
            _k_usum[(nb,)](z, tb, gb, psr, psi, M, N, tau_min, RB=RB, BN=BN)
            br, bi = psr.sum(0) / M, psi.sum(0) / M
        else:
            br = bi = torch.zeros(N, device=z.device)
        mr, mi = (br, bi) if mode == 0 else (mr_in.float().contiguous(), mi_in.float().contiguous())
        hr = z.new_empty(B, T, N, dtype=torch.float32)
        hi = torch.empty_like(hr)
        _k_fwd[(B, triton.cdiv(N, BLOCK_N))](z, tb, gb, w, mr, mi, hr, hi, T, N, tau_min, lo,
                                             BLOCK=BLOCK_N)
        ctx.save_for_backward(z, tb, gb, w, hr, hi)
        ctx.mode, ctx.tau_min, ctx.lo = mode, tau_min, lo
        ctx.mark_non_differentiable(br, bi)
        return hr, hi, br, bi

    @staticmethod
    def backward(ctx, ghr, ghi, _a, _b):
        z, tb, gb, w, hr, hi = ctx.saved_tensors
        B, T, N4 = z.shape
        N = N4 // 4
        M = B * T
        ghr = torch.zeros_like(hr) if ghr is None else ghr.float().contiguous()
        ghi = torch.zeros_like(hr) if ghi is None else ghi.float().contiguous()
        dur, dui, dlr = torch.empty_like(hr), torch.empty_like(hr), torch.empty_like(hr)
        dw, sgr, sgi = (hr.new_empty(B, N) for _ in range(3))
        _k_bwd[(B, triton.cdiv(N, BLOCK_N))](z, tb, w, hr, hi, ghr, ghi, dur, dui, dlr, dw, sgr, sgi,
                                             T, N, ctx.tau_min, ctx.lo, BLOCK=BLOCK_N)
        if ctx.mode == 0:                      # u_c = u - mean(u)  ->  du = G - mean(G)
            mgr, mgi = sgr.sum(0) / M, sgi.sum(0) / M
        else:
            mgr = mgi = torch.zeros(N, device=z.device)
        nb = triton.cdiv(M, RB)
        dz = torch.empty_like(z)
        ptb, pgb = (z.new_empty(nb, N, dtype=torch.float32) for _ in range(2))
        _k_gates_bwd[(nb,)](z, tb, gb, dur, dui, dlr, mgr, mgi, dz, ptb, pgb, M, N, ctx.tau_min,
                            RB=RB, BN=triton.next_power_of_2(N))
        return dz, ptb.sum(0), pgb.sum(0), dw.sum(0), None, None, None, None, None


def fused_rec(r, z):
    """r: TWIRecurrence (linear input, gates, center, exp tau); z = x [amp|phase|tau_proj|in_gate]^T
    (B,T,4N). Returns (hr, hi) in fp32 and updates the running mean the same way r._center does."""
    assert r.gates and r.tau_param == "exp" and r.input_mode == "linear"
    omega = 2 * math.pi / r.wavelength()
    lo = -60.0 / r.chunk                    # same clamp as complex_diag_scan and the --fast2 Triton scan
    N = r.tau_bias.shape[0]
    if not r.center:
        zero = r.tau_bias.new_zeros(N)
        hr, hi, _, _ = _Rec.apply(z, r.tau_bias, r.in_gate.bias, omega, zero, zero, 2, float(r.tau_min), lo)
        return hr, hi
    mode_name = getattr(r, "center_mode", "batch")
    if r.training and mode_name == "batch":
        mode = 0
    elif r.training:
        mode = 1
    else:
        mode = 2
    mr, mi = r.mean_r.clone(), r.mean_i.clone()
    hr, hi, br, bi = _Rec.apply(z, r.tau_bias, r.in_gate.bias, omega, mr, mi, mode, float(r.tau_min), lo)
    if mode in (0, 1):
        with torch.no_grad():
            r.mean_r.lerp_(br, r.center_momentum)
            r.mean_i.lerp_(bi, r.center_momentum)
    return hr, hi
