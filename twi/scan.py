"""Complex diagonal linear scan written with real arithmetic, so it runs on any backend.

Per-channel recurrence:
    h_t = a_t * h_{t-1} + u_t,      a_t = exp(lr_t) * exp(i * omega)

lr_t <= 0 is the log decay (input dependent, this is the adaptive internal time) and omega is
the angular frequency per step (the wave part).

`complex_diag_scan` computes the same thing as `complex_diag_scan_ref`, but in chunks. Inside a
chunk everything runs in parallel, between chunks only the state is carried over. Within a chunk
we only use differences L_t - L_s (<= 0), so nothing overflows.
"""
import torch

CARRY_MATRIX = False      # True: carry the state between chunks with a closed form instead of a loop


def complex_diag_scan_ref(lr, omega, ur, ui):
    """Reference (sequential) implementation. lr, ur, ui: (B,T,N); omega: (N,)."""
    B, T, N = ur.shape
    hr = ur.new_zeros(B, N)
    hi = ur.new_zeros(B, N)
    c, s = torch.cos(omega), torch.sin(omega)
    out_r, out_i = [], []
    for t in range(T):
        m = torch.exp(lr[:, t])
        ar, ai = m * c, m * s
        hr, hi = ar * hr - ai * hi + ur[:, t], ar * hi + ai * hr + ui[:, t]
        out_r.append(hr)
        out_i.append(hi)
    return torch.stack(out_r, 1), torch.stack(out_i, 1)


def complex_diag_scan_quadratic(lr, omega, ur, ui, chunk: int = 32):
    """Chunked scan with a C x C transfer matrix (O(T*C) memory). Kept around as a cross-check."""
    B, T, N = ur.shape
    dev, dt = ur.device, ur.dtype
    hr0 = ur.new_zeros(B, N)
    hi0 = ur.new_zeros(B, N)
    pos = torch.arange(1, chunk + 1, device=dev, dtype=dt)
    tri = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=dev))
    neg = torch.finfo(dt).min
    out_r, out_i = [], []
    for start in range(0, T, chunk):
        end = min(T, start + chunk)
        C = end - start
        Lr = torch.cumsum(lr[:, start:end], dim=1)                 # (B,C,N)
        p = pos[:C]
        # transfer s -> t: prod_{k=s+1..t} a_k = exp(L_t - L_s) * exp(i*(t-s)*omega)
        dR = Lr[:, :, None, :] - Lr[:, None, :, :]                 # (B,C,C,N)
        mask = tri[:C, :C, None]
        mag = torch.exp(torch.where(mask, dR, torch.full_like(dR, neg)))
        dI = (p[:, None] - p[None, :])[:, :, None] * omega          # (C,C,N)
        cr, ci = mag * torch.cos(dI), mag * torch.sin(dI)
        u_r, u_i = ur[:, start:end], ui[:, start:end]
        hr = torch.einsum("btsn,bsn->btn", cr, u_r) - torch.einsum("btsn,bsn->btn", ci, u_i)
        hi = torch.einsum("btsn,bsn->btn", cr, u_i) + torch.einsum("btsn,bsn->btn", ci, u_r)
        # contribution of the state carried over from the previous chunk: exp(L_t) * exp(i*t*omega) * h0
        E = torch.exp(Lr)
        ang = p[:, None] * omega                                   # (C,N)
        pr, pi = E * torch.cos(ang), E * torch.sin(ang)
        hr = hr + pr * hr0[:, None] - pi * hi0[:, None]
        hi = hi + pr * hi0[:, None] + pi * hr0[:, None]
        out_r.append(hr)
        out_i.append(hi)
        hr0, hi0 = hr[:, -1], hi[:, -1]
    return torch.cat(out_r, 1), torch.cat(out_i, 1)


def complex_diag_scan(lr, omega, ur, ui, chunk: int = 32):
    """Fast chunked scan, O(T) work and memory. Returns (hr, hi), each (B,T,N).

    Inside a chunk:  h_t = e^{L_t} * sum_{s<=t} e^{-L_s} u_s   (L = cumulative log a, complex)
    All factors e^{L_t - L_s} are <= 1 and e^{-L_s} is bounded by e^{chunk*max|lr|}, so lr is
    clamped from below at -60/chunk (effective tau >= chunk/60). With tau_min = 1 and chunk <= 60
    that never touches real values.
    Between chunks the state is carried by a short loop of length T/chunk.
    """
    B, T, N = ur.shape
    dev, dt = ur.device, ur.dtype
    pad = (-T) % chunk
    if pad:
        z = ur.new_zeros(B, pad, N)
        lr, ur, ui = torch.cat([lr, z], 1), torch.cat([ur, z], 1), torch.cat([ui, z], 1)
    nC = (T + pad) // chunk
    lr = lr.clamp(min=-60.0 / chunk).view(B, nC, chunk, N)    # (the LM uses chunk=64, i.e. effective tau >= 1.067)
    ur, ui = ur.view(B, nC, chunk, N), ui.view(B, nC, chunk, N)
    Lr = torch.cumsum(lr, 2)                                        # (B,nC,C,N)
    p = torch.arange(1, chunk + 1, device=dev, dtype=dt)[:, None] * omega   # (C,N) angle of L_i
    c, s = torch.cos(p), torch.sin(p)
    en = torch.exp(-Lr)
    # w = e^{-L} * u   (e^{-i p} = c - i s)
    wr = en * (c * ur + s * ui)
    wi = en * (c * ui - s * ur)
    Sr, Si = torch.cumsum(wr, 2), torch.cumsum(wi, 2)
    ep = torch.exp(Lr)
    Er, Ei = ep * c, ep * s                                         # e^{L_t} (complex)
    hr = Er * Sr - Ei * Si
    hi = Er * Si + Ei * Sr
    if nC > 1 and CARRY_MATRIX:
        # state transfer without a loop: H_c = sum_{k<c} (prod_{j=k+1}^{c-1} A_j) * e_k,
        # A_j = e^{L_{j,C}} e^{i C omega}; |prod| = exp(P_c - P_{k+1}) <= 1 (P = exclusive cumsum)
        M = Lr[:, :, -1]                                             # (B,nC,N) log |A_j|
        P = torch.cat([M.new_zeros(B, 1, N), torch.cumsum(M, 1)], 1)  # (B,nC+1,N)
        ci = torch.arange(nC, device=dev)
        mask = (ci[None, :] < ci[:, None])                           # [c,k]: k < c
        D = P[:, :nC, None, :] - P[:, None, 1:, :]                   # (B,c,k,N) = P_c - P_{k+1}
        D = torch.where(mask[None, :, :, None], D, torch.full_like(D, -1e4))
        mag = torch.exp(D)
        nrot = (ci[:, None] - 1 - ci[None, :]).clamp(min=0).to(dt)   # (c,k) number of whole chunks
        ang = nrot[:, :, None] * (chunk * omega)                     # (c,k,N)
        Tr, Ti = mag * torch.cos(ang), mag * torch.sin(ang)
        er_, ei_ = hr[:, :, -1], hi[:, :, -1]                        # local chunk ends
        Hr = (Tr * er_[:, None] - Ti * ei_[:, None]).sum(2)[:, :, None]
        Hi = (Tr * ei_[:, None] + Ti * er_[:, None]).sum(2)[:, :, None]
        hr = hr + Er * Hr - Ei * Hi
        hi = hi + Er * Hi + Ei * Hr
    elif nC > 1:
        # state transfer: H_c = local end of chunk c + e^{L_C} * H_{c-1}
        carry_r, carry_i = [ur.new_zeros(B, N)], [ur.new_zeros(B, N)]
        for k in range(nC - 1):
            cr, ci = carry_r[-1], carry_i[-1]
            er, ei = Er[:, k, -1], Ei[:, k, -1]
            carry_r.append(hr[:, k, -1] + er * cr - ei * ci)
            carry_i.append(hi[:, k, -1] + er * ci + ei * cr)
        Hr, Hi = torch.stack(carry_r, 1)[:, :, None], torch.stack(carry_i, 1)[:, :, None]
        hr = hr + Er * Hr - Ei * Hi
        hi = hi + Er * Hi + Ei * Hr
    hr, hi = hr.reshape(B, nC * chunk, N)[:, :T], hi.reshape(B, nC * chunk, N)[:, :T]
    return hr, hi
