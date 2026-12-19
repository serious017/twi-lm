"""TWI layers: resonator memory and phase-coherent attention.

Every channel is a damped oscillator,
    h_t = e^{-1/tau} e^{i 2pi/lambda} h_{t-1} + u_t,
with an input-dependent memory time tau_n(t) and a learned period lambda_n (in steps).
The input u_t is complex, A_n(t) * exp(i*phi_n(t)) or simply W_r x + i W_i x.

For such an oscillator the quality factor is Q = pi*tau/lambda, so q = lambda/tau = pi/Q.
q says how fast a channel forgets compared to how fast it oscillates. Small q means long
memory and a sharp resonance.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .scan import complex_diag_scan


def softplus(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable softplus. F.softplus gave a wrong gradient on one PyTorch 2.2 backend
    (see test_softplus_grad_matches_across_devices), so we don't use it."""
    return torch.relu(x) + torch.log1p(torch.exp(-x.abs()))


def inv_softplus(y: torch.Tensor) -> torch.Tensor:
    return y + torch.log(-torch.expm1(-y))


def log_uniform(n: int, lo: float, hi: float) -> torch.Tensor:
    return torch.exp(torch.linspace(math.log(lo), math.log(hi), n))


class TWIRecurrence(nn.Module):
    """Bank of damped oscillators with input-dependent internal time (linear in T)."""

    def __init__(self, d_model, d_state, tau_min=1.0, tau_max=1000.0, lam_min=2.0,
                 lam_max=1000.0, adaptive_tau=True, oscillation=True, chunk=32,
                 tau_init=None, tau_param="softplus", input_mode="polar", gates=False,
                 center=False, center_momentum=0.01):
        super().__init__()
        self.tau_min, self.lam_min, self.tau_param = tau_min, lam_min, tau_param
        # tau_param: "softplus" or "exp" (log parametrization, better gradients for large tau)
        self._act = softplus if tau_param == "softplus" else torch.exp
        inv = inv_softplus if tau_param == "softplus" else torch.log
        self.adaptive_tau, self.oscillation, self.chunk = adaptive_tau, oscillation, chunk
        # input_mode: "polar"  -> Psi = softplus(W_A x) * e^{i W_phi x}
        #             "linear" -> Psi = W_r x + i W_i x (same A e^{i phi}, but with mean ~0,
        #                         so the resonator doesn't pile up a big DC component)
        self.input_mode = input_mode
        self.amp = nn.Linear(d_model, d_state, bias=input_mode == "polar")    # A_n(t), or Re
        self.phase = nn.Linear(d_model, d_state, bias=input_mode == "polar")  # phi_n(t), or Im
        lo, hi = tau_init or (tau_min + 0.5, tau_max)
        tau0 = log_uniform(d_state, lo, hi)
        self.tau_bias = nn.Parameter(inv(tau0 - tau_min))
        if adaptive_tau:
            self.tau_proj = nn.Linear(d_model, d_state, bias=False)
            nn.init.zeros_(self.tau_proj.weight)     # start from a fixed tau, the dependence on the input is learned
        if oscillation:
            lam0 = log_uniform(d_state, lam_min + 1.0, lam_max)[torch.randperm(d_state)]
            self.lam_raw = nn.Parameter(inv_softplus(lam0 - lam_min))
        self.out = nn.Linear(2 * d_state, d_model)
        # gates: an input gate (selective write, independent of forgetting) and an output gate.
        # Borrowed from Griffin/RG-LRU (De et al. 2024) and Mamba (Gu & Dao 2023).
        self.gates = gates
        if gates:
            self.in_gate = nn.Linear(d_model, d_state)
            self.out_gate = nn.Linear(d_model, d_model)

        # center: "AC coupling", subtract the per-channel mean from the resonator input
        # (over batch x time; a running mean in eval mode, like BatchNorm without the scaling).
        # Without it the DC part piles up in the long-tau channels into huge offsets and the
        # optimization gets very badly conditioned (we saw cond ~1e9).
        self.center, self.center_momentum = center, center_momentum
        if center:
            self.register_buffer("mean_r", torch.zeros(d_state))
            self.register_buffer("mean_i", torch.zeros(d_state))

    def _center(self, ur, ui):
        """center_mode "batch" (what the 13M model was tested with): in training, the mean of the
        current batch (taken over time, so slightly non-causal with weight 1/(B*T); evaluation is
        strictly causal). "ema": only a running mean of PREVIOUS batches, causal in training too."""
        mode = getattr(self, "center_mode", "batch")
        if self.training and mode == "batch":
            mr, mi = ur.mean((0, 1)), ui.mean((0, 1))
            with torch.no_grad():
                self.mean_r.lerp_(mr.detach(), self.center_momentum)
                self.mean_i.lerp_(mi.detach(), self.center_momentum)
        elif self.training:
            mr, mi = self.mean_r.clone(), self.mean_i.clone()
            with torch.no_grad():
                self.mean_r.lerp_(ur.detach().float().mean((0, 1)), self.center_momentum)
                self.mean_i.lerp_(ui.detach().float().mean((0, 1)), self.center_momentum)
        else:
            mr, mi = self.mean_r, self.mean_i
        return ur - mr, ui - mi

    def tau(self, x):
        z = self.tau_bias
        if self.adaptive_tau:
            z = z + self.tau_proj(x)
        else:
            z = z.expand(*x.shape[:-1], -1)
        if self.tau_param == "exp":
            z = z.clamp(max=12.0)                                # tau <= ~1.6e5, keeps gain from going to 0
        return self.tau_min + self._act(z)

    def wavelength(self):
        if not self.oscillation:
            return None
        return self.lam_min + softplus(self.lam_raw)

    def forward(self, x):
        tau = self.tau(x)                                        # (B,T,N)
        lr = -1.0 / tau
        lam = self.wavelength()
        omega = 2 * math.pi / lam if lam is not None else torch.zeros_like(self.tau_bias)
        gain = torch.sqrt((-torch.expm1(2 * lr)).clamp(min=1e-10))   # sqrt'(0)=inf -> clamp                   # sqrt(1-|a|^2) keeps the amplitude stable
        if self.input_mode == "polar":
            A, phi = softplus(self.amp(x)), self.phase(x)
            ur, ui = gain * A * torch.cos(phi), gain * A * torch.sin(phi)
        else:
            ur, ui = gain * self.amp(x), gain * self.phase(x)
        if self.gates:
            g = torch.sigmoid(self.in_gate(x))
            ur, ui = g * ur, g * ui
        if self.center:
            ur, ui = self._center(ur, ui)
        hr, hi = complex_diag_scan(lr, omega, ur, ui, chunk=self.chunk)
        y = self.out(torch.cat([hr, hi], -1))
        if self.gates:
            y = y * F.silu(self.out_gate(x))
        return y, (hr, hi), tau, lam


class ComplexLinear(nn.Module):
    """Complex-linear map (W_r + i W_i). Keeps global phase invariance."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.wr = nn.Linear(d_in, d_out, bias=False)
        self.wi = nn.Linear(d_in, d_out, bias=False)
        nn.init.normal_(self.wr.weight, std=1 / math.sqrt(2 * d_in))
        nn.init.normal_(self.wi.weight, std=1 / math.sqrt(2 * d_in))

    def forward(self, hr, hi):
        return self.wr(hr) - self.wi(hi), self.wr(hi) + self.wi(hr)


class PhaseAttention(nn.Module):
    """Phase-coherent attention with an internal-time horizon.

    score(t,s) = Re(q_t . conj(k_s)) / sqrt(d)  -  (t - s) / tau_att(t)

    * q and k are complex-linear projections of the resonator state, so the score depends on
      amplitudes and on the phase DIFFERENCE (sum |q||k| cos(dphi)), not on absolute phase.
    * tau_att(t) = tau_min + softplus(b_h + w_h x_t): every query decides for itself how far
      back it looks.
    Closest existing work: RoPE (phase as position), ALiBi (linear distance bias) and the
    Forgetting Transformer (data-dependent forgetting).
    """

    def __init__(self, d_model, d_state, n_heads=4, adaptive_horizon=True,
                 tau_min=1.0, tau_max=1000.0, qk_source="both", free_heads=0, dc=None):
        super().__init__()
        # qk_source: "state" (q,k from the phase state of the resonators), "x" (from the tokens, like a Transformer)
        #            or "both" (complex state part + token part), which is the default.
        # x carries token identity, the phase state carries context and relative position.
        # Global phase invariance holds exactly only for "state".
        self.qk_source = qk_source
        # free_heads: the first n heads have NO distance penalty (they see the whole context and only
        # care about phase coherence). The other heads keep their internal-time horizon.
        self.free_heads = free_heads
        self.prune_k = None          # optional pruning of far keys at evaluation, off by default
        self.last_kept_frac = 1.0
        assert d_model % n_heads == 0
        self.h, self.dh = n_heads, d_model // n_heads
        self.dc = dc or max(1, d_state // n_heads)               # complex dims per head
        self.q = ComplexLinear(d_state, n_heads * self.dc)
        self.k = ComplexLinear(d_state, n_heads * self.dc)
        if qk_source in ("x", "both"):
            self.qx = nn.Linear(d_model, 2 * n_heads * self.dc)
            self.kx = nn.Linear(d_model, 2 * n_heads * self.dc)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.tau_min, self.adaptive = tau_min, adaptive_horizon
        self.hz_bias = nn.Parameter(inv_softplus(log_uniform(n_heads, tau_min + 1.0, tau_max) - tau_min))
        if adaptive_horizon:
            self.hz_proj = nn.Linear(d_model, n_heads, bias=False)
            nn.init.zeros_(self.hz_proj.weight)

    def horizon(self, x):
        z = self.hz_bias
        if self.adaptive:
            z = z + self.hz_proj(x)
        else:
            z = z.expand(*x.shape[:-1], -1)
        return self.tau_min + softplus(z)                      # (B,T,H)

    def forward(self, x, H):
        B, T, _ = x.shape
        hr, hi = H
        # complex RMS norm: |H| -> ~1 per token, phases untouched (phase invariance still holds).
        # Without it the state amplitudes are ~sqrt(2/tau) << 1, scores are ~0 and attention stays uniform.
        rms = torch.sqrt((hr * hr + hi * hi).mean(-1, keepdim=True) + 1e-6)
        hr, hi = hr / rms, hi / rms
        qr, qi = self.q(hr, hi)
        kr, ki = self.k(hr, hi)
        if self.qk_source != "state":
            qxr, qxi = self.qx(x).chunk(2, -1)
            kxr, kxi = self.kx(x).chunk(2, -1)
            if self.qk_source == "x":
                qr, qi, kr, ki = qxr, qxi, kxr, kxi
            else:
                qr, qi, kr, ki = qr + qxr, qi + qxi, kr + kxr, ki + kxi

        def heads(a, d):
            return a.view(B, T, self.h, d).transpose(1, 2)

        q = torch.cat([heads(qr, self.dc), heads(qi, self.dc)], -1)   # Re(q k*) = qr.kr + qi.ki
        k = torch.cat([heads(kr, self.dc), heads(ki, self.dc)], -1)
        v = heads(self.v(x), self.dh)
        tau = self.horizon(x).transpose(1, 2)                      # (B,H,T)
        idx = torch.arange(T, device=x.device, dtype=x.dtype)
        dist = idx[:, None] - idx[None, :]                         # t - s
        bias = -dist / tau[..., None]                              # (B,H,T,T)
        if self.free_heads:
            f = self.free_heads
            bias = torch.cat([torch.zeros_like(bias[:, :f]), bias[:, f:]], 1)
        bias = bias.masked_fill(dist < 0, float("-inf"))
        if self.prune_k is not None:
            # Pruning by the learned horizon: pairs with t-s > k*tau_att(t) have their weight scaled by
            # <= e^{-k}, so we drop them and record how many causal pairs are left
            # (an upper bound on what a local or blocked implementation could save in compute and memory).
            keep = dist[None, None] <= self.prune_k * tau[..., None]
            if self.free_heads:
                keep[:, :self.free_heads] = True                   # free heads are never pruned
            causal = (dist >= 0)
            self.last_kept_frac = (keep & causal).float().sum().item() / (causal.sum().item() * B * self.h)
            bias = bias.masked_fill(~keep, float("-inf"))
        # done by hand instead of F.scaled_dot_product_attention: on one PyTorch 2.2 backend the gradient
        # w.r.t. an attn_mask that requires grad was wrong (up to 1e6x) and the horizon never learned.
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1]) + bias
        y = torch.softmax(scores, dim=-1) @ v
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, d, mult=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, mult * d), nn.GELU(), nn.Linear(mult * d, d))

    def forward(self, x):
        return self.net(x)


class TWIBlock(nn.Module):
    def __init__(self, d_model, d_state, n_heads=4, use_attn=False, rec_kw=None, attn_kw=None):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.rec = TWIRecurrence(d_model, d_state, **(rec_kw or {}))
        self.use_attn = use_attn
        if use_attn:
            self.ln2 = nn.LayerNorm(d_model)
            self.attn = PhaseAttention(d_model, d_state, n_heads, **(attn_kw or {}))
        self.ln3 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model)

    def forward(self, x):
        y, H, _, _ = self.rec(self.ln1(x))
        x = x + y
        if self.use_attn:
            x = x + self.attn(self.ln2(x), H)
        return x + self.mlp(self.ln3(x))


def rope(x, train_ctx=None, yarn=False):
    """Rotary position embedding (Su et al. 2021) on (B,H,T,d).
    For odd d the first 2*(d//2) dims are rotated and the last one is left alone.
    Angles and the rotation are always computed in fp32 (in bf16, positions above 256 come out
    wrong). yarn=True applies YaRN (Peng et al. 2023) for T > train_ctx, at eval time only:
    NTK-by-parts frequency interpolation (alpha=1, beta=32) and temperature 0.1 ln s + 1."""
    B, H, T, d = x.shape
    half = d // 2
    freq = 10000 ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    mscale = 1.0
    if yarn and train_ctx and T > train_ctx:
        s = T / train_ctx
        r = train_ctx * freq / (2 * math.pi)                       # number of turns within the training length
        g = ((r - 1.0) / (32.0 - 1.0)).clamp(0, 1)                 # 0: interpolate, 1: keep
        freq = (1 - g) * freq / s + g * freq
        mscale = 0.1 * math.log(s) + 1.0
    ang = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * freq      # (T,half)
    c, s_ = torch.cos(ang) * mscale, torch.sin(ang) * mscale
    xf = x.float()
    x1, x2, rest = xf[..., :half], xf[..., half:2 * half], xf[..., 2 * half:]
    return torch.cat([x1 * c - x2 * s_, x1 * s_ + x2 * c, rest * mscale], -1).to(x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads=4, use_rope=False):
        super().__init__()
        self.h, self.use_rope = n_heads, use_rope
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.o = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if self.use_rope:
            q, k = rope(q), rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads=4, use_rope=False):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, use_rope)
        self.mlp = MLP(d_model)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))
