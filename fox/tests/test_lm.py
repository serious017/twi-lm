"""LM tests: causality, chunked vs full attention, parameter counts."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lm.model as M  # noqa: E402
from twi.layers import PhaseAttention  # noqa: E402


def small(pos):
    torch.manual_seed(0)
    return M.build(pos, d=48, n_layer=2, n_head=4, d_state=16, ctx=32)


def test_param_matching():
    ref = M.non_emb_params(small("twi"))
    for pos in ("rope", "alibi", "nope"):
        p = M.non_emb_params(small(pos))
        assert abs(p - ref) / ref < 0.03, (pos, p, ref)


def test_causality_all():
    for pos in ("rope", "alibi", "nope", "twi"):
        m = small(pos).eval()
        x = torch.randint(0, 50257, (1, 40))
        y1 = m(x)
        x2 = x.clone(); x2[0, 30:] = torch.randint(0, 50257, (10,))
        y2 = m(x2)
        assert torch.allclose(y1[0, :30], y2[0, :30], atol=1e-4), pos


def test_chunked_equals_full():
    old = M.QCHUNK
    for pos in ("rope", "alibi", "twi"):
        m = small(pos).eval()
        x = torch.randint(0, 50257, (2, 70))
        M.QCHUNK = 1024; y_full = m(x)
        M.QCHUNK = 16; y_chunk = m(x)
        assert torch.allclose(y_full, y_chunk, atol=1e-4), pos
    M.QCHUNK = old


def test_lm_phase_attention_matches_reference():
    torch.manual_seed(0)
    ref = PhaseAttention(32, 16, 4, tau_min=1.0, tau_max=100.0, free_heads=1)
    new = M.LMPhaseAttention(32, 16, 4, tau_min=1.0, tau_max=100.0, free_heads=1)
    new.load_state_dict(ref.state_dict())
    with torch.no_grad():
        ref.hz_proj.weight.normal_(); new.hz_proj.weight.copy_(ref.hz_proj.weight)
    x = torch.randn(2, 25, 32)
    H = (torch.randn(2, 25, 16), torch.randn(2, 25, 16))
    assert torch.allclose(ref(x, H), new(x, H), atol=1e-5)


def test_alibi_bias_sign():
    s = M.alibi_slopes(8)
    assert (s > 0).all() and s[0] > s[-1]


def test_long_eval_finite_and_backward():
    for pos in ("rope", "alibi", "nope", "twi"):
        m = small(pos)
        x = torch.randint(0, 50257, (2, 33))
        m(x[:, :-1], x[:, 1:]).mean().backward()
        with torch.no_grad():
            y = m.eval()(torch.randint(0, 50257, (1, 300)))
        assert torch.isfinite(y).all(), pos


def test_fast_path_matches_reference_cpu():
    # same math: the fused projections give the same output and gradients (fp32, CPU)
    torch.manual_seed(0)
    m = M.build("twi", d=48, n_layer=2, n_head=4, d_state=16, ctx=32)
    with torch.no_grad():                                   # make the "zero" projections active as well
        for b in m.blocks:
            b.rec.tau_proj.weight.normal_(0, 0.1); b.attn.hz_proj.weight.normal_(0, 0.1)
    x = torch.randint(0, 50257, (2, 41))
    res = []
    for fast in (False, True):
        M.USE_FAST = fast
        m.zero_grad()
        loss = m(x[:, :-1], x[:, 1:]).mean()
        loss.backward()
        res.append((loss.item(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}))
    M.USE_FAST = False
    assert abs(res[0][0] - res[1][0]) < 1e-5, res[0][0] - res[1][0]
    for n, g in res[0][1].items():
        assert torch.allclose(g, res[1][1][n], atol=1e-5, rtol=1e-4), n


def test_fast2_matches_reference_cpu():
    # --fast2 (one matmul, final layout) == reference path: output and all gradients (fp32)
    torch.manual_seed(0)
    m = M.build("twi", d=48, n_layer=2, n_head=4, d_state=16, ctx=32)
    with torch.no_grad():
        for b in m.blocks:
            b.rec.tau_proj.weight.normal_(0, 0.1); b.attn.hz_proj.weight.normal_(0, 0.1)
            b.attn.qx.bias.normal_(0, 0.1); b.attn.kx.bias.normal_(0, 0.1); b.attn.v.bias.normal_(0, 0.1)
    x = torch.randint(0, 50257, (2, 41))
    res = []
    for fast, fast2 in ((False, False), (False, True)):
        M.USE_FAST, M.USE_FAST2 = fast, fast2
        m.zero_grad()
        loss = m(x[:, :-1], x[:, 1:]).mean()
        loss.backward()
        res.append((loss.item(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}))
    M.USE_FAST = M.USE_FAST2 = False
    assert abs(res[0][0] - res[1][0]) < 1e-5, res[0][0] - res[1][0]
    assert res[0][1].keys() == res[1][1].keys()
    for n, g in res[0][1].items():
        assert torch.allclose(g, res[1][1][n], atol=1e-5, rtol=1e-4), n


def test_fast2_long_context_cpu():
    # T > 4096 (three position digits): --fast2 == --fast == reference, fp32
    torch.manual_seed(1)
    m = M.build("twi", d=32, n_layer=1, n_head=2, d_state=8, ctx=32).eval()
    with torch.no_grad():
        for b in m.blocks:
            b.attn.hz_proj.weight.normal_(0, 0.1)
    x = torch.randint(0, 50257, (1, 4500))
    outs = []
    with torch.no_grad():
        for fast, fast2 in ((False, False), (True, False), (False, True)):
            M.USE_FAST, M.USE_FAST2 = fast, fast2
            outs.append(m(x))
    M.USE_FAST = M.USE_FAST2 = False
    for o in outs[1:]:
        assert (o - outs[0]).abs().max() < 2e-3, (o - outs[0]).abs().max().item()


def test_fast2_matches_fast_cuda_bf16():
    if not torch.cuda.is_available():
        print("   (preskočeno: nema CUDA)"); return
    torch.manual_seed(0)
    M.QK_DC = 30
    m = M.build("twi", d=1024, n_layer=2, n_head=16, d_state=128, ctx=512).cuda()
    with torch.no_grad():
        for b in m.blocks:
            b.attn.hz_proj.weight.normal_(0, 0.05)
    x = torch.randint(0, 50257, (2, 513), device="cuda")
    outs = []
    for fast, fast2 in ((False, False), (True, False), (False, True)):
        M.USE_FAST, M.USE_FAST2 = fast, fast2
        m.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m(x[:, :-1], x[:, 1:]).mean()
        loss.backward()
        outs.append((loss.item(), torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])))
    M.USE_FAST = M.USE_FAST2 = False
    M.QK_DC = None
    g0 = outs[0][1].float()
    e1 = ((g0 - outs[1][1].float()).norm() / g0.norm()).item()
    e2 = ((g0 - outs[2][1].float()).norm() / g0.norm()).item()
    e12 = ((outs[1][1].float() - outs[2][1].float()).norm() / g0.norm()).item()
    print(f"   gubitak ref {outs[0][0]:.5f} fast {outs[1][0]:.5f} fast2 {outs[2][0]:.5f}")
    print(f"   rel. greska gradijenta vs ref: fast {e1:.2e}  fast2 {e2:.2e};  fast vs fast2 {e12:.2e}")
    for l, _ in outs[1:]:
        assert abs(outs[0][0] - l) < 3e-3, outs[0][0] - l
    # --fast2 must not end up further from the reference than --fast (bf16 noise is the same order)
    assert e2 < 1.5 * e1 + 1e-3


def test_fast2_triton_matches_fast_chunk_cuda():
    # --fast2 + Triton scan (same lr clamp) computes the same function as --fast + the chunked
    # scan. Both fp32 paths are compared against an fp64 reference (--fast in float64). tau close to 1
    # (where the clamp kicks in) is included on purpose. --fast2 must not be further off than --fast.
    if not torch.cuda.is_available():
        print("   (preskočeno: nema CUDA)"); return
    torch.manual_seed(0)
    m = M.build("twi", d=64, n_layer=2, n_head=4, d_state=16, ctx=64).cuda()
    with torch.no_grad():
        for b in m.blocks:
            b.rec.tau_bias[:4] = -6.0                         # tau ~ 1.0025 < 1.067, so the clamp is active
            b.rec.tau_proj.weight.normal_(0, 0.1); b.attn.hz_proj.weight.normal_(0, 0.1)
    x = torch.randint(0, 50257, (4, 129), device="cuda")

    def run(fast, fast2, tri, dbl):
        M.USE_FAST, M.USE_FAST2, M.USE_TRITON_SCAN = fast, fast2, tri
        mm = m.double() if dbl else m.float()
        mm.zero_grad()
        loss = mm(x[:, :-1], x[:, 1:]).mean()
        loss.backward()
        return loss.item(), {n: p.grad.double().clone() for n, p in mm.named_parameters() if p.grad is not None}
    ref = run(True, False, False, True)
    a, b = run(True, False, False, False), run(False, True, True, False)
    m.float()
    M.USE_FAST = M.USE_FAST2 = M.USE_TRITON_SCAN = False
    # (+1e-6 because kx.bias has an analytically zero gradient, softmax ignores a shift of the row)
    err = [max(((g - ref[1][n]).norm() / (ref[1][n].norm() + 1e-6)).item() for n, g in r[1].items())
           for r in (a, b)]
    print(f"   gubitak fp64 {ref[0]:.7f} fast {a[0]:.7f} fast2+triton {b[0]:.7f}")
    print(f"   najveca rel. greska gradijenta vs fp64: fast {err[0]:.2e}  fast2+triton {err[1]:.2e}")
    assert abs(a[0] - ref[0]) < 1e-5 and abs(b[0] - ref[0]) < 1e-5
    assert err[1] < 2 * err[0] + 1e-4, err


def test_fast3_matches_fast2_triton_cuda():
    # --fast3 (fused resonator kernels) computes the same function as --fast2 + Triton scan. Both fp32
    # paths are compared to an fp64 reference, with tau close to 1 (scan clamp) and tz > 12
    # (tau clamp) included. Also checks the running mean used for centering, and eval mode.
    if not torch.cuda.is_available():
        print("   (preskočeno: nema CUDA)"); return
    torch.manual_seed(0)
    m = M.build("twi", d=64, n_layer=2, n_head=4, d_state=16, ctx=64).cuda()
    with torch.no_grad():
        for b in m.blocks:
            b.rec.tau_bias[:4] = -6.0                         # tau ~ 1.0025 < 1.067, so the clamp is active
            b.rec.tau_bias[4:6] = 12.5                        # tz > 12, so clamp(max=12) is active
            b.rec.tau_proj.weight.normal_(0, 0.1); b.attn.hz_proj.weight.normal_(0, 0.1)
    x = torch.randint(0, 50257, (4, 129), device="cuda")
    state = {k: v.clone() for k, v in m.state_dict().items()}

    def run(fast, fast2, fast3, tri, dbl, train=True):
        m.load_state_dict(state)
        M.USE_FAST, M.USE_FAST2, M.USE_FAST3, M.USE_TRITON_SCAN = fast, fast2, fast3, tri
        mm = m.double() if dbl else m.float()
        mm.train(train); mm.zero_grad()
        loss = mm(x[:, :-1], x[:, 1:]).mean()
        if train:
            loss.backward()
        g = {n: p.grad.double().clone() for n, p in mm.named_parameters() if p.grad is not None}
        buf = torch.cat([b.rec.mean_r.double() for b in mm.blocks] + [b.rec.mean_i.double() for b in mm.blocks])
        return loss.item(), g, buf
    ref = run(True, False, False, False, True)
    a, b = run(False, True, False, True, False), run(False, True, True, True, False)
    ev = [run(False, True, f3, True, False, train=False)[0] for f3 in (False, True)]
    m.float(); m.load_state_dict(state); m.train()
    M.USE_FAST = M.USE_FAST2 = M.USE_FAST3 = M.USE_TRITON_SCAN = False
    err = [max(((g - ref[1][n]).norm() / (ref[1][n].norm() + 1e-6)).item() for n, g in r[1].items())
           for r in (a, b)]
    assert set(a[1]) == set(b[1])
    berr = (b[2] - ref[2]).abs().max().item()
    print(f"   gubitak fp64 {ref[0]:.7f} fast2 {a[0]:.7f} fast3 {b[0]:.7f}  (eval {ev[0]:.7f} / {ev[1]:.7f})")
    print(f"   najveca rel. greska gradijenta vs fp64: fast2 {err[0]:.2e}  fast3 {err[1]:.2e}  bafer {berr:.1e}")
    assert abs(a[0] - ref[0]) < 1e-5 and abs(b[0] - ref[0]) < 1e-5 and abs(ev[0] - ev[1]) < 1e-5
    assert err[1] < 2 * err[0] + 1e-4, err
    assert berr < 1e-6


def test_qk_bias_trick_exact():
    # -(t-s)/tau_t folded into q.k gives the same attention as an explicit bias (fp32)
    torch.manual_seed(0)
    B, H, T, D = 2, 4, 300, 10
    q, k = torch.randn(B, H, T, D), torch.randn(B, H, T, D)
    v = torch.randn(B, H, T, 16)
    tau = torch.rand(B, H, T) * 30 + 0.5
    ref = M._ref_core(q, k, v, tau, 1)
    q2, k2, sc = M.qk_bias_augment(q, k, v, tau, 1)
    new = torch.nn.functional.scaled_dot_product_attention(q2, k2, v, is_causal=True, scale=sc)
    assert torch.allclose(ref, new, atol=2e-4), (ref - new).abs().max()


def test_qk_bias_trick_long_bf16():
    # bf16: positions have to stay exact at every length (this used to break for long T)
    for T in (1000, 4096, 4097, 16384, 20000, 40000):
        D = 10
        q = torch.zeros(1, 1, T, D).bfloat16(); k = torch.zeros(1, 1, T, D).bfloat16()
        v = torch.zeros(1, 1, T, 16).bfloat16(); tau = torch.full((1, 1, T), 3.0)
        q2, k2, sc = M.qk_bias_augment(q, k, v, tau, 0)
        r = q2[0, 0, :, D:].float()[0]                               # digit weights (64^k * r)
        s_rec = (k2[0, 0, :, D:].float() * (r / r[r > 0].min())).sum(-1)
        assert torch.equal(s_rec.round().long(), torch.arange(T)), T


def test_kerple_fire():
    # causality, gradients through the bias parameters, parameter count in line with TWI
    torch.manual_seed(0)
    for pos in ("kerple", "fire"):
        m = M.build(pos, d=64, n_layer=2, n_head=4, d_state=32, ctx=64)
        x = torch.randint(0, 50257, (2, 64))
        m.eval(); y1 = m(x); x2 = x.clone(); x2[:, 40:] = 0; y2 = m(x2)
        assert torch.allclose(y1[:, :40], y2[:, :40], atol=1e-5), pos
        m.train(); m(x).float().pow(2).mean().backward()
        a = m.blocks[0].attn
        g = [a.k_r1.grad, a.k_r2.grad] if pos == "kerple" else [a.f_mlp[0].weight.grad, a.f_c.grad, a.f_L.grad]
        assert all(t is not None and torch.isfinite(t).all() and t.abs().sum() > 0 for t in g[:2]), pos
        t = M.non_emb_params(M.build("twi", d=64, n_layer=2, n_head=4, d_state=32, ctx=64))
        assert abs(M.non_emb_params(m) - t) / t < 0.01, pos


def test_fox():
    # FoX: causality, gradient through the gate, parameter count, and bias = log prod f_l (s < l <= t)
    torch.manual_seed(0)
    m = M.build("fox", d=64, n_layer=2, n_head=4, d_state=32, ctx=64)
    x = torch.randint(0, 50257, (2, 64))
    m.eval(); y1 = m(x); x2 = x.clone(); x2[:, 40:] = 0; y2 = m(x2)
    assert torch.allclose(y1[:, :40], y2[:, :40], atol=1e-5)
    m.train(); m(x).float().pow(2).mean().backward()
    g = m.blocks[0].attn.fgate.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    t = M.non_emb_params(M.build("twi", d=64, n_layer=2, n_head=4, d_state=32, ctx=64))
    assert abs(M.non_emb_params(m) - t) / t < 0.01
    a = M.Attention(32, 2, "fox"); xx = torch.randn(1, 6, 32)
    f = torch.sigmoid(a.fgate(xx))[0]                                  # (T, H)
    ref = torch.zeros(2, 6, 6)
    for tq in range(6):
        for sk in range(tq + 1):
            ref[:, tq, sk] = torch.log(f[sk + 1:tq + 1].prod(0)) if tq > sk else 0.0
    cap = {}
    orig = M.chunked_attention
    M.chunked_attention = lambda q, k, v, bias_fn=None: (cap.setdefault("b", bias_fn(0, 6)), orig(q, k, v, bias_fn))[1]
    try:
        a(xx)
    finally:
        M.chunked_attention = orig
    b = cap["b"][0]
    mask = torch.tril(torch.ones(6, 6, dtype=torch.bool))
    assert torch.allclose(b[:, mask], ref[:, mask], atol=1e-5)


def test_flex_matches_reference_cuda():
    if not torch.cuda.is_available():
        print("   (preskočeno: nema CUDA)"); return
    torch.manual_seed(0)
    m = M.build("twi", d=384, n_layer=2, n_head=6, d_state=128, ctx=512).cuda()   # real head dims
    x = torch.randint(0, 50257, (2, 200), device="cuda")   # 199 is not a multiple of 128 (on purpose)
    outs = []
    for flex in (False, True):
        M.USE_FLEX = flex
        m.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m(x[:, :-1], x[:, 1:]).mean()
        loss.backward()
        outs.append((loss.item(), torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])))
    M.USE_FLEX = False
    assert abs(outs[0][0] - outs[1][0]) < 2e-3, outs[0][0] - outs[1][0]
    g0, g1 = outs[0][1].float(), outs[1][1].float()
    assert (g0 - g1).norm() / g0.norm() < 2e-2, ((g0 - g1).norm() / g0.norm()).item()


def test_fast_matches_reference_cuda_bf16():
    if not torch.cuda.is_available():
        print("   (preskočeno: nema CUDA)"); return
    torch.manual_seed(0)
    m = M.build("twi", d=384, n_layer=2, n_head=6, d_state=128, ctx=512).cuda()
    with torch.no_grad():
        for b in m.blocks:
            b.attn.hz_proj.weight.normal_(0, 0.05)
    x = torch.randint(0, 50257, (2, 1025), device="cuda")
    outs = []
    for fast in (False, True):
        M.USE_FAST = fast
        m.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m(x[:, :-1], x[:, 1:]).mean()
        loss.backward()
        outs.append((loss.item(), torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])))
    M.USE_FAST = False
    assert abs(outs[0][0] - outs[1][0]) < 3e-3, outs[0][0] - outs[1][0]
    g0, g1 = outs[0][1].float(), outs[1][1].float()
    assert (g0 - g1).norm() / g0.norm() < 2e-2, ((g0 - g1).norm() / g0.norm()).item()


def test_scan_backward_math():
    # hand-derived scan gradient == autograd (float64)
    from lm.triton_scan import scan_fwd_ref, scan_bwd_ref
    torch.manual_seed(0)
    B, T, N = 2, 37, 5
    lr = (-(torch.rand(B, T, N, dtype=torch.float64) * 0.9 + 0.01)).requires_grad_()
    w = (torch.rand(N, dtype=torch.float64) * 3).requires_grad_()
    ur = torch.randn(B, T, N, dtype=torch.float64, requires_grad=True)
    ui = torch.randn(B, T, N, dtype=torch.float64, requires_grad=True)
    hr, hi = scan_fwd_ref(lr, w, ur, ui)
    gr, gi = torch.randn_like(hr), torch.randn_like(hi)
    (hr * gr + hi * gi).sum().backward()
    d = scan_bwd_ref(lr.detach(), w.detach(), hr.detach(), hi.detach(), gr, gi)
    for a, b in zip(d, (lr.grad, w.grad, ur.grad, ui.grad)):
        assert torch.allclose(a, b, atol=1e-10), (a - b).abs().max()


def test_carry_matrix_exact():
    import twi.scan as S
    torch.manual_seed(1)
    B, T, N = 2, 300, 8
    lr = -(torch.rand(B, T, N, dtype=torch.float64) * 0.9 + 1e-4)
    w = torch.rand(N, dtype=torch.float64) * 3
    ur, ui = torch.randn(B, T, N, dtype=torch.float64), torch.randn(B, T, N, dtype=torch.float64)
    ref = S.complex_diag_scan_ref(lr, w, ur, ui)
    S.CARRY_MATRIX = True
    try:
        new = S.complex_diag_scan(lr, w, ur, ui)
    finally:
        S.CARRY_MATRIX = False
    assert torch.allclose(ref[0], new[0], atol=1e-10) and torch.allclose(ref[1], new[1], atol=1e-10)


def test_triton_scan_cuda():
    if not torch.cuda.is_available():
        print("   (preskočeno: nema CUDA)"); return
    from lm.triton_scan import fused_scan
    import twi.scan as S
    torch.manual_seed(0)
    B, T, N = 4, 512, 128
    mk = lambda *sh: torch.randn(*sh, device="cuda")
    lr = (-(torch.rand(B, T, N, device="cuda") * 0.9 + 1e-3)).requires_grad_()
    w = (torch.rand(N, device="cuda") * 3).requires_grad_()
    ur, ui = mk(B, T, N).requires_grad_(), mk(B, T, N).requires_grad_()
    gr, gi = mk(B, T, N), mk(B, T, N)
    outs = []
    for f in (lambda: S.complex_diag_scan(lr, w, ur, ui, chunk=32), lambda: fused_scan(lr, w, ur, ui)):
        for p in (lr, w, ur, ui):
            p.grad = None
        hr, hi = f()
        (hr * gr + hi * gi).sum().backward()
        outs.append([hr.detach(), hi.detach(), lr.grad.clone(), w.grad.clone(), ur.grad.clone(), ui.grad.clone()])
    for a, b in zip(*outs):
        rel = ((a - b).norm() / a.norm()).item()
        assert rel < 1e-4, rel


def test_rope_bf16_precision():
    from twi.layers import rope
    torch.manual_seed(0)
    x = torch.randn(1, 2, 4096, 64)
    a, b = rope(x), rope(x.bfloat16()).float()
    assert ((a - b).norm() / a.norm()).item() < 0.01


def test_hybrid_and_yarn():
    torch.manual_seed(0)
    m = M.build("hybrid", d=64, n_layer=2, n_head=2, d_state=16, ctx=64).eval()
    x = torch.randint(0, 50257, (1, 257))
    l0 = m(x[:, :-1], x[:, 1:]).mean()
    m.set_yarn(True)
    l1 = m(x[:, :-1], x[:, 1:]).mean()
    assert torch.isfinite(l0) and torch.isfinite(l1) and abs(l0.item() - l1.item()) > 1e-6
    m.set_yarn(False)
    y = m(x[:, :64])
    x2 = x.clone(); x2[0, 40] = 7
    assert torch.allclose(m(x2[:, :64])[:, :40], y[:, :40], atol=1e-5)    # causality


def test_ema_center_strictly_causal_in_training():
    torch.manual_seed(0)
    m = small("twi"); m.set_center("ema"); m.train()
    for b in m.blocks:                       # non-zero running means
        b.rec.mean_r.normal_(); b.rec.mean_i.normal_()
    x = torch.randint(0, 50257, (1, 40))
    st = {k: v.clone() for k, v in m.state_dict().items()}
    y1 = m(x)
    m.load_state_dict(st)
    x2 = x.clone(); x2[0, 30:] = torch.randint(0, 50257, (10,))
    y2 = m(x2)
    assert torch.allclose(y1[0, :30], y2[0, :30], atol=1e-4)


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); n += 1; print("OK ", k)
    print(f"{n} testova prošlo")
