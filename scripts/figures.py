"""Figures 2, 3 and 6-13 of the paper. Curves are read from the training logs in results/,
summary numbers are the ones in the paper tables.

    python scripts/figures.py

Figures 3 and 12 need the resonator statistics of the 125M model, run scripts/qstats.py first
(it needs the checkpoint and writes /tmp/qstats_125m.json).
"""
import json, math, re, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = "figures"
LOG = "results"
QS = "/tmp/qstats_125m.json"
os.makedirs(OUT, exist_ok=True)

C = dict(TWI="#257de0", ALiBi="#f47230", KERPLE="#00b894", FIRE="#f2a600", RoPE="#ee7fac",
         YaRN="#008a17", FoX="#6a4ce2")
MK = dict(TWI="o", ALiBi="s", KERPLE="^", FIRE="v", RoPE="D", YaRN="P", FoX="X")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
                     "savefig.dpi": 300, "mathtext.fontset": "cm", "savefig.bbox": "tight"})


def save(fig, n):
    fig.savefig(f"{OUT}/{n}.png")
    plt.close(fig)


def vals(path):
    """(step, val_ppl, train_clock_s) from a training log."""
    out = []
    for ln in open(path):
        m = re.search(r"step (\d+) train [\d.]+ val [\d.]+ ppl ([\d.]+) \((\d+)s, trening-sat (\d+)s\)", ln)
        if m:
            out.append((int(m[1]), float(m[2]), int(m[4])))
    return np.array(out)


# ---------------------------------------------------------------- schema helpers
def box(ax, x, y, w, h, text, fc="#f4f8fd", ec=C["TWI"], fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x0, y0, x1, y1, col=INK2, style="-|>"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=10, color=col, lw=1.1))


def schema_ax(w=7.2, h=4.2):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax


# ---------------------------------------------------------------- 2: impulse responses
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
k = np.arange(0, 120)
for ax, (tau, lam) in zip(axs, [(8, 16), (40, 16), (200, 60)]):
    env = np.exp(-k / tau) * np.sqrt(1 - np.exp(-2 / tau))
    resp = env * np.cos(2 * np.pi * k / lam)
    ax.plot(k, resp / env[0], color=C["TWI"], lw=1.6)
    ax.plot(k, env / env[0], color=INK2, lw=1, ls="--")
    ax.plot(k, -env / env[0], color=INK2, lw=1, ls="--")
    q = lam / tau
    ax.set_title(f"$\\tau={tau}$, $\\lambda={lam}$, $q={q:.2f}$, $Q={math.pi / q:.1f}$", fontsize=8.5)
    ax.set_xlabel("lag $k$ (tokens)")
axs[0].set_ylabel("normalized response")
fig.tight_layout()
save(fig, 2)

# ---------------------------------------------------------------- 3: distance penalties
qs = json.load(open(QS))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
dist = np.arange(0, 2049)
slopes = [2 ** (-8 * (i + 1) / 12) for i in range(12)]
ax = axs[0]
for i, m in enumerate(slopes[::3]):
    ax.plot(dist, -m * dist, color=C["ALiBi"], lw=1.3, label="ALiBi (fixed slope per head)" if i == 0 else None)
for i, m in enumerate(slopes[::3]):
    ax.plot(dist, -np.log1p(m * dist), color=C["KERPLE"], lw=1.3, ls="--",
            label="KERPLE-log ($r_1{=}1$, init)" if i == 0 else None)
ax.set_ylim(-14, 0.5); ax.set_xlim(0, 2048)
ax.set_xlabel("distance $t-s$ (tokens)"); ax.set_ylabel("additive bias")
ax.set_title("(a) content-independent penalties", fontsize=8.5)
ax.legend(fontsize=7, loc="lower right")
ax = axs[1]
layer = "6"
p10, med, p90 = (np.array(qs[layer][k_]) for k_ in ("att_tau_p10", "att_tau_med", "att_tau_p90"))
order = np.argsort(med)[1:][::2]       # skip the free head, show every second head
for j, h in enumerate(order):
    ax.fill_between(dist, -dist / p10[h], -dist / p90[h], color=C["TWI"], alpha=0.18, lw=0)
    ax.plot(dist, -dist / med[h], color=C["TWI"], lw=1.3, label="TWI, measured horizons" if j == 0 else None)
ax.set_ylim(-14, 0.5); ax.set_xlim(0, 2048)
ax.set_xlabel("distance $t-s$ (tokens)")
ax.set_title("(b) TWI, $-(t-s)/\\tau_{\\mathrm{att}}(t)$, 125M, layer 7", fontsize=8.5)
ax.legend(fontsize=7, loc="lower left")
fig.tight_layout()
save(fig, 3)

# ---------------------------------------------------------------- 6: 125M equal-time, all models
L = [512, 1024, 4096, 8192]
d125 = {"TWI": [44.23, 42.43, 41.77, 41.89], "ALiBi": [45.29, 43.29, 42.33, 42.18],
        "KERPLE": [45.72, 43.53, 42.11, 42.20], "FoX": [47.26, 45.01, 43.28, 42.99],
        "FIRE": [48.66, 46.48, 50.41, 61.06], "RoPE": [45.84, 54.99, 244.45, 566.38],
        "YaRN": [45.84, 44.40, 47.52, 51.31]}
lab = {"YaRN": "RoPE+YaRN"}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
for ax, names, ttl in [(axs[0], ["TWI", "ALiBi", "KERPLE", "FoX", "FIRE", "RoPE", "YaRN"], "(a) all models (log scale)"),
                       (axs[1], ["TWI", "ALiBi", "KERPLE", "FoX"], "(b) the four that extrapolate")]:
    for n in names:
        ax.plot(L, d125[n], marker=MK[n], color=C[n], label=lab.get(n, n),
                ls="--" if n == "YaRN" else "-", lw=1.8)
    ax.set_xscale("log", base=2); ax.set_xticks(L); ax.set_xticklabels([str(x) for x in L])
    ax.set_xlabel("evaluation length $L$ (training length 512)"); ax.set_title(ttl, fontsize=8.5)
axs[0].set_yscale("log"); axs[0].set_ylabel("test perplexity")
axs[0].legend(fontsize=7, ncol=2, loc="upper left")
axs[1].legend(fontsize=7, loc="upper right")
fig.tight_layout()
save(fig, 6)

# ---------------------------------------------------------------- 7: 125M val by step (equal steps)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
runs = {"TWI": ["log_twi_125m.txt", "log_twi_125m_s2.txt"], "ALiBi": ["log_alibi_125m.txt", "log_alibi_125m_s2.txt"],
        "RoPE": ["log_rope_125m.txt"]}
cur = {}
for n, fs in runs.items():
    for i, f in enumerate(fs):
        v = vals(f"{LOG}/fineweb_equal_steps/{f}")
        v = v[v[:, 0] >= 2000]
        cur[(n, i)] = v
        axs[0].plot(v[:, 0] / 1000, v[:, 1], color=C[n], lw=1.5, ls="-" if i == 0 else ":",
                    label=f"{n} seed {i + 1}")
axs[0].set_yscale("log"); axs[0].set_yticks([40, 50, 60, 80, 100, 150]); axs[0].set_yticklabels(["40", "50", "60", "80", "100", "150"]); axs[0].minorticks_off(); axs[0].set_xlabel("optimizer step (thousands)"); axs[0].set_ylabel("validation perplexity")
axs[0].set_title("(a) 125M, equal number of steps", fontsize=8.5); axs[0].legend(fontsize=7)
for i in range(2):
    a, t = cur[("ALiBi", i)], cur[("TWI", i)]
    s = np.intersect1d(a[:, 0], t[:, 0])
    ga = np.array([a[a[:, 0] == x][0, 1] for x in s]); gt = np.array([t[t[:, 0] == x][0, 1] for x in s])
    axs[1].plot(s / 1000, 100 * (ga - gt) / ga, color=C["TWI"], ls="-" if i == 0 else ":", lw=1.6,
                label=f"seed {i + 1}")
axs[1].axhline(0, color=INK2, lw=0.8)
axs[1].set_xlabel("optimizer step (thousands)"); axs[1].set_ylabel("TWI advantage over ALiBi (%)")
axs[1].set_title("(b) relative validation gap", fontsize=8.5); axs[1].legend(fontsize=7)
fig.tight_layout()
save(fig, 7)

# ---------------------------------------------------------------- 8: advantage vs scale
def adv(a, t):
    return 100 * (a - t) / a
scales = ["13M", "31M", "125M", "350M"]
time512 = [adv(70.33, 67.23), adv(65.07, 63.51), adv(45.29, 44.23), None]
time8k = [adv(64.98, 64.87), adv(60.31, 59.87), adv(42.18, 41.89), None]
step512 = [adv(71.52, 67.50), adv(67.81, 64.13), adv((46.48 + 46.57) / 2, (44.35 + 44.77) / 2)]
step8k = [adv(66.27, 64.98), adv(62.89, 60.41), adv((43.31 + 43.26) / 2, (41.93 + 42.31) / 2)]
# 350M, mean of two seeds, 512/1024/4096/8192 (paper table)
A350 = {"twi": [23.24, 22.16, 21.72, 21.72], "alibi": [23.13, 22.065, 22.28, 22.365]}
fig, ax = plt.subplots(figsize=(4.6, 2.9))
x = np.arange(4)
if A350:
    time512[3] = adv(A350["alibi"][0], A350["twi"][0]); time8k[3] = adv(A350["alibi"][3], A350["twi"][3])
xs = [i for i in range(4) if time512[i] is not None]
ax.plot(xs, [time512[i] for i in xs], marker="o", color=C["TWI"], label="equal time, $L=512$")
ax.plot(xs, [time8k[i] for i in xs], marker="o", color=C["TWI"], ls="--", label="equal time, $L=8192$")
ax.plot(range(3), step512, marker="s", color=INK2, label="equal steps, $L=512$")
ax.plot(range(3), step8k, marker="s", color=INK2, ls="--", label="equal steps, $L=8192$")
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(scales); ax.set_xlabel("non-embedding parameters")
ax.set_ylabel("TWI advantage over ALiBi (%)"); ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
save(fig, 8)

# ---------------------------------------------------------------- 9: crossover
fig, ax = plt.subplots(figsize=(4.6, 2.8))
ax.plot([1.25, 3.8, 8.5], [-1.75, 2.15, 4.41], marker="o", color=C["TWI"], label="13M")
ax.plot([0.45, 1.45, 2.9], [-5.12, -0.25, 2.40], marker="s", color=C["ALiBi"], label="31M")
ax.axhline(0, color=INK, lw=0.8)
ax.axvspan(1.5, 2.0, color=GRID, alpha=0.8, lw=0)
ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 4, 8]); ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
ax.set_xlabel("training tokens per parameter"); ax.set_ylabel("TWI advantage at $L=512$ (%)")
ax.text(1.73, 3.6, "crossover", ha="center", fontsize=7.5, color=INK2)
ax.legend(fontsize=7, loc="lower right")
save(fig, 9)

# ---------------------------------------------------------------- 10: LR sweep
lrs = [5e-4, 1e-3, 2e-3, 3e-3]
tw = [[69.53, 65.35], [64.13, 60.41], [63.58, 60.23], [65.48, 62.39]]
al = [[71.48, 66.79], [67.81, 62.89], [67.45, 62.78], [68.45, 64.08]]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), sharex=True)
for j, (ax, Ltxt) in enumerate(zip(axs, ["$L=512$", "$L=8192$"])):
    ax.plot(lrs, [r[j] for r in tw], marker="o", color=C["TWI"], label="TWI")
    ax.plot(lrs, [r[j] for r in al], marker="s", color=C["ALiBi"], label="ALiBi")
    ax.set_xscale("log"); ax.set_xticks(lrs); ax.set_xticklabels(["5e-4", "1e-3", "2e-3", "3e-3"]); ax.minorticks_off()
    ax.set_xlabel("peak learning rate"); ax.set_title(f"31M, 11,000 steps, {Ltxt}", fontsize=8.5)
axs[0].set_ylabel("test perplexity"); axs[0].legend(fontsize=7)
fig.tight_layout()
save(fig, 10)

# ---------------------------------------------------------------- 11: 350M
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
r350 = {"TWI s1": f"{LOG}/a100_350m_fast3/log_twi_s1.txt",
        "TWI s2": f"{LOG}/a100_350m_fast3/log_twi_s2.txt",
        "ALiBi s1": f"{LOG}/a100_350m/log_alibi_s1.txt",
        "ALiBi s2": f"{LOG}/a100_350m/log_alibi_s2.txt",
        "KERPLE s1": f"{LOG}/a100_350m/log_kerple_s1.txt"}
ref = vals(r350["ALiBi s1"]); ref = ref[ref[:, 0] >= 3000]
for n, f in r350.items():
    if n == "ALiBi s1":
        continue
    v = vals(f); v = v[v[:, 0] >= 3000]
    if len(v) < 3:
        continue
    g = np.linspace(max(v[0, 2], ref[0, 2]), min(v[-1, 2], ref[-1, 2]), 200)
    a = np.interp(g, ref[:, 2], ref[:, 1]); b = np.interp(g, v[:, 2], v[:, 1])
    base = n.split()[0]
    axs[0].plot(g / 3600, 100 * (a - b) / a, color=C[base], ls="-" if n.endswith("s1") else ":", lw=1.5, label=n)
axs[0].axhline(0, color=INK, lw=0.8)
axs[0].set_xlabel("training wall-clock (hours, A100)"); axs[0].set_ylabel("val. advantage over ALiBi s1 (%)")
axs[0].set_title("(a) 350M, same clock, $T=26{,}100$ s", fontsize=8.5); axs[0].legend(fontsize=7)
twi350 = np.array([[23.26, 22.18, 21.73, 21.71], [23.22, 22.14, 21.71, 21.73]]).mean(0)
ali350 = np.array(A350["alibi"]) if A350 else np.array([23.13, 22.06, 21.85, 21.83])
ker350 = [23.32, 22.20, 29.35, 40.75]
axs[1].plot(L, twi350, marker="o", color=C["TWI"], label="TWI (mean of 2 seeds)")
axs[1].plot(L, ali350, marker="s", color=C["ALiBi"], label="ALiBi (mean of 2 seeds)" if A350 else "ALiBi (seed 1)")
axs[1].plot(L, ker350, marker="^", color=C["KERPLE"], label="KERPLE (seed 1)")
axs[1].set_ylim(21.3, 24.0)
axs[1].set_xscale("log", base=2); axs[1].set_xticks(L); axs[1].set_xticklabels([str(x) for x in L])
axs[1].set_xlabel("evaluation length $L$"); axs[1].set_ylabel("test perplexity")
axs[1].set_title("(b) test perplexity after training", fontsize=8.5)
axs[1].legend(fontsize=7)
fig.tight_layout()
save(fig, 11)

# ---------------------------------------------------------------- 12: learned dynamics
allt = np.concatenate([qs[k_]["tau_med_per_ch"] for k_ in qs])
alll = np.concatenate([qs[k_]["lam"] for k_ in qs])
allq = np.concatenate([qs[k_]["q_med_per_ch"] for k_ in qs])
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
axs[0].hist(np.log10(allt), bins=40, color=C["TWI"], rwidth=0.85)
axs[0].set_xlabel("$\\log_{10}$ median $\\tau_n$ (tokens)"); axs[0].set_ylabel("channels")
axs[0].set_title("(a) memory time constants", fontsize=8.5)
axs[1].hist(np.log10(alll), bins=40, color=C["TWI"], rwidth=0.85)
axs[1].set_xlabel("$\\log_{10}\\lambda_n$ (tokens)"); axs[1].set_title("(b) oscillation periods", fontsize=8.5)
axs[2].hist(np.log10(np.clip(allq, 1e-4, None)), bins=40, color=C["TWI"], rwidth=0.85)
axs[2].axvline(np.log10(math.pi), color=INK, lw=1, ls="--")
axs[2].text(np.log10(math.pi) - 0.1, axs[2].get_ylim()[1] * 0.9, "$Q=1$", ha="right", fontsize=7.5)
axs[2].set_xlabel("$\\log_{10}$ median $q_n=\\lambda_n/\\tau_n$"); axs[2].set_title("(c) inverse quality factor", fontsize=8.5)
for a in axs:
    a.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, 12)

# ---------------------------------------------------------------- 13: efficiency
fig, ax = plt.subplots(figsize=(4.8, 2.4))
rows = [("ALiBi", 67.5, 12.0, 13.6, 93.3), ("TWI fast2", 75.3, 5.1, 17.8, 98.3), ("TWI fast3", 75.4, 5.1, 16.7, 97.2)]
cols = [("GEMM", "#84b9f3"), ("attention", C["TWI"]), ("other", "#0f4a96")]
for i, r in enumerate(rows):
    left = 0
    for j, (nm, cc) in enumerate(cols):
        ax.barh(i, r[1 + j] - 0.4, left=left, color=cc, height=0.55, label=nm if i == 0 else None)
        left += r[1 + j]
    ax.text(left + 1, i, f"{r[4]:.1f} ms ({r[4] / 93.3:.3f}x)", va="center", fontsize=7.5, color=INK)
ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5); ax.invert_yaxis(); ax.tick_params(axis="x", labelsize=8.5)
ax.set_xlabel("one 350M block, forward + backward (ms)", fontsize=8.5); ax.set_xlim(0, 125)
ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
ax.grid(axis="y", visible=False)
save(fig, 13)
print("done", sorted(os.listdir(OUT)))
