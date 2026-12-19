"""Figures 14 (ablations) and 15 (passkey) of the paper. Numbers are taken from results/ablations
and results/passkey.

    python scripts/figures_ablation_passkey.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
C = dict(TWI="#257de0", ALiBi="#f47230", KERPLE="#00b894")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
                     "savefig.dpi": 300, "mathtext.fontset": "cm", "savefig.bbox": "tight"})

# ------------------------------------------------------------- 14: ablations, 13M seed 1, % worse than full TWI
full = (67.50, 64.98)
rows = [("no phase ($\\omega=0$)", 69.62, 77.17), ("no horizon", 68.57, 96.63),
        ("token-independent $\\tau$", 69.13, 66.09), ("no state in $q,k$", 69.00, 65.21),
        ("resonator + ALiBi", 70.30, 65.44), ("no free head", 67.90, 63.74), ("ALiBi (reference)", 71.52, 66.27)]
names = [r[0] for r in rows]
d512 = [100 * (r[1] - full[0]) / full[0] for r in rows]
d8k = [100 * (r[2] - full[1]) / full[1] for r in rows]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
y = np.arange(len(rows))[::-1]
for ax, d, t in [(axs[0], d512, "$L=512$"), (axs[1], d8k, "$L=8192$")]:
    cols = ["#9aa5b1" if n.startswith("ALiBi") else C["TWI"] for n in names]
    ax.barh(y, d, color=cols, height=0.62, edgecolor="white", linewidth=2, zorder=3)
    ax.set_axisbelow(True)
    ax.axvline(0, color=INK2, lw=0.8)
    for yi, v in zip(y, d):
        ax.text(max(v, 0) + 0.6, yi, f"{v:+.1f}%".replace("-", "−"), va="center", ha="left",
                fontsize=8, color=INK)
    ax.set_title(t, fontsize=9, color=INK)
    ax.set_xlabel("test perplexity vs. full TWI (%)")
    ax.grid(axis="y", visible=False)
    lo, hi = min(d), max(d)
    ax.set_xlim(min(-3, lo - 1.5), hi * 1.25 + 2)
axs[0].set_yticks(y)
axs[0].set_yticklabels(names)
fig.tight_layout()
fig.savefig(f"{OUT}/14.png")
plt.close(fig)

# ------------------------------------------------------------- 15: passkey mean log p per key token
L = [1024, 2048, 4096, 8192, 16384, 32768]
p350 = dict(TWI=[-4.90, -6.87, -8.09, -8.47, -9.90], ALiBi=[-4.57, -8.61, -9.74, -9.40, -10.41],
            KERPLE=[-1.65, -4.71, -7.98, -8.69, -9.75])
p125 = dict(TWI=[-5.85, -6.75, -8.07, -9.22, -10.16, -10.91], ALiBi=[-6.94, -9.75, -11.02, -10.76, -11.70, -12.05])
MK = dict(TWI="o", ALiBi="s", KERPLE="^")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
for ax, P, t in [(axs[0], p350, "(a) 350M"), (axs[1], p125, "(b) 125M")]:
    for k, v in P.items():
        ls = "--" if k == "KERPLE" else "-"
        ax.plot(L[:len(v)], v, ls, marker=MK[k], color=C[k], label=k + (" (1 seed)" if k == "KERPLE" else ""),
                markeredgecolor="white", markeredgewidth=1.2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(L[:len(max(P.values(), key=len))])
    ax.set_xticklabels([f"{x // 1024}k" for x in L[:len(max(P.values(), key=len))]])
    ax.set_xlabel("context length $L$ (tokens)")
    ax.set_title(t, fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=8, loc="lower left")
axs[0].set_ylabel("mean log $p$ per key token")
fig.tight_layout()
fig.savefig(f"{OUT}/15.png")
plt.close(fig)
print("ok")
