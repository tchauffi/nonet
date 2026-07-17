"""Figure: verifier-guided restart scaling on Sudoku-Extreme
(paper/figures/kcurve.pdf), from paper/results/extreme_restart_kcurve.json
(zero-shot 1.28M checkpoint, n=8,192) plus the in-distribution 7.4M point.

Run from the repo root: uv run --with matplotlib python paper/fig_kcurve.py
"""
import json

import matplotlib.pyplot as plt

INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e1e0d9"
BLUE = "#2a78d6"
RAMP = ["#9ec5f4", "#5598e7", "#1c5cab"]   # rating bands, easy -> hard

curve = json.load(open("paper/results/extreme_restart_kcurve.json"))
ks = [c["k"] for c in curve]

fig, ax = plt.subplots(figsize=(4.6, 2.9), dpi=200)
ax.set_xscale("log", base=2)

for ref, lab in [(0.55, "HRM 27M (in-distribution, reported)"),
                 (0.874, "TRM 5M (in-distribution, reported)")]:
    ax.axhline(ref, color=INK2, linewidth=0.7, linestyle=(0, (1, 2)))
    ax.text(1.03, ref + 0.015, lab, fontsize=6.5, color=INK2)

series = [("overall", INK, 1.8, "overall"),
          ("r<=2", RAMP[0], 1.2, "rating $\\leq$2"),
          ("r3-9", RAMP[1], 1.2, "rating 3–9"),
          ("r10+", RAMP[2], 1.2, "rating 10+")]
for key, color, lw, lab in series:
    ys = [c[key] for c in curve]
    ax.plot(ks, ys, color=color, linewidth=lw, marker="o", markersize=2.5)
    ax.text(ks[-1] * 1.12, ys[-1], lab, fontsize=7, color=color, va="center")

ax.scatter([32], [0.665], marker="D", s=22, color=BLUE, zorder=5)
ax.text(32, 0.695, "7.4M, trained\non Extreme", fontsize=6.5, color=BLUE,
        ha="center", va="bottom")

ax.set_xlim(0.92, 130)
ax.set_ylim(0, 1.0)
ax.set_xticks([1, 2, 4, 8, 16, 32, 64], ["1", "2", "4", "8", "16", "32", "64"])
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("sampled attempts $k$ (verifier accepts first valid)",
              fontsize=8.5, color=INK)
ax.set_ylabel("Sudoku-Extreme solved", fontsize=8.5, color=INK)
ax.grid(True, axis="y", color=GRID, linewidth=0.6)
ax.tick_params(colors=INK2, labelsize=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(INK2)
ax.set_axisbelow(True)

fig.tight_layout(pad=0.4)
fig.savefig("paper/figures/kcurve.pdf", bbox_inches="tight")
fig.savefig("paper/figures/kcurve.png", bbox_inches="tight")
print("wrote paper/figures/kcurve.{pdf,png}")
