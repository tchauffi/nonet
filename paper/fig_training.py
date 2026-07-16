"""Figure: entropy-floor plateau and breakout (paper/figures/training_dynamics.pdf).

Left: train loss for the default 1.28M model and the old ~50M model (which was
still on the plateau when its run was stopped at 3.5k steps), log-x, with the
entropy floor ln(9) marked. Right: masked-cell accuracy for the 1.28M run,
showing the same transition from the 1/9 floor.

Run from the repo root: uv run python paper/fig_training.py
"""
import math
import os

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUN_SMALL = "runs/20260629-084338"   # 128/4/4, 1.28M params, 50k steps (released model)
RUN_BIG = "runs/20260629-074840"     # 512/8/12, ~50M params, stopped at 3.5k steps

INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e1e0d9"
BLUE = "#2a78d6"   # series 1: 1.28M
GREEN = "#008300"  # series 2: ~50M


def scalars(run, tag):
    ea = EventAccumulator(run)
    ea.Reload()
    pts = ea.Scalars(tag)
    return [p.step for p in pts], [p.value for p in pts]


def style(ax):
    ax.set_xscale("log")
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.set_axisbelow(True)


def main():
    steps_s, loss_s = scalars(RUN_SMALL, "train/loss")
    steps_b, loss_b = scalars(RUN_BIG, "train/loss")
    steps_a, acc = scalars(RUN_SMALL, "train/cell_acc")

    # step 0 breaks the log axis; start at the first logged nonzero step
    steps_s, loss_s = steps_s[1:], loss_s[1:]
    steps_b, loss_b = steps_b[1:], loss_b[1:]
    steps_a, acc = steps_a[1:], acc[1:]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.5), dpi=200)

    floor = math.log(9)
    ax1.axhline(floor, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax1.text(60, floor + 0.06, "entropy floor  ln 9", fontsize=7.5, color=INK2)
    ax1.plot(steps_b, loss_b, color=GREEN, linewidth=1.4, label="512/8/12  (~50M)")
    ax1.plot(steps_s, loss_s, color=BLUE, linewidth=1.4, label="128/4/4  (1.28M, default)")
    ax1.annotate("breakout\n~1.4k steps", xy=(1500, 1.85), xytext=(210, 1.15),
                 fontsize=7.5, color=INK,
                 arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.7))
    ax1.text(3600, 2.03, "still on the plateau\nwhen stopped", fontsize=7.5,
             color=GREEN, ha="left", va="top")
    ax1.set_xlim(50, 60000)
    ax1.set_ylim(0, 2.45)
    ax1.set_xlabel("training step", fontsize=8.5, color=INK)
    ax1.set_ylabel("train loss (masked CE)", fontsize=8.5, color=INK)
    ax1.legend(fontsize=7.5, frameon=False, loc="lower left", handlelength=1.6)
    style(ax1)

    ax2.axhline(1 / 9, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax2.text(60, 1 / 9 + 0.025, "chance  1/9", fontsize=7.5, color=INK2)
    ax2.plot(steps_a, acc, color=BLUE, linewidth=1.4)
    ax2.set_xlim(50, 60000)
    ax2.set_ylim(0, 1.02)
    ax2.set_xlabel("training step", fontsize=8.5, color=INK)
    ax2.set_ylabel("masked-cell accuracy (train)", fontsize=8.5, color=INK)
    style(ax2)

    fig.tight_layout(pad=0.4, w_pad=1.2)
    os.makedirs("paper/figures", exist_ok=True)
    fig.savefig("paper/figures/training_dynamics.pdf", bbox_inches="tight")
    fig.savefig("paper/figures/training_dynamics.png", bbox_inches="tight")
    print("wrote paper/figures/training_dynamics.{pdf,png}")


if __name__ == "__main__":
    main()
