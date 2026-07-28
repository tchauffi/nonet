"""Figure: specialist vs generalist (paper/figures/llm_comparison.pdf).

Left: bar chart of puzzles solved (valid_sudoku) per difficulty band,
SudokuDiT vs Gemma 4 31B, from the benchmark JSONL. Right: the token-budget
scaling curve -- puzzles the LLM solves as a function of the thinking-token
cap, by censoring: a puzzle solved with N generated tokens fails under any
cap below N (a truncated thinking model emits no final grid), so one
generous-budget run yields the whole curve. It saturates at the observed
solve count well below the specialist's 24/24: past ~18k tokens the
remaining failures are not budget-limited.

Run from the repo root:
    uv run --with matplotlib python paper/fig_llm.py
"""
import json

import matplotlib.pyplot as plt

RESULTS = "paper/results/llm_bench_gemma4_31b.jsonl"

INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e1e0d9"
BLUE = "#2a78d6"   # SudokuDiT (entity color, as in the training figure)
GREEN = "#008300"  # the generalist LLM

BANDS = [("easy", r"$\leq$39", lambda b: b <= 39),
         ("mid", "40–49", lambda b: 40 <= b <= 49),
         ("hard", "50+", lambda b: b >= 50)]


def style(ax, logx=False):
    if logx:
        ax.set_xscale("log")
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.set_axisbelow(True)


def main():
    recs = [json.loads(l) for l in open(RESULTS)]
    assert len(recs) == 48, f"expected 48 records, got {len(recs)}"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.6), dpi=200)

    # ---- left: solved per band, grouped bars -----------------------------
    x = range(len(BANDS))
    w = 0.44
    for off, (series, color, key) in enumerate(
            [("SudokuDiT (1.28M)", BLUE, "dit"),
             ("Gemma 4 31B (thinking)", GREEN, "llm")]):
        n_band = [sum(1 for r in recs if f(r["blanks"])) for _, _, f in BANDS]
        solved = [sum(r[key]["valid"] for r in recs if f(r["blanks"]))
                  for _, _, f in BANDS]
        xs = [i + (off - 0.5) * w for i in x]
        ax1.bar(xs, solved, width=w - 0.04, color=color, label=series,
                edgecolor="white", linewidth=1)
        for xi, s, n in zip(xs, solved, n_band):
            ax1.text(xi, s + 0.25, f"{s}/{n}", ha="center", fontsize=7.5,
                     color=INK)
    ax1.set_xticks(list(x), [lab for _, lab, _ in BANDS])
    ax1.set_xlabel("blanks per board", fontsize=8.5, color=INK)
    ax1.set_ylim(0, 18.4)
    ax1.set_yticks(range(0, 17, 4))
    ax1.set_ylabel("puzzles solved (valid)", fontsize=8.5, color=INK)
    ax1.legend(fontsize=7.5, frameon=False, loc="lower left",
               bbox_to_anchor=(-0.02, 1.0), ncols=2, handlelength=1.2,
               columnspacing=1.2)
    style(ax1)

    # ---- right: solve count vs thinking-token budget (censoring) ---------
    toks = sorted(r["llm_eval_count"] for r in recs if r["llm"]["valid"])
    total_llm = sum(r["llm"]["valid"] for r in recs)
    xs = [1000] + toks + [32000]
    ys = [0] + list(range(1, len(toks) + 1)) + [total_llm]
    # (the one length-truncated reply emitted no grid, consistent with censoring)
    dit_total = sum(r["dit"]["valid"] for r in recs)
    ax2.axhline(dit_total, color=BLUE, linewidth=1.2, linestyle=(0, (4, 3)))
    ax2.text(1100, dit_total + 1, f"SudokuDiT: {dit_total}/48 (8.7 avg. forward passes)",
             fontsize=7.5, color=BLUE, va="bottom")
    ax2.step(xs, ys, where="post", color=GREEN, linewidth=1.6)
    ax2.annotate(f"saturates at {total_llm}/48: remaining\nfailures are "
                 "complete but invalid\n— no budget rescues them",
                 xy=(toks[-1] + 800, total_llm), xytext=(1300, 40),
                 fontsize=7, color=INK2, va="top", ha="left",
                 arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.7,
                                 shrinkA=4, shrinkB=3,
                                 connectionstyle="arc3,rad=-0.15"))
    ax2.set_xlim(1000, 35000)
    ax2.set_ylim(0, 53)
    ax2.set_yticks(range(0, 49, 12))
    ax2.set_xlabel("thinking-token budget", fontsize=8.5, color=INK)
    ax2.set_ylabel("puzzles solved (of 48)", fontsize=8.5, color=INK)
    style(ax2, logx=True)

    fig.tight_layout(pad=0.4, w_pad=1.4)
    fig.savefig("paper/figures/llm_comparison.pdf", bbox_inches="tight")
    fig.savefig("paper/figures/llm_comparison.png", bbox_inches="tight")
    print("wrote paper/figures/llm_comparison.{pdf,png}")


if __name__ == "__main__":
    main()
