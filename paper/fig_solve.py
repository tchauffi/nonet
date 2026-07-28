"""Figure: adaptive solve strip (paper/figures/solve_strip.png).

Four snapshots of one confidence-adaptive solve (tau=0.999) on a held-out
puzzle, in a light print theme: given clues grey, model-filled cells tinted by
the model's step-0 confidence (light blue = less sure -> dark blue = more
sure), with a small confidence ramp legend.

Run from the repo root: uv run python paper/fig_solve.py
"""
import glob
import os
import random

import torch
from PIL import Image, ImageDraw, ImageFont

from nonet.model import SudokuDiT
from nonet.pipeline import MASK_TOKEN, SudokuSolver
from nonet.schedueler import LinearScheduler
from nonet.sudokuer import SudokuJudge

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

WHITE = (255, 255, 255)
INK = (11, 11, 11)
INK2 = (82, 81, 78)
EMPTY = (245, 244, 241)
CLUE_BG = (225, 224, 217)
THIN = (195, 194, 183)
BOLD = (82, 81, 78)
BAD = (208, 59, 59)
# sequential blues, light -> dark (confidence 0.6 -> 1.0)
RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
        "#5598e7", "#3987e5", "#2a78d6"]

CKPT = "checkpoints/20260629-084338/sudoku_dit_final.pt"
TAU = 0.999
CELL = 88
GAP = 44
SEED = 7
MIN_BLANK, MAX_BLANK = 44, 50


def hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def heat(conf: float):
    """Confidence -> light..dark blue tint; returns (bg, text colour)."""
    n = max(0.0, min(1.0, (conf - 0.6) / 0.4))
    i = min(int(n * len(RAMP)), len(RAMP) - 1)
    bg = hex_rgb(RAMP[i])
    fg = WHITE if i >= 6 else INK
    return bg, fg


def load_solver(ckpt, device, num_heads=4):
    sd = torch.load(ckpt, map_location=device)
    hidden = sd["square_embed.weight"].shape[1]
    grid = sd["square_embed.weight"].shape[0] - 1
    n_blocks = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    mlp_ratio = sd["blocks.0.mlp.0.weight"].shape[0] / hidden
    m = SudokuDiT(hidden_size=hidden, num_heads=num_heads, mlp_ratio=mlp_ratio,
                  num_blocks=n_blocks, grid_size=grid).to(device)
    m.load_state_dict(sd)
    m.eval()
    return SudokuSolver(m, LinearScheduler())


def render_board(grid, clues, conf, solution, cell, font):
    n = 9
    W = n * cell
    img = Image.new("RGB", (W + 4, W + 4), WHITE)
    d = ImageDraw.Draw(img)
    off = 2
    for i in range(81):
        r, c = i // n, i % n
        x0, y0 = off + c * cell, off + r * cell
        v = grid[i]
        if v == 0:
            d.rectangle([x0, y0, x0 + cell, y0 + cell], fill=EMPTY)
            continue
        if clues[i]:
            bg, fg = CLUE_BG, INK
        else:
            bg, fg = heat(conf[i])
        d.rectangle([x0, y0, x0 + cell, y0 + cell], fill=bg)
        if solution and not clues[i] and solution[i] and v != solution[i]:
            d.rectangle([x0 + 2, y0 + 2, x0 + cell - 3, y0 + cell - 3],
                        outline=BAD, width=4)
        tb = d.textbbox((0, 0), str(v), font=font)
        d.text((x0 + (cell - (tb[2] - tb[0])) / 2,
                y0 + (cell - (tb[3] - tb[1])) / 2 - tb[1]),
               str(v), font=font, fill=fg)
    for k in range(n + 1):
        w = 5 if k % 3 == 0 else 1
        col = BOLD if k % 3 == 0 else THIN
        d.line([(off + k * cell, off), (off + k * cell, off + W)], fill=col, width=w)
        d.line([(off, off + k * cell), (off + W, off + k * cell)], fill=col, width=w)
    return img


def ramp_legend(width, height, font):
    img = Image.new("RGB", (width, height), WHITE)
    d = ImageDraw.Draw(img)
    bar_w, bar_h = int(width * 0.42), 26
    x0 = (width - bar_w) // 2
    y0 = 8
    for x in range(bar_w):
        bg, _ = heat(0.6 + 0.4 * x / bar_w)
        d.line([(x0 + x, y0), (x0 + x, y0 + bar_h)], fill=bg)
    d.rectangle([x0, y0, x0 + bar_w, y0 + bar_h], outline=THIN, width=1)
    lo = "less confident"
    hi = "more confident"
    d.text((x0 - d.textbbox((0, 0), lo, font=font)[2] - 14, y0 + 2), lo,
           font=font, fill=INK2)
    d.text((x0 + bar_w + 14, y0 + 2), hi, font=font, fill=INK2)
    return img


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = CKPT if os.path.exists(CKPT) else max(
        glob.glob("checkpoints/**/*.pt", recursive=True), key=os.path.getmtime)
    solver = load_solver(ckpt, device)
    judge = SudokuJudge()

    from datasets import load_dataset
    ds = load_dataset("Ritvik19/Sudoku-Dataset", split="validation")
    random.seed(SEED)

    puzzle = solution = trace = conf = None
    for i in random.sample(range(len(ds)), 4000):
        row = ds[i]
        pz = [int(c) for c in row["puzzle"]]
        if not (MIN_BLANK <= pz.count(0) <= MAX_BLANK):
            continue
        x = torch.tensor(pz, device=device).unsqueeze(0)
        _, tr, ic = solver.solve(x, num_steps=81, conf_threshold=TAU,
                                 return_trace=True)
        sol = [int(c) for c in row["solution"]]
        # want: solved, exact (no red outlines), and >= 4 reveal steps
        if (judge.is_solved(tr[-1].to(device))[0].item()
                and tr[-1][0].tolist() == sol and len(tr) >= 5):
            puzzle, solution, trace, conf = pz, sol, tr, ic[0].tolist()
            break
    if trace is None:
        raise SystemExit("no suitable puzzle found; widen the blank range")

    clues = [v != MASK_TOKEN for v in puzzle]
    n_steps = len(trace) - 1
    picks = sorted({0, 1, (n_steps + 1) // 2, n_steps})

    font = ImageFont.truetype(FONT, int(CELL * 0.52))
    font_cap = ImageFont.truetype(FONT_R, 30)

    boards = []
    for s in picks:
        g = trace[s][0].tolist()
        filled = sum(1 for i in range(81) if g[i] != 0 and not clues[i])
        if s == 0:
            cap = f"step 0 · {puzzle.count(0)} blanks"
        elif s == n_steps:
            cap = f"step {s} · solved"
        else:
            cap = f"step {s} · {filled}/{puzzle.count(0)} filled"
        boards.append((render_board(g, clues, conf, solution, CELL, font), cap))

    bw, bh = boards[0][0].size
    cap_h = 52
    legend_h = 60
    W = len(boards) * bw + (len(boards) - 1) * GAP
    H = bh + cap_h + legend_h
    strip = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(strip)
    for k, (img, cap) in enumerate(boards):
        x = k * (bw + GAP)
        strip.paste(img, (x, 0))
        tb = d.textbbox((0, 0), cap, font=font_cap)
        d.text((x + (bw - (tb[2] - tb[0])) / 2, bh + 10), cap,
               font=font_cap, fill=INK2)
    strip.paste(ramp_legend(W, legend_h, font_cap), (0, bh + cap_h))

    os.makedirs("paper/figures", exist_ok=True)
    out = "paper/figures/solve_strip.png"
    strip.save(out, optimize=True)
    print(f"wrote {out}  ({puzzle.count(0)} blanks, {n_steps} steps, "
          f"snapshots {picks})")


if __name__ == "__main__":
    main()
