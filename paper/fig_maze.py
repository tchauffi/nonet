"""Figure: maze adaptive solve strip (paper/figures/maze_strip.png).

Maze companion to fig_solve.py, same light print theme: four snapshots of one
confidence-adaptive solve (tau=0.999) on a held-out maze-30x30-hard-1k test
maze the model solves provably optimally. Walls dark, still-masked open cells
pale, cells revealed off-path in a light warm grey, cells revealed *on* the
path tinted by the model's step-0 confidence (light blue = less sure -> dark
blue = more sure), start/goal marked S/G, with the same confidence ramp legend.

Run from the repo root: uv run python paper/fig_maze.py
"""
import json
import random
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from nonet.maze import MASK, PATH, WALL, MazeJudge
from nonet.model import GridDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import CosineHighScheduler, CosineScheduler, LinearScheduler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from eval_maze30 import load_split  # noqa: E402
from eval_maze30_restart import bfs_shortest_cells  # noqa: E402

SCHEDULERS = {"linear": LinearScheduler, "cosine-low": CosineScheduler,
              "cosine-high": CosineHighScheduler}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

WHITE = (255, 255, 255)
INK = (11, 11, 11)
INK2 = (82, 81, 78)
WALL_C = (58, 57, 54)     # walls: dark warm grey
BLANK = (245, 244, 241)   # still-masked open cell
OFFPATH = (225, 224, 217) # revealed as not-on-path
END = (208, 59, 59)       # start / goal
# sequential blues, light -> dark (confidence 0.6 -> 1.0); same ramp as Sudoku
RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
        "#5598e7", "#3987e5", "#2a78d6"]

CKPT_DIR = Path("checkpoints/maze30-30k-valsplit-s42")
CKPT_FILE = "maze_dit_best.pt"
SIDE = 30
TAU = 0.999
CELL = 26
GAP = 44
SEED = 7
MIN_RATING = 130


def hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def heat(conf: float):
    n = max(0.0, min(1.0, (conf - 0.6) / 0.4))
    i = min(int(n * len(RAMP)), len(RAMP) - 1)
    return hex_rgb(RAMP[i])


def load_maze_solver(device):
    cfg = json.loads((CKPT_DIR / "config.json").read_text())
    model = GridDiT(hidden_size=cfg["hidden_size"], num_heads=cfg["num_heads"],
                    mlp_ratio=4.0, num_blocks=cfg["num_blocks"],
                    grid_size=SIDE, num_classes=3).to(device)
    sd = torch.load(CKPT_DIR / CKPT_FILE, map_location=device)
    sd.pop("pos_embed", None)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and missing == ["pos_embed"], (missing, unexpected)
    model.eval()
    return SudokuSolver(model, SCHEDULERS[cfg["schedule"]]())


def render_maze(grid, question, conf, ends, cell, font_s):
    W = SIDE * cell
    img = Image.new("RGB", (W + 2, W + 2), WHITE)
    d = ImageDraw.Draw(img)
    off = 1
    for i in range(SIDE * SIDE):
        r, c = i // SIDE, i % SIDE
        x0, y0 = off + c * cell, off + r * cell
        v, q = grid[i], question[i]
        if q == WALL:
            col = WALL_C
        elif i in ends:
            col = END
        elif v == MASK:
            col = BLANK
        elif v == PATH:
            col = heat(conf[i])
        else:
            col = OFFPATH
        d.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=col)
    for label, i in zip(("S", "G"), ends):
        r, c = i // SIDE, i % SIDE
        tb = d.textbbox((0, 0), label, font=font_s)
        d.text((off + c * cell + (cell - (tb[2] - tb[0])) / 2,
                off + r * cell + (cell - (tb[3] - tb[1])) / 2 - tb[1]),
               label, font=font_s, fill=WHITE)
    d.rectangle([0, 0, W + 1, W + 1], outline=INK2, width=1)
    return img


def ramp_legend(width, height, font):
    img = Image.new("RGB", (width, height), WHITE)
    d = ImageDraw.Draw(img)
    bar_w, bar_h = int(width * 0.42), 26
    x0 = (width - bar_w) // 2
    y0 = 8
    for x in range(bar_w):
        d.line([(x0 + x, y0), (x0 + x, y0 + bar_h)],
               fill=heat(0.6 + 0.4 * x / bar_w))
    d.rectangle([x0, y0, x0 + bar_w, y0 + bar_h], outline=(195, 194, 183),
                width=1)
    lo = "less confident"
    hi = "more confident"
    d.text((x0 - d.textbbox((0, 0), lo, font=font)[2] - 14, y0 + 2), lo,
           font=font, fill=INK2)
    d.text((x0 + bar_w + 14, y0 + 2), hi, font=font, fill=INK2)
    return img


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    solver = load_maze_solver(device)
    judge = MazeJudge(side=SIDE)

    q, a, rating = load_split("test", Path("data/maze30"))
    max_blanks = int((q == MASK).sum(dim=1).max())
    random.seed(SEED)

    # pick the first long test maze the model solves provably optimally
    picked = None
    for i in random.sample(range(len(q)), len(q)):
        if rating[i].item() < MIN_RATING:
            continue
        x = q[i:i + 1].to(device)
        with torch.no_grad():
            pred, trace, conf = solver.solve(x.clone(), num_steps=max_blanks,
                                             conf_threshold=TAU,
                                             return_trace=True)
        if not judge.is_valid(pred, x)[0].item():
            continue
        opt = bfs_shortest_cells(q[i])
        if int((pred == PATH).sum().item()) != opt:
            continue
        picked = (i, trace, conf[0].tolist(), opt)
        break
    if picked is None:
        raise SystemExit("no optimally-solved maze found; lower MIN_RATING")

    idx, trace, conf, opt = picked
    question = q[idx].tolist()
    ends = [j for j, v in enumerate(question) if v == PATH]
    n_blanks = question.count(MASK)
    n_steps = len(trace) - 1
    picks = sorted({0, 1, (n_steps + 1) // 2, n_steps})

    font_s = ImageFont.truetype(FONT, max(9, int(CELL * 0.72)))
    font_cap = ImageFont.truetype(FONT_R, 30)

    boards = []
    for s in picks:
        g = trace[s][0].tolist()
        on_path = sum(1 for j in range(SIDE * SIDE)
                      if g[j] == PATH and j not in ends)
        filled = sum(1 for j in range(SIDE * SIDE)
                     if question[j] == MASK and g[j] != MASK)
        if s == 0:
            cap = f"step 0 · {n_blanks} open cells"
        elif s == n_steps:
            cap = f"step {s} · valid & shortest ({opt} cells)"
        else:
            cap = f"step {s} · {filled}/{n_blanks} labelled · {on_path} on path"
        boards.append((render_maze(g, question, conf, ends, CELL, font_s), cap))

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

    out = Path("paper/figures/maze_strip.png")
    out.parent.mkdir(exist_ok=True)
    strip.save(out, optimize=True)
    print(f"wrote {out}  (maze #{idx}, {opt}-cell path, {n_steps} steps, "
          f"snapshots {picks})")


if __name__ == "__main__":
    main()
