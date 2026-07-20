"""Render a maze-30x30 solve as an animated GIF (mirrors the maze web UI).

    uv run python scripts/render_maze_gif.py \
        --ckpt-dir checkpoints/maze30-60k-best-s42 --out assets/maze_solve.gif

Each frame is the 30x30 maze: walls near-black, still-masked open cells dim,
cells the model has labelled off-path in slate, and cells it has labelled
*path* tinted by its step-0 confidence (blue = unsure -> green = sure).
Start and goal are marked S / G. The caption tracks the reveal step and, on
the last frame, whether the path is a valid simple S->G route and whether it
is provably shortest (BFS optimum on the question grid).
"""
from __future__ import annotations

import argparse
import colorsys
import json
import os
import random
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from nonet.maze import MASK, OPEN, PATH, WALL, MazeJudge
from nonet.model import GridDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import CosineHighScheduler, CosineScheduler, LinearScheduler

sys.path.insert(0, str(Path(__file__).parent))
from eval_maze30 import load_split  # noqa: E402
from eval_maze30_restart import bfs_shortest_cells  # noqa: E402

SCHEDULERS = {"linear": LinearScheduler, "cosine-low": CosineScheduler,
              "cosine-high": CosineHighScheduler}
SIDE = 30
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BG = (13, 15, 21)
WALL_C = (3, 5, 11)
BLANK = (51, 59, 82)      # still-masked open cell
OFFPATH = (25, 30, 44)    # revealed as not-on-path
END = (163, 148, 255)
GRIDLINE = (51, 58, 77)


def heat(conf: float):
    """Confidence -> blue (unsure) .. green (sure), matching the maze UI's tint()."""
    n = max(0.0, min(1.0, (conf - 0.6) / 0.4))
    h, s, ell = (222 - 72 * n) / 360.0, (62 + 20 * n) / 100.0, (44 + 14 * n) / 100.0
    r, g, b = colorsys.hls_to_rgb(h, ell, s)
    return (int(r * 255), int(g * 255), int(b * 255))


def load_maze_solver(ckpt_dir: Path, ckpt_file: str, device: str):
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    model = GridDiT(hidden_size=cfg["hidden_size"], num_heads=cfg["num_heads"],
                    mlp_ratio=4.0, num_blocks=cfg["num_blocks"],
                    grid_size=SIDE, num_classes=3).to(device)
    sd = torch.load(ckpt_dir / ckpt_file, map_location=device)
    sd.pop("pos_embed", None)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and missing == ["pos_embed"], (missing, unexpected)
    model.eval()
    return SudokuSolver(model, SCHEDULERS[cfg["schedule"]]())


def render_frame(grid, question, conf, ends, cell, font_s, foot_h, caption):
    W = SIDE * cell
    img = Image.new("RGB", (W, W + foot_h), BG)
    d = ImageDraw.Draw(img)
    for i in range(SIDE * SIDE):
        r, c = i // SIDE, i % SIDE
        x0, y0 = c * cell, r * cell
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
    # S / G markers, drawn over their cells
    for label, i in zip(("S", "G"), ends):
        r, c = i // SIDE, i % SIDE
        tb = d.textbbox((0, 0), label, font=font_s)
        d.text((c * cell + (cell - (tb[2] - tb[0])) / 2,
                r * cell + (cell - (tb[3] - tb[1])) / 2 - tb[1]),
               label, font=font_s, fill=(12, 13, 20))
    d.rectangle([0, 0, W - 1, W - 1], outline=GRIDLINE, width=1)
    if caption:
        d.text((6, W + 7), caption, font=font_s, fill=(166, 174, 196))
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", default="checkpoints/maze30-60k-best-s42")
    p.add_argument("--ckpt-file", default="maze_dit_final.pt")
    p.add_argument("--tau", type=float, default=0.999)
    p.add_argument("--min-rating", type=int, default=130,
                   help="only pick mazes at least this long (path cells)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--cell", type=int, default=14)
    p.add_argument("--ms", type=int, default=220, help="ms per reveal step")
    p.add_argument("--hold", type=int, default=2500, help="ms to hold the final frame")
    p.add_argument("--cache-dir", default="data/maze30")
    p.add_argument("--out", default="assets/maze_solve.gif")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    solver = load_maze_solver(Path(args.ckpt_dir), args.ckpt_file, device)
    judge = MazeJudge(side=SIDE)

    q, a, rating = load_split("test", Path(args.cache_dir))
    max_blanks = int((q == MASK).sum(dim=1).max())
    random.seed(args.seed)

    # pick the first long maze the model actually solves *optimally*
    picked = None
    for i in random.sample(range(len(q)), len(q)):
        if rating[i].item() < args.min_rating:
            continue
        x = q[i:i + 1].to(device)
        with torch.no_grad():
            pred, trace, conf = solver.solve(x.clone(), num_steps=max_blanks,
                                             conf_threshold=args.tau, return_trace=True)
        if not judge.is_valid(pred, x)[0].item():
            continue
        opt = bfs_shortest_cells(q[i])
        if int((pred == PATH).sum().item()) != opt:
            continue
        picked = (i, trace, conf[0].tolist(), opt)
        break
    if picked is None:
        raise SystemExit("no optimally-solved maze found; lower --min-rating")

    idx, trace, conf, opt = picked
    question = q[idx].tolist()
    ends = [j for j, v in enumerate(question) if v == PATH]
    font_s = ImageFont.truetype(FONT, max(9, int(args.cell * 0.72)))
    foot_h = 28

    frames, durations = [], []
    for s, snap in enumerate(trace):
        g = snap[0].tolist()
        last = s == len(trace) - 1
        cap = f"30×30 · {opt}-cell shortest path · τ={args.tau:g} · step {s}/{len(trace)-1}"
        if last:
            cap += f" · ✓ valid & shortest ({int(sum(v == PATH for v in g))} cells)"
        frames.append(render_frame(g, question, conf, ends, args.cell, font_s, foot_h, cap))
        durations.append(args.hold if last else args.ms)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=True, disposal=2)
    print(f"wrote {args.out}  ({len(frames)} frames, maze #{idx}, rating {opt})")


if __name__ == "__main__":
    main()
