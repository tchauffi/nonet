"""Artifact: paper/results/maze30_restart_kcurve.json.

Verifier-guided restart sampling (cf. eval_restart_ritvik.py) on the
maze-30x30-hard-1k champion checkpoint: attempt 1 is the greedy adaptive
decode; attempts 2..k re-solve only still-failing boards with
temperature-1 sampling. The verifier needs nothing beyond the question:
MazeJudge checks the path structurally, and the optimal length comes
from BFS on the question grid, so "provably shortest" is checkable
without the reference answer.

Two acceptance policies are reported from one run: first attempt that
produced any valid simple S->G path, and first attempt that produced a
shortest one (retries continue until shortest, so the any-valid curve
is a free by-product).

Run from the repo root:
    uv run python scripts/eval_maze30_restart.py \
        --ckpt-dir checkpoints/maze30-60k-best-s42
"""
from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import torch

from nonet.maze import MASK, PATH, WALL, MazeJudge
from nonet.model import GridDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import CosineHighScheduler, CosineScheduler, LinearScheduler

import sys
sys.path.insert(0, str(Path(__file__).parent))
from eval_maze30 import load_split  # noqa: E402

SCHEDULERS = {"linear": LinearScheduler, "cosine-low": CosineScheduler,
              "cosine-high": CosineHighScheduler}
SIDE = 30
KS = [1, 2, 4, 8, 16, 32]


def bfs_shortest_cells(question: torch.Tensor) -> int:
    """Shortest S->G path length in cells, from the question grid alone."""
    g = question.view(SIDE, SIDE)
    ends = (g == PATH).nonzero().tolist()
    (sr, sc), (gr, gc) = ends
    dist = {(sr, sc): 1}
    q = deque([(sr, sc)])
    while q:
        r, c = q.popleft()
        if (r, c) == (gr, gc):
            return dist[(r, c)]
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if (0 <= nr < SIDE and 0 <= nc < SIDE and (nr, nc) not in dist
                    and g[nr, nc] != WALL):
                dist[(nr, nc)] = dist[(r, c)] + 1
                q.append((nr, nc))
    raise ValueError("no S->G path")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", default="checkpoints/maze30-60k-best-s42")
    p.add_argument("--ckpt-file", default="maze_dit_final.pt")
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--tau", type=float, default=0.999)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--cache-dir", default="data/maze30")
    p.add_argument("--out", default="paper/results/maze30_restart_kcurve.json")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = Path(args.ckpt_dir)
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    model = GridDiT(hidden_size=cfg["hidden_size"], num_heads=cfg["num_heads"],
                    mlp_ratio=4.0, num_blocks=cfg["num_blocks"],
                    grid_size=SIDE, num_classes=3).to(device)
    sd = torch.load(ckpt_dir / args.ckpt_file, map_location=device)
    sd.pop("pos_embed", None)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and missing == ["pos_embed"], (missing, unexpected)
    model.eval()
    solver = SudokuSolver(model, SCHEDULERS[cfg["schedule"]]())
    judge = MazeJudge(side=SIDE)

    q, a, rating = load_split("test", Path(args.cache_dir))
    opt_len = torch.tensor([bfs_shortest_cells(q[i]) for i in range(len(q))])
    assert (opt_len == rating).all(), "BFS disagrees with dataset rating"
    max_blanks = int((q == MASK).sum(dim=1).max())
    print(f"test: {len(q)} mazes | ckpt {ckpt_dir.name}/{args.ckpt_file} | "
          f"k up to {args.k}", flush=True)

    g = torch.Generator(device=device).manual_seed(args.seed)
    first_valid = torch.zeros(len(q), dtype=torch.long)     # 0 = never
    first_shortest = torch.zeros(len(q), dtype=torch.long)
    with torch.no_grad():
        for attempt in range(1, args.k + 1):
            idx = (first_shortest == 0).nonzero(as_tuple=True)[0]
            if len(idx) == 0:
                break
            for lo in range(0, len(idx), args.batch_size):
                sub = idx[lo:lo + args.batch_size]
                b = q[sub].to(device)
                pred = solver.solve(b.clone(), num_steps=max_blanks,
                                    conf_threshold=args.tau,
                                    temperature=0.0 if attempt == 1 else 1.0,
                                    generator=g)
                v = judge.is_valid(pred, b).cpu()
                vs = v & ((pred == PATH).sum(dim=1).cpu() == opt_len[sub])
                newv = v & (first_valid[sub] == 0)
                first_valid[sub[newv]] = attempt
                first_shortest[sub[vs]] = attempt
            print(f"  attempt {attempt:>3d} | shortest "
                  f"{(first_shortest > 0).float().mean():.4f} | valid "
                  f"{(first_valid > 0).float().mean():.4f} | "
                  f"active {int((first_shortest == 0).sum())}", flush=True)

    curve = []
    for k in KS:
        if k > args.k:
            break
        curve.append({
            "k": k,
            "valid_any": round(((first_valid > 0) & (first_valid <= k))
                               .float().mean().item(), 4),
            "valid_shortest": round(((first_shortest > 0) & (first_shortest <= k))
                                    .float().mean().item(), 4),
            "failing": int(((first_shortest == 0) | (first_shortest > k)).sum()),
        })
        print(curve[-1], flush=True)

    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "ckpt": str(ckpt_dir / args.ckpt_file),
                   "curve": curve}, f, indent=1)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
