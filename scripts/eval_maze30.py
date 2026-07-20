"""Evaluate a maze GridDiT checkpoint on the HRM maze benchmark
(sapientinc/maze-30x30-hard-1k) -- the external anchor for the maze transfer
study, playing the role Sudoku-Extreme plays for Sudoku.

    uv run python scripts/eval_maze30.py --ckpt-dir checkpoints/maze-linear-s42

Zero-shot across grid sizes: GridDiT's position embedding is generated
(2-D sin-cos), so a 15x15-trained checkpoint is re-instantiated at 30x30 with
every trained weight intact and only the (non-trainable) pos_embed rebuilt.

Benchmark semantics, audited on 200 test mazes: answers are genuine shortest
paths (rating = path cell count = BFS distance + 1), but shortest paths are
massively non-unique (median ~1e7 per maze), so exact match to the stored
answer grades generator-bias matching, not solving -- the same trap as
exact_match on multi-solution Sudoku. Metrics reported:

    valid_any       simple S->G path through open cells (MazeJudge)
    valid_shortest  valid_any AND optimal length -- the honest task metric
    exact           matches the stored answer (for HRM comparability only)
"""
from __future__ import annotations

import argparse
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from nonet.maze import MASK, OPEN, PATH, WALL, MazeJudge
from nonet.model import GridDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import CosineHighScheduler, CosineScheduler, LinearScheduler

SCHEDULERS = {"linear": LinearScheduler, "cosine-low": CosineScheduler,
              "cosine-high": CosineHighScheduler}
URL = ("https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k/"
       "resolve/main/{split}.csv")
CHAR_Q = {"#": WALL, " ": MASK, "S": PATH, "G": PATH}
CHAR_A = {"#": WALL, " ": OPEN, "S": PATH, "G": PATH, "o": PATH}


def load_split(split: str, cache_dir: Path):
    cache = cache_dir / f"maze30_{split}.csv"
    if not cache.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL.format(split=split)) as r:
            cache.write_bytes(r.read())
    df = pd.read_csv(cache, dtype=str)

    def enc(col, table):
        rows = ["".join(str(table[ch]) for ch in s) for s in df[col]]
        raw = "".join(rows).encode()
        return torch.from_numpy(
            (np.frombuffer(raw, np.uint8) - 48).reshape(-1, 900).copy()).long()

    q, a = enc("question", CHAR_Q), enc("answer", CHAR_A)
    rating = torch.from_numpy(df["rating"].astype(float).to_numpy()).long()
    return q, a, rating


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", default="checkpoints/maze-linear-s42")
    p.add_argument("--ckpt-file", default="maze_dit_final.pt")
    p.add_argument("--split", default="test", choices=["train", "test"])
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--tau", type=float, default=0.999)
    p.add_argument("--cache-dir", default="data/maze30")
    p.add_argument("--out", default=None,
                   help="default: paper/results/maze30_<ckpt-dir-name>.json")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = Path(args.ckpt_dir)
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    out_path = args.out or f"paper/results/maze30_{ckpt_dir.name}.json"

    model = GridDiT(hidden_size=cfg["hidden_size"], num_heads=cfg["num_heads"],
                    mlp_ratio=4.0, num_blocks=cfg["num_blocks"],
                    grid_size=30, num_classes=3).to(device)
    sd = torch.load(ckpt_dir / args.ckpt_file, map_location=device)
    sd.pop("pos_embed", None)          # rebuilt for the 30x30 grid in __init__
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and missing == ["pos_embed"], (missing, unexpected)
    model.eval()
    solver = SudokuSolver(model, SCHEDULERS[cfg["schedule"]]())
    judge = MazeJudge(side=30)

    q, a, rating = load_split(args.split, Path(args.cache_dir))
    max_blanks = int((q == MASK).sum(dim=1).max())
    print(f"{args.split}: {len(q)} mazes | blanks/board up to {max_blanks} | "
          f"ckpt {ckpt_dir.name} (zero-shot from "
          f"{cfg['side']}x{cfg['side']})", flush=True)

    valid_any = torch.zeros(len(q), dtype=torch.bool)
    valid_shortest = torch.zeros(len(q), dtype=torch.bool)
    exact = torch.zeros(len(q), dtype=torch.bool)
    with torch.no_grad():
        for i in range(0, len(q), args.batch_size):
            qb = q[i:i + args.batch_size].to(device)
            ab = a[i:i + args.batch_size].to(device)
            rb = rating[i:i + args.batch_size].to(device)
            pred = solver.solve(qb.clone(), num_steps=max_blanks,
                                conf_threshold=args.tau)
            v = judge.is_valid(pred, qb)
            valid_any[i:i + args.batch_size] = v.cpu()
            valid_shortest[i:i + args.batch_size] = \
                (v & ((pred == PATH).sum(dim=1) == rb)).cpu()
            exact[i:i + args.batch_size] = (pred == ab).all(dim=1).cpu()
            print(f"  {min(i + args.batch_size, len(q))}/{len(q)}", flush=True)

    res = {"valid_any": round(valid_any.float().mean().item(), 4),
           "valid_shortest": round(valid_shortest.float().mean().item(), 4),
           "exact": round(exact.float().mean().item(), 4)}
    print(res, flush=True)
    with open(out_path, "w") as f:
        json.dump({"args": vars(args), "ckpt_config": cfg, **res}, f, indent=2)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
