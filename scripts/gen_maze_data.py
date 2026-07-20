"""Pregenerate the maze path-planning dataset for the schedule-transfer study.

    uv run python scripts/gen_maze_data.py

Writes train/val .npz files (question, answer, path_len; see nonet.maze for
the token layout). Train and val use disjoint RNG seeds; with 7x7-room
backtracker mazes the space is astronomically large, so cross-split
collisions are negligible (and val start/goal pairs would still differ).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from nonet.maze import make_samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-train", type=int, default=500_000)
    p.add_argument("--n-val", type=int, default=20_000)
    p.add_argument("--rooms", type=int, default=7)
    p.add_argument("--samples-per-maze", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="data/maze")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    side = 2 * args.rooms + 1

    for split, n, seed in (("train", args.n_train, args.seed),
                           ("val", args.n_val, args.seed + 10_000)):
        t0 = time.time()
        q, a, lens = make_samples(n, rooms=args.rooms,
                                  samples_per_maze=args.samples_per_maze,
                                  seed=seed, log_every=100_000)
        path = out / f"{split}_{side}x{side}.npz"
        np.savez_compressed(path, question=q, answer=a, path_len=lens,
                            rooms=args.rooms)
        print(f"{split}: {n} samples in {time.time() - t0:.1f}s -> {path} | "
              f"path len terciles = "
              f"{np.percentile(lens, [33.3, 66.7]).astype(int).tolist()}",
              flush=True)


if __name__ == "__main__":
    main()
