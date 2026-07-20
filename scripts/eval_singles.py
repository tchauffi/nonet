"""Artifact: paper/results/singles_solver.json.

The claim that the two evaluation distributions differ in *deduction depth*:
a singles-only constraint-propagation solver (naked singles + hidden singles,
no guessing) completes most of the Ritvik19 validation puzzles but few of
Sudoku-Extreme's test puzzles.

Run from the repo root: uv run python scripts/eval_singles.py
"""
from __future__ import annotations

import json
import random

from datasets import load_dataset

N = 4000
SEED = 7
OUT = "paper/results/singles_solver.json"

GROUPS = ([[r * 9 + c for c in range(9)] for r in range(9)] +
          [[r * 9 + c for r in range(9)] for c in range(9)] +
          [[(br * 3 + r) * 9 + bc * 3 + c for r in range(3) for c in range(3)]
           for br in range(3) for bc in range(3)])
CELL_GROUPS = [[g for g in GROUPS if i in g] for i in range(81)]


def singles_solve(puzzle: list[int]) -> bool:
    """True iff naked+hidden singles alone complete the board."""
    grid = list(puzzle)

    def candidates(i):
        used = {grid[j] for g in CELL_GROUPS[i] for j in g if grid[j]}
        return [d for d in range(1, 10) if d not in used]

    progress = True
    while progress:
        progress = False
        for i in range(81):
            if grid[i]:
                continue
            cand = candidates(i)
            if not cand:
                return False
            if len(cand) == 1:                      # naked single
                grid[i] = cand[0]
                progress = True
        for g in GROUPS:                            # hidden singles
            for d in range(1, 10):
                if any(grid[i] == d for i in g):
                    continue
                spots = [i for i in g if not grid[i] and d in candidates(i)]
                if len(spots) == 1:
                    grid[spots[0]] = d
                    progress = True
    return all(grid)


def rate(puzzles):
    done = sum(singles_solve(p) for p in puzzles)
    return done, round(done / len(puzzles), 4)


def main():
    rng = random.Random(SEED)
    ours = load_dataset("Ritvik19/Sudoku-Dataset", split="validation")
    idx = rng.sample(range(len(ours)), N)
    ours_p = [[int(c) for c in ours[i]["puzzle"]] for i in idx]

    import pandas as pd
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("sapientinc/sudoku-extreme", "test.csv",
                           repo_type="dataset")
    ext = pd.read_csv(path, dtype=str)
    rows = ext.iloc[rng.sample(range(len(ext)), N)]
    ext_p = [[0 if c in ".0" else int(c) for c in q]
             for q in rows["question"]]

    o_n, o_r = rate(ours_p)
    e_n, e_r = rate(ext_p)
    out = {"n_per_dataset": N, "seed": SEED,
           "ritvik_validation": {"solved": o_n, "rate": o_r},
           "sudoku_extreme_test": {"solved": e_n, "rate": e_r}}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
