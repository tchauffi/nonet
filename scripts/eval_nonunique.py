"""Artifact: paper/results/nonunique_audit.json.

The valid-but-not-exact gap on this dataset is non-uniqueness, not model
error: solve 200 validation puzzles (30-50 blanks) with the adaptive decoder,
and for every board that is valid but differs from the reference solution,
(a) confirm it respects all clues and Sudoku constraints, and (b) confirm
with an exhaustive backtracking counter that the *puzzle* genuinely admits
more than one solution.

Run from the repo root: uv run python scripts/eval_nonunique.py
"""
from __future__ import annotations

import json
import random

import torch
from datasets import load_dataset

from nonet.hub import load_solver
from nonet.sudokuer import SudokuJudge

N = 200
SEED = 7
TAU = 0.999
OUT = "paper/results/nonunique_audit.json"


def count_solutions(puzzle: list[int], cap: int = 2) -> int:
    """Backtracking count of completions of `puzzle`, stopping at `cap`."""
    rows = [set() for _ in range(9)]
    cols = [set() for _ in range(9)]
    boxes = [set() for _ in range(9)]
    empty = []
    for i, v in enumerate(puzzle):
        r, c = divmod(i, 9)
        b = (r // 3) * 3 + c // 3
        if v:
            rows[r].add(v); cols[c].add(v); boxes[b].add(v)
        else:
            empty.append((r, c, b))
    found = 0

    def rec(k: int):
        nonlocal found
        if found >= cap:
            return
        if k == len(empty):
            found += 1
            return
        # most-constrained-cell first
        k_best, best = k, None
        for j in range(k, len(empty)):
            r, c, b = empty[j]
            cand = [d for d in range(1, 10)
                    if d not in rows[r] and d not in cols[c] and d not in boxes[b]]
            if best is None or len(cand) < len(best):
                k_best, best = j, cand
                if len(cand) <= 1:
                    break
        empty[k], empty[k_best] = empty[k_best], empty[k]
        r, c, b = empty[k]
        for d in best:
            rows[r].add(d); cols[c].add(d); boxes[b].add(d)
            rec(k + 1)
            rows[r].remove(d); cols[c].remove(d); boxes[b].remove(d)
        empty[k], empty[k_best] = empty[k_best], empty[k]

    rec(0)
    return found


def main():
    ds = load_dataset("Ritvik19/Sudoku-Dataset", split="validation")
    rng = random.Random(SEED)
    order = list(range(len(ds)))
    rng.shuffle(order)
    idx = []
    for i in order:
        if 30 <= ds[i]["puzzle"].count("0") <= 50:
            idx.append(i)
            if len(idx) == N:
                break

    solver = load_solver(device="cuda" if torch.cuda.is_available() else "cpu")
    device = next(solver.model.parameters()).device
    judge = SudokuJudge()
    puzzles = torch.tensor([[int(c) for c in ds[i]["puzzle"]] for i in idx])
    sols = torch.tensor([[int(c) for c in ds[i]["solution"]] for i in idx])
    with torch.no_grad():
        grids = solver.solve(puzzles.to(device), num_steps=81,
                             conf_threshold=TAU).cpu()

    clues_ok = ((puzzles == 0) | (grids == puzzles)).all(dim=1)
    valid = judge.is_solved(grids) & clues_ok
    exact = (grids == sols).all(dim=1)

    alts = []
    for b in torch.nonzero(valid & ~exact).flatten().tolist():
        alts.append({
            "idx": idx[b],
            "blanks": int((puzzles[b] == 0).sum()),
            "clues_ok": bool(clues_ok[b]),
            "puzzle_has_multiple_solutions":
                count_solutions(puzzles[b].tolist()) > 1,
        })

    out = {"n": N, "seed": SEED, "tau": TAU, "blank_range": [30, 50],
           "valid": int(valid.sum()), "exact": int(exact.sum()),
           "valid_not_exact": len(alts),
           "all_genuine_second_solutions":
               all(a["puzzle_has_multiple_solutions"] for a in alts),
           "cases": alts}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
