"""Artifact: paper/results/uniqueness_audit.json.

How lax is valid_sudoku where the puzzles stop being unique? For each
difficulty band of the Table-1 sample (same validation split, same seed),
count each audited puzzle's number of completions with a capped exhaustive
backtracking counter, then solve the same puzzles with the released
checkpoint and report, per band: the fraction of puzzles with a unique
solution, the (capped) solution-count distribution, and the model's
valid/exact rates restricted to the uniquely-solvable subset vs the rest.

This quantifies the confound in the by-difficulty breakdown: at high blank
counts the puzzles admit many completions, so "any legal completion
consistent with the clues" (valid) is a strictly easier target than at low
blank counts, and band-to-band valid rates are not comparable measures of
model difficulty.

Run from the repo root: uv run python scripts/eval_uniqueness.py
"""
from __future__ import annotations

import json
import random
import statistics

import torch
from datasets import load_dataset

from nonet.hub import load_solver
from nonet.sudokuer import SudokuJudge

N = 16000           # Table-1 sample, regenerated with the same seed
SEED = 7
TAU = 0.999
BATCH = 256
PER_BAND = 250      # puzzles audited per band (all of them if the band is smaller)
CAP = 1000          # stop counting completions at this many
NODE_BUDGET = 5_000_000
OUT = "paper/results/uniqueness_audit.json"

BANDS = [("<=39", 0, 39), ("40-49", 40, 49), ("50-59", 50, 59), (">=60", 60, 81)]


def count_solutions(puzzle: list[int], cap: int = CAP,
                    node_budget: int = NODE_BUDGET) -> int:
    """Backtracking count of completions, stopping at `cap` solutions or
    `node_budget` search nodes (returns the count found so far; with the
    default budget no audited puzzle hit it)."""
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
    nodes = 0

    def rec(k: int):
        nonlocal found, nodes
        nodes += 1
        if found >= cap or nodes > node_budget:
            return
        if k == len(empty):
            found += 1
            return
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
    idx = random.Random(SEED).sample(range(len(ds)), N)

    # first PER_BAND sample-order puzzles of each band
    audit = {name: [] for name, _, _ in BANDS}
    for i in idx:
        blanks = ds[i]["puzzle"].count("0")
        name = next(n for n, lo, hi in BANDS if lo <= blanks <= hi)
        if len(audit[name]) < PER_BAND:
            audit[name].append(i)

    solver = load_solver(device="cuda" if torch.cuda.is_available() else "cpu")
    device = next(solver.model.parameters()).device
    judge = SudokuJudge()

    out = {"n_sample": N, "seed": SEED, "tau": TAU, "per_band": PER_BAND,
           "solution_cap": CAP, "bands": {}}
    for name, _, _ in BANDS:
        ids = audit[name]
        puzzles = torch.tensor([[int(c) for c in ds[i]["puzzle"]] for i in ids])
        sols = torch.tensor([[int(c) for c in ds[i]["solution"]] for i in ids])

        counts = [count_solutions(p.tolist()) for p in puzzles]
        unique = torch.tensor([c == 1 for c in counts])

        valid = torch.zeros(len(ids), dtype=torch.bool)
        exact = torch.zeros(len(ids), dtype=torch.bool)
        for lo in range(0, len(ids), BATCH):
            sl = slice(lo, lo + BATCH)
            with torch.no_grad():
                grids = solver.solve(puzzles[sl].to(device), num_steps=81,
                                     conf_threshold=TAU).cpu()
            clues_ok = ((puzzles[sl] == 0) | (grids == puzzles[sl])).all(dim=1)
            valid[sl] = judge.is_solved(grids) & clues_ok
            exact[sl] = (grids == sols[sl]).all(dim=1)

        def rate(mask, of):
            return round((mask & of).sum().item() / max(of.sum().item(), 1), 4)

        out["bands"][name] = {
            "n": len(ids),
            "frac_unique": round(unique.float().mean().item(), 4),
            "solutions_median": statistics.median(counts),
            "solutions_mean_capped": round(statistics.mean(counts), 1),
            "solutions_at_cap": sum(c >= CAP for c in counts),
            "valid": round(valid.float().mean().item(), 4),
            "exact": round(exact.float().mean().item(), 4),
            "n_unique": int(unique.sum()),
            "valid_on_unique": rate(valid, unique),
            "valid_on_multi": rate(valid, ~unique),
        }
        print(name, out["bands"][name], flush=True)

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
