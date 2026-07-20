"""Artifact: paper/results/main_eval.json (Table "Main results").

Evaluates the released checkpoint with the adaptive decoder (tau=0.999) on a
random natural-difficulty-mix sample of the validation split: valid/exact
rates, average model calls per puzzle (overall and by blank-count band), and
step-0 calibration (ECE) on a 200-puzzle subsample.

Run from the repo root: uv run python scripts/eval_main.py
"""
from __future__ import annotations

import json
import random

import torch
from datasets import load_dataset

from nonet.hub import BASE_REPO, load_solver
from nonet.sudokuer import SudokuJudge

N = 16000
ECE_N = 200
SEED = 7
TAU = 0.999
BATCH = 256
OUT = "paper/results/main_eval.json"

BANDS = [("<=39", 0, 39), ("40-49", 40, 49), ("50-59", 50, 59), (">=60", 60, 81)]


def steps_per_board(trace: list[torch.Tensor]) -> list[int]:
    """Model calls each board needed: index of its first fully-filled snapshot
    (trace[0] is the initial board)."""
    out = []
    for b in range(trace[0].shape[0]):
        out.append(next(s for s, snap in enumerate(trace)
                        if (snap[b] != 0).all()))
    return out


def ece(conf: torch.Tensor, correct: torch.Tensor, bins: int = 10) -> float:
    e = 0.0
    for lo in torch.linspace(0, 1, bins + 1)[:-1]:
        m = (conf >= lo) & (conf < lo + 1 / bins)
        if m.any():
            e += m.float().mean().item() * abs(conf[m].mean().item()
                                               - correct[m].float().mean().item())
    return e


def main():
    ds = load_dataset("Ritvik19/Sudoku-Dataset", split="validation")
    idx = random.Random(SEED).sample(range(len(ds)), N)
    solver = load_solver(BASE_REPO, device="cuda" if torch.cuda.is_available() else "cpu")
    device = next(solver.model.parameters()).device
    judge = SudokuJudge()

    rows = []
    for lo in range(0, N, BATCH):
        chunk = idx[lo:lo + BATCH]
        puzzles = torch.tensor([[int(c) for c in ds[i]["puzzle"]] for i in chunk])
        sols = torch.tensor([[int(c) for c in ds[i]["solution"]] for i in chunk])
        with torch.no_grad():
            grids, trace, _ = solver.solve(puzzles.to(device), num_steps=81,
                                           conf_threshold=TAU, return_trace=True)
        grids = grids.cpu()
        solved = judge.is_solved(grids)
        clues_ok = ((puzzles == 0) | (grids == puzzles)).all(dim=1)
        steps = steps_per_board(trace)
        for b in range(len(chunk)):
            rows.append({"blanks": int((puzzles[b] == 0).sum()),
                         "valid": bool(solved[b] and clues_ok[b]),
                         "exact": bool((grids[b] == sols[b]).all()),
                         "steps": steps[b]})

    # step-0 calibration on the first ECE_N boards
    puzzles = torch.tensor([[int(c) for c in ds[i]["puzzle"]] for i in idx[:ECE_N]])
    sols = torch.tensor([[int(c) for c in ds[i]["solution"]] for i in idx[:ECE_N]])
    with torch.no_grad():
        logits = solver.model(puzzles.to(device),
                              torch.ones(len(puzzles), device=device))
    conf, pred = logits.softmax(dim=-1).max(dim=-1)
    mask = puzzles == 0
    conf, pred = conf.cpu()[mask], pred.cpu()[mask] + 1
    correct = pred == sols[mask]

    def agg(rs):
        n = len(rs)
        return {"n": n,
                "valid": round(sum(r["valid"] for r in rs) / n, 4),
                "exact": round(sum(r["exact"] for r in rs) / n, 4),
                "mean_steps": round(sum(r["steps"] for r in rs) / n, 2)}

    out = {"n": N, "seed": SEED, "tau": TAU,
           "overall": agg(rows),
           "by_blanks": {name: agg([r for r in rows if lo <= r["blanks"] <= hi])
                         for name, lo, hi in BANDS},
           "step0_calibration": {"n_puzzles": ECE_N,
                                 "n_masked_cells": int(mask.sum()),
                                 "mean_conf": round(conf.mean().item(), 4),
                                 "mean_acc": round(correct.float().mean().item(), 4),
                                 "ece": round(ece(conf, correct), 4)}}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
