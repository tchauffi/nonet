"""Artifact: paper/results/ritvik_restart_kcurve.json.

Verifier-guided restart sampling (cf. eval_restart_kcurve.py, which runs
on Sudoku-Extreme) applied to the training distribution: does it close
the released checkpoint's residual failures on Ritvik19?

Two panels, both with the released checkpoint and tau = 0.999:
  natural    -- the 16,000-puzzle natural-mix sample of the main eval
                (same seed-7 draw)
  stratified -- the 729-puzzle difficulty-stratified ablation set

Attempt 1 is the greedy adaptive decode; attempts 2..k re-solve only the
still-invalid boards with temperature-1 sampling (randomness enters at
the forced below-tau reveals). The exact checker accepts the first valid,
clue-consistent grid. Because retries touch only failures, the marginal
compute is proportional to the failure rate.

Run from the repo root: uv run python scripts/eval_restart_ritvik.py
"""
from __future__ import annotations

import json
import random

import torch
from datasets import load_dataset

from nonet.hub import load_solver
from nonet.sudokuer import SudokuJudge

SEED = 7
N_NATURAL = 16000
PER_BAND = 120
K = 64
TAU = 0.999
BATCH = 1024
OUT = "paper/results/ritvik_restart_kcurve.json"
BANDS = [(lo, lo + 4) for lo in range(30, 65, 5)]
KS = [1, 2, 4, 8, 16, 32, 64]


def stratified_indices(ds):
    rng = random.Random(SEED)
    order = list(range(len(ds)))
    rng.shuffle(order)
    picked = {b: [] for b in BANDS}
    for i in order:
        blanks = ds[i]["puzzle"].count("0")
        band = next((b for b in BANDS if b[0] <= blanks <= b[1]), None)
        if band and len(picked[band]) < PER_BAND:
            picked[band].append(i)
            if all(len(v) == PER_BAND for v in picked.values()):
                break
    return [i for b in BANDS for i in picked[b]]


def kcurve(solver, judge, puzzles, device):
    n = len(puzzles)
    keep = puzzles != 0
    g = torch.Generator(device=device).manual_seed(SEED)
    solved_at = torch.zeros(n, dtype=torch.long)          # 0 = never solved
    with torch.no_grad():
        for attempt in range(1, K + 1):
            idx = (solved_at == 0).nonzero(as_tuple=True)[0]
            if len(idx) == 0:
                break
            for lo in range(0, len(idx), BATCH):
                sub = idx[lo:lo + BATCH]
                b = puzzles[sub].to(device)
                out = solver.solve(b.clone(), num_steps=81, conf_threshold=TAU,
                                   temperature=0.0 if attempt == 1 else 1.0,
                                   generator=g)
                ok = judge.is_solved(out) & ((out == b) | ~keep[sub].to(device)).all(dim=1)
                solved_at[sub[ok.cpu()]] = attempt
            print(f"  attempt {attempt:>3d} | solved "
                  f"{(solved_at > 0).float().mean():.5f} | "
                  f"active {int((solved_at == 0).sum())}", flush=True)
    return solved_at


def summarize(solved_at, hard):
    rows = []
    for k in KS:
        ok = (solved_at > 0) & (solved_at <= k)
        rows.append({"k": k,
                     "valid": round(ok.float().mean().item(), 5),
                     "hard_valid": round(ok[hard].float().mean().item(), 5),
                     "failing": int((~ok).sum())})
    return rows


def main():
    ds = load_dataset("Ritvik19/Sudoku-Dataset", split="validation")
    solver = load_solver(device="cuda" if torch.cuda.is_available() else "cpu")
    device = next(solver.model.parameters()).device
    judge = SudokuJudge()
    out = {"seed": SEED, "tau": TAU, "k": K, "panels": {}}

    nat_idx = random.Random(SEED).sample(range(len(ds)), N_NATURAL)
    str_idx = stratified_indices(ds)
    for name, idx in (("natural", nat_idx), ("stratified", str_idx)):
        puzzles = torch.tensor([[int(c) for c in ds[i]["puzzle"]] for i in idx])
        hard = torch.tensor([ds[i]["puzzle"].count("0") >= 60 for i in idx])
        print(f"{name}: n={len(idx)}", flush=True)
        solved_at = kcurve(solver, judge, puzzles, device)
        out["panels"][name] = {"n": len(idx),
                               "curve": summarize(solved_at, hard)}
        for row in out["panels"][name]["curve"]:
            print(" ", row, flush=True)

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
