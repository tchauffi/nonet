"""Artifact: paper/results/decoding_ablation.json (Table "Fixed vs. adaptive").

Fixed-schedule (N=27, N=81) vs confidence-adaptive (tau=0.99, 0.999) decoding
on a difficulty-stratified 729-puzzle evaluation: 120 validation puzzles per
5-blank band from 30-34 up to 60-64 (except 55-59, where the split has only
9; "hard" = the 60-64 band), so the hard tail is over-weighted relative to
the natural mix.

Run from the repo root: uv run python scripts/eval_decoding.py
"""
from __future__ import annotations

import json
import random

import torch
from datasets import load_dataset

from nonet.hub import load_solver
from nonet.sudokuer import SudokuJudge

SEED = 7
PER_BAND = 120
BATCH = 256
OUT = "paper/results/decoding_ablation.json"
BANDS = [(lo, lo + 4) for lo in range(30, 65, 5)]  # 30-34 ... 60-64
DECODERS = [("fixed-27", dict(num_steps=27)),
            ("fixed-81", dict(num_steps=81)),
            ("adaptive-0.99", dict(num_steps=81, conf_threshold=0.99)),
            ("adaptive-0.999", dict(num_steps=81, conf_threshold=0.999))]


def steps_per_board(trace):
    return [next(s for s, snap in enumerate(trace) if (snap[b] != 0).all())
            for b in range(trace[0].shape[0])]


def main():
    ds = load_dataset("Ritvik19/Sudoku-Dataset", split="validation")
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

    solver = load_solver(device="cuda" if torch.cuda.is_available() else "cpu")
    device = next(solver.model.parameters()).device
    judge = SudokuJudge()
    idx = [i for b in BANDS for i in picked[b]]
    puzzles = torch.tensor([[int(c) for c in ds[i]["puzzle"]] for i in idx])
    hard = torch.tensor([ds[i]["puzzle"].count("0") >= 60 for i in idx])

    out = {"n": len(idx), "seed": SEED, "per_band": PER_BAND,
           "bands": [f"{lo}-{hi}" for lo, hi in BANDS], "decoders": {}}
    for name, kw in DECODERS:
        valid = torch.zeros(len(idx), dtype=torch.bool)
        steps = torch.zeros(len(idx))
        for lo in range(0, len(idx), BATCH):
            sl = slice(lo, lo + BATCH)
            with torch.no_grad():
                grids, trace, _ = solver.solve(puzzles[sl].to(device),
                                               return_trace=True, **kw)
            grids = grids.cpu()
            clues_ok = ((puzzles[sl] == 0) | (grids == puzzles[sl])).all(dim=1)
            valid[sl] = judge.is_solved(grids) & clues_ok
            steps[sl] = torch.tensor(steps_per_board(trace), dtype=torch.float)
        out["decoders"][name] = {
            "valid": round(valid.float().mean().item(), 4),
            "hard_valid": round(valid[hard].float().mean().item(), 4),
            "mean_steps": round(steps.mean().item(), 2),
            "hard_mean_steps": round(steps[hard].mean().item(), 2)}
        print(name, out["decoders"][name], flush=True)

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
