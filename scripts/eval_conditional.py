"""Artifact: paper/results/conditional_ablation.json.

Conditional (released checkpoint) vs unconditional training
(checkpoints/ablate/uncond, identical recipe with --unconditional), decoded
identically (adaptive, tau=0.999, clues clamped):

- natural-mix validation puzzles with <=52 blanks (the "tied" regime);
- true solutions re-masked to exactly 64 blanks (the sparse-clue extreme);
- unconditional generation: stochastic ancestral sampling from an all-blank
  grid (temperature 1), fraction of valid complete boards.

Run from the repo root: uv run python scripts/eval_conditional.py
"""
from __future__ import annotations

import glob
import json
import os
import random

import torch
from datasets import load_dataset

from nonet.hub import BASE_REPO, config_from_state_dict, load_solver
from nonet.model import SudokuDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import LinearScheduler
from nonet.sudokuer import SudokuJudge

N_NATURAL = 4000
N_REMASK = 1024
N_GEN = 1024
REMASK_BLANKS = 64
SEED = 7
TAU = 0.999
BATCH = 256
OUT = "paper/results/conditional_ablation.json"


def load_uncond(device):
    cfgs = glob.glob("checkpoints/ablate/uncond/*/config.json")
    cfg = json.load(open(cfgs[0]))
    final = os.path.join(os.path.dirname(cfgs[0]), "sudoku_dit_final.pt")
    sd = torch.load(final, map_location="cpu", weights_only=True)
    model = SudokuDiT(**config_from_state_dict(sd, cfg["num_heads"]))
    model.load_state_dict(sd)
    return SudokuSolver(model.eval().to(device), LinearScheduler())


def batched_valid(solver, judge, puzzles, device):
    valid = torch.zeros(len(puzzles), dtype=torch.bool)
    for lo in range(0, len(puzzles), BATCH):
        sl = slice(lo, lo + BATCH)
        with torch.no_grad():
            grids = solver.solve(puzzles[sl].to(device), num_steps=81,
                                 conf_threshold=TAU).cpu()
        clues_ok = ((puzzles[sl] == 0) | (grids == puzzles[sl])).all(dim=1)
        valid[sl] = judge.is_solved(grids) & clues_ok
    return round(valid.float().mean().item(), 4)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    judge = SudokuJudge()
    solvers = {"conditional": load_solver(BASE_REPO, device=device),
               "unconditional": load_uncond(device)}

    ds = load_dataset("Ritvik19/Sudoku-Dataset", split="validation")
    rng = random.Random(SEED)
    idx = rng.sample(range(len(ds)), N_NATURAL * 2)
    nat = [i for i in idx if ds[i]["puzzle"].count("0") <= 52][:N_NATURAL]
    nat_puzzles = torch.tensor([[int(c) for c in ds[i]["puzzle"]] for i in nat])

    remask_src = rng.sample(range(len(ds)), N_REMASK)
    g = torch.Generator().manual_seed(SEED)
    remask_puzzles = []
    for i in remask_src:
        sol = torch.tensor([int(c) for c in ds[i]["solution"]])
        blank = torch.randperm(81, generator=g)[:REMASK_BLANKS]
        p = sol.clone()
        p[blank] = 0
        remask_puzzles.append(p)
    remask_puzzles = torch.stack(remask_puzzles)

    out = {"seed": SEED, "tau": TAU,
           "n_natural": len(nat), "n_remask": N_REMASK,
           "remask_blanks": REMASK_BLANKS, "n_generate": N_GEN, "models": {}}
    blank = torch.zeros(N_GEN, 81, dtype=torch.long)
    for name, solver in solvers.items():
        gen_valid = 0
        for lo in range(0, N_GEN, BATCH):
            with torch.no_grad():
                boards = solver.sample(blank[lo:lo + BATCH].to(device),
                                       num_steps=81).cpu()
            gen_valid += int(judge.is_solved(boards).sum())
        out["models"][name] = {
            "natural<=52_valid": batched_valid(solver, judge, nat_puzzles, device),
            f"remask{REMASK_BLANKS}_valid":
                batched_valid(solver, judge, remask_puzzles, device),
            "generate_valid": round(gen_valid / N_GEN, 4)}
        print(name, out["models"][name], flush=True)

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
