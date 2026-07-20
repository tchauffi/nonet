"""Artifact: paper/results/unique_hard_ablation.json.

Companion to eval_decoding.py and eval_schedule.py on a *uniquely-solvable*
hard set. The stratified evaluation's 60-64-blank "hard" band is almost
entirely multi-solution (uniqueness_audit.json: 1/250 unique, 249/250 with
>=1,000 completions), so its valid rates grade an any-legal-completion
target. This script reruns both ablations on the Sudoku-Extreme test
split's 17-clue puzzles (64 blanks, every puzzle uniquely solvable, so
valid = exact): the unique analog of the hard band, zero-shot for every
model evaluated.

Part 1: released checkpoint under fixed-27/81 and adaptive tau=0.99/0.999.
Part 2: the nine schedule-ablation checkpoints (checkpoints/ablate/sched-*,
8k steps, 3 seeds per schedule), own-schedule fixed decode at N=27/81,
with an across-seed summary.

Run from the repo root: uv run python scripts/eval_unique_hard.py
"""
from __future__ import annotations

import glob
import json
import os

import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from nonet.hub import BASE_REPO, config_from_state_dict, load_solver
from nonet.model import SudokuDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import CosineHighScheduler, CosineScheduler, LinearScheduler
from nonet.sudokuer import SudokuJudge

BATCH = 512
OUT = "paper/results/unique_hard_ablation.json"
SCHEDULERS = {"linear": LinearScheduler, "cosine-low": CosineScheduler,
              "cosine-high": CosineHighScheduler}
DECODERS = [("fixed-27", dict(num_steps=27)),
            ("fixed-81", dict(num_steps=81)),
            ("adaptive-0.99", dict(num_steps=81, conf_threshold=0.99)),
            ("adaptive-0.999", dict(num_steps=81, conf_threshold=0.999))]


def load_17clue():
    path = hf_hub_download("sapientinc/sudoku-extreme", "test.csv",
                           repo_type="dataset")
    df = pd.read_csv(path, dtype=str)
    df["givens"] = 81 - df["question"].str.count(r"\.")
    df = df[df["givens"] == 17].reset_index(drop=True)
    tok = lambda s: [0 if c == "." else int(c) for c in s]
    puzzles = torch.tensor([tok(q) for q in df["question"]])
    sols = torch.tensor([tok(a) for a in df["answer"]])
    return puzzles, sols


def steps_per_board(trace):
    return [next(s for s, snap in enumerate(trace) if (snap[b] != 0).all())
            for b in range(trace[0].shape[0])]


def run_eval(solver, puzzles, sols, judge, device, want_steps=False, **kw):
    n = len(puzzles)
    valid = torch.zeros(n, dtype=torch.bool)
    exact = torch.zeros(n, dtype=torch.bool)
    steps = torch.zeros(n)
    for lo in range(0, n, BATCH):
        sl = slice(lo, lo + BATCH)
        with torch.no_grad():
            if want_steps:
                grids, trace, _ = solver.solve(puzzles[sl].to(device),
                                               return_trace=True, **kw)
                steps[sl] = torch.tensor(steps_per_board(trace),
                                         dtype=torch.float)
            else:
                grids = solver.solve(puzzles[sl].to(device), **kw)
        grids = grids.cpu()
        clues_ok = ((puzzles[sl] == 0) | (grids == puzzles[sl])).all(dim=1)
        valid[sl] = judge.is_solved(grids) & clues_ok
        exact[sl] = (grids == sols[sl]).all(dim=1)
    entry = {"valid": round(valid.float().mean().item(), 4),
             "exact": round(exact.float().mean().item(), 4)}
    if want_steps:
        entry["mean_steps"] = round(steps.mean().item(), 2)
    return entry


def main():
    puzzles, sols = load_17clue()
    judge = SudokuJudge()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"n": len(puzzles), "source": "sapientinc/sudoku-extreme test, givens=17",
           "decoding": {}, "schedule": {}}
    print(f"{len(puzzles)} 17-clue puzzles on {device}", flush=True)

    # Part 1: released checkpoint, fixed vs adaptive
    solver = load_solver(BASE_REPO, device=device)
    for name, kw in DECODERS:
        out["decoding"][name] = run_eval(solver, puzzles, sols, judge, device,
                                         want_steps="conf_threshold" in kw, **kw)
        print(name, out["decoding"][name], flush=True)

    # Part 2: schedule-ablation checkpoints, own-schedule fixed decode
    for cfg_path in sorted(glob.glob("checkpoints/ablate/sched-*/*/config.json")):
        cfg = json.load(open(cfg_path))
        final = os.path.join(os.path.dirname(cfg_path), "sudoku_dit_final.pt")
        if not os.path.exists(final):
            continue
        sd = torch.load(final, map_location="cpu", weights_only=True)
        model = SudokuDiT(**config_from_state_dict(sd, cfg["num_heads"]))
        model.load_state_dict(sd)
        model.eval().to(device)
        msolver = SudokuSolver(model, SCHEDULERS[cfg["schedule"]]())
        entry = {"schedule": cfg["schedule"], "seed": cfg["seed"]}
        for n_steps in (27, 81):
            r = run_eval(msolver, puzzles, sols, judge, device,
                         num_steps=n_steps)
            entry[f"valid@{n_steps}"] = r["valid"]
        base = os.path.basename(os.path.dirname(os.path.dirname(cfg_path)))
        out["schedule"][f"{base}-s{cfg['seed']}"] = entry
        print(f"{base}-s{cfg['seed']}", entry, flush=True)

    out["schedule_summary"] = {}
    for sched in sorted({e["schedule"] for e in out["schedule"].values()}):
        vals = {m: [e[m] for e in out["schedule"].values()
                    if e["schedule"] == sched] for m in ("valid@27", "valid@81")}
        out["schedule_summary"][sched] = {
            "n_seeds": len(vals["valid@81"]),
            **{m: {"mean": round(sum(v) / len(v), 4),
                   "min": min(v), "max": max(v)} for m, v in vals.items()}}
        print(sched, out["schedule_summary"][sched], flush=True)

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
