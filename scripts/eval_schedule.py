"""Artifact: paper/results/schedule_ablation.json (Table "Masking-schedule").

Evaluates the schedule-ablation models trained by the ablation queue
(checkpoints/ablate/sched-*, 8k steps each, identical data/recipe; one run
per seed) with a fixed-count decoder at N=27 and N=81, each model decoded
under its *own* training schedule, on the same difficulty-stratified
729-puzzle set as eval_decoding.py (120 puzzles per 5-blank band,
30-34 .. 60-64, except 55-59 where the split has only 9; "hard" = 60-64).
Runs are keyed by schedule and training
seed, with an across-seed mean/min/max summary per schedule.

Run from the repo root: uv run python scripts/eval_schedule.py
"""
from __future__ import annotations

import glob
import json
import os
import random

import torch
from datasets import load_dataset

from nonet.hub import config_from_state_dict
from nonet.model import SudokuDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import CosineHighScheduler, CosineScheduler, LinearScheduler
from nonet.sudokuer import SudokuJudge

SEED = 7
PER_BAND = 120
BATCH = 256
OUT = "paper/results/schedule_ablation.json"
BANDS = [(lo, lo + 4) for lo in range(30, 65, 5)]
SCHEDULERS = {"linear": LinearScheduler, "cosine-low": CosineScheduler,
              "cosine-high": CosineHighScheduler}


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


def main():
    ds = load_dataset("Ritvik19/Sudoku-Dataset", split="validation")
    idx = stratified_indices(ds)
    puzzles = torch.tensor([[int(c) for c in ds[i]["puzzle"]] for i in idx])
    hard = torch.tensor([ds[i]["puzzle"].count("0") >= 60 for i in idx])
    judge = SudokuJudge()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out = {"n": len(idx), "seed": SEED, "per_band": PER_BAND, "models": {}}
    for cfg_path in sorted(glob.glob("checkpoints/ablate/sched-*/*/config.json")):
        cfg = json.load(open(cfg_path))
        final = os.path.join(os.path.dirname(cfg_path), "sudoku_dit_final.pt")
        if not os.path.exists(final):
            continue
        sd = torch.load(final, map_location="cpu", weights_only=True)
        model = SudokuDiT(**config_from_state_dict(sd, cfg["num_heads"]))
        model.load_state_dict(sd)
        model.eval().to(device)
        solver = SudokuSolver(model, SCHEDULERS[cfg["schedule"]]())

        entry = {"schedule": cfg["schedule"], "train_steps": cfg["max_steps"],
                 "seed": cfg["seed"]}
        for n_steps in (27, 81):
            valid = torch.zeros(len(idx), dtype=torch.bool)
            for lo in range(0, len(idx), BATCH):
                sl = slice(lo, lo + BATCH)
                with torch.no_grad():
                    grids = solver.solve(puzzles[sl].to(device),
                                         num_steps=n_steps).cpu()
                clues_ok = ((puzzles[sl] == 0) | (grids == puzzles[sl])).all(dim=1)
                valid[sl] = judge.is_solved(grids) & clues_ok
            entry[f"valid@{n_steps}"] = round(valid.float().mean().item(), 4)
            entry[f"hard@{n_steps}"] = round(valid[hard].float().mean().item(), 4)
        base = os.path.basename(os.path.dirname(os.path.dirname(cfg_path)))
        name = f"{base}-s{cfg['seed']}"
        out["models"][name] = entry
        print(name, entry, flush=True)

        # decode-schedule mismatch probe: the cosine-low model decoded with the
        # linear reveal pacing ("mismatching hurts further")
        if cfg["schedule"] == "cosine-low":
            solver_mm = SudokuSolver(model, LinearScheduler())
            valid = torch.zeros(len(idx), dtype=torch.bool)
            for lo in range(0, len(idx), BATCH):
                sl = slice(lo, lo + BATCH)
                with torch.no_grad():
                    grids = solver_mm.solve(puzzles[sl].to(device),
                                            num_steps=27).cpu()
                clues_ok = ((puzzles[sl] == 0) | (grids == puzzles[sl])).all(dim=1)
                valid[sl] = judge.is_solved(grids) & clues_ok
            out["models"][name + "+linear-decode"] = {
                "schedule": "cosine-low model, linear decode",
                "valid@27": round(valid.float().mean().item(), 4),
                "hard@27": round(valid[hard].float().mean().item(), 4)}
            print(name + "+linear-decode",
                  out["models"][name + "+linear-decode"], flush=True)

    # across-seed summary per schedule (own-schedule decode entries only)
    metrics = ["valid@27", "hard@27", "valid@81", "hard@81"]
    out["summary"] = {}
    for sched in sorted({e["schedule"] for e in out["models"].values()
                         if "seed" in e}):
        vals = {m: [e[m] for e in out["models"].values()
                    if e.get("schedule") == sched] for m in metrics}
        out["summary"][sched] = {
            "n_seeds": len(next(iter(vals.values()))),
            **{m: {"mean": round(sum(v) / len(v), 4),
                   "min": min(v), "max": max(v)}
               for m, v in vals.items()}}
        print(sched, out["summary"][sched], flush=True)

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
