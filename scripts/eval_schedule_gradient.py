"""Artifact: paper/results/schedule_givens_gradient.json.

Mechanism check for the schedule-ranking inversion found by
eval_unique_hard.py: if cosine-high beats linear on 17-clue boards because
it concentrates training mass at high masked fractions (rather than being
generically more transfer-robust), its advantage should shrink -- and flip
back to linear -- as the givens count rises, *within* the same zero-shot,
all-unique Sudoku-Extreme test distribution.

Evaluates the nine schedule-ablation checkpoints (checkpoints/ablate/
sched-*, 8k steps, 3 seeds per schedule) with own-schedule fixed decode at
N=81 on per-givens-band samples of the Sudoku-Extreme test split, and
reports per-schedule seed summaries plus a rating breakdown (rating <= 2
vs deeper) per band, so a rating-composition confound is visible.

Run from the repo root: uv run python scripts/eval_schedule_gradient.py
The in-distribution rerun (checkpoints trained on Sudoku-Extreme's own
training split by train_extreme_sched.py) uses:
  uv run python scripts/eval_schedule_gradient.py \\
      --ckpt-glob "checkpoints/extreme-sched/sched-*/*/config.json" \\
      --out paper/results/extreme_schedule_gradient.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from nonet.hub import config_from_state_dict
from nonet.model import SudokuDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import CosineHighScheduler, CosineScheduler, LinearScheduler
from nonet.sudokuer import SudokuJudge

SEED = 7
PER_BAND = 2000
BATCH = 512
N_STEPS = 81
CKPT_GLOB = "checkpoints/ablate/sched-*/*/config.json"
OUT = "paper/results/schedule_givens_gradient.json"
GIVENS_BANDS = [(17, 17), (21, 23), (24, 25), (26, 27), (28, 36)]
SCHEDULERS = {"linear": LinearScheduler, "cosine-low": CosineScheduler,
              "cosine-high": CosineHighScheduler}


def load_bands():
    path = hf_hub_download("sapientinc/sudoku-extreme", "test.csv",
                           repo_type="dataset")
    df = pd.read_csv(path, dtype=str)
    df["rating"] = df["rating"].astype(int)
    df["givens"] = 81 - df["question"].str.count(r"\.")
    tok = lambda s: [0 if c == "." else int(c) for c in s]
    bands = {}
    for lo, hi in GIVENS_BANDS:
        sub = df[(df["givens"] >= lo) & (df["givens"] <= hi)]
        sub = sub.sample(n=min(PER_BAND, len(sub)), random_state=SEED)
        bands[f"{lo}-{hi}"] = {
            "puzzles": torch.tensor([tok(q) for q in sub["question"]]),
            "shallow": torch.tensor((sub["rating"] <= 2).to_numpy()),
            "n": len(sub),
            "frac_rating_le2": round((sub["rating"] <= 2).mean(), 4),
            "mean_blanks": round(float((81 - sub["givens"]).mean()), 1)}
    return bands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-glob", default=CKPT_GLOB)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    bands = load_bands()
    judge = SudokuJudge()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"seed": SEED, "per_band": PER_BAND, "n_steps": N_STEPS,
           "ckpt_glob": args.ckpt_glob,
           "bands": {k: {m: v[m] for m in ("n", "frac_rating_le2", "mean_blanks")}
                     for k, v in bands.items()},
           "models": {}}
    print({k: out["bands"][k] for k in out["bands"]}, flush=True)

    for cfg_path in sorted(glob.glob(args.ckpt_glob)):
        cfg = json.load(open(cfg_path))
        final = os.path.join(os.path.dirname(cfg_path), "sudoku_dit_final.pt")
        if not os.path.exists(final):
            continue
        sd = torch.load(final, map_location="cpu", weights_only=True)
        model = SudokuDiT(**config_from_state_dict(sd, cfg["num_heads"]))
        model.load_state_dict(sd)
        model.eval().to(device)
        solver = SudokuSolver(model, SCHEDULERS[cfg["schedule"]]())

        entry = {"schedule": cfg["schedule"], "seed": cfg["seed"]}
        for bname, band in bands.items():
            puzzles = band["puzzles"]
            valid = torch.zeros(len(puzzles), dtype=torch.bool)
            for lo in range(0, len(puzzles), BATCH):
                sl = slice(lo, lo + BATCH)
                with torch.no_grad():
                    grids = solver.solve(puzzles[sl].to(device),
                                         num_steps=N_STEPS).cpu()
                clues_ok = ((puzzles[sl] == 0) | (grids == puzzles[sl])).all(dim=1)
                valid[sl] = judge.is_solved(grids) & clues_ok
            sh = band["shallow"]
            entry[bname] = {
                "valid": round(valid.float().mean().item(), 4),
                "valid_rating_le2": round(valid[sh].float().mean().item(), 4),
                "valid_rating_gt2": round(valid[~sh].float().mean().item(), 4)}
        base = os.path.basename(os.path.dirname(os.path.dirname(cfg_path)))
        out["models"][f"{base}-s{cfg['seed']}"] = entry
        print(f"{base}-s{cfg['seed']}", entry, flush=True)

    out["summary"] = {}
    for sched in sorted({e["schedule"] for e in out["models"].values()}):
        seeds = [e for e in out["models"].values() if e["schedule"] == sched]
        out["summary"][sched] = {"n_seeds": len(seeds)}
        for bname in bands:
            vals = [e[bname]["valid"] for e in seeds]
            out["summary"][sched][bname] = {
                "mean": round(sum(vals) / len(vals), 4),
                "min": min(vals), "max": max(vals)}
        print(sched, out["summary"][sched], flush=True)

    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
