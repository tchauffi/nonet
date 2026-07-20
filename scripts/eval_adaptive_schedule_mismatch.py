"""Artifact: paper/results/adaptive_schedule_mismatch.json.

The adaptive decoder conditions the model on t = the board's actual masked
fraction, which is faithful only for the linear schedule (for cosine-high,
masked fraction m corresponds to training time t = (2/pi) asin(m)). Does
that mismatch cost cosine-high-trained models anything? A/B per model:
fixed-81 (own-schedule pacing and conditioning) vs adaptive tau=0.999
(linear-t assumption) on the 17-givens and 28-36-givens bands of the
Sudoku-Extreme test split (same 2,000-puzzle band samples, seed 7, as
eval_schedule_gradient.py), for the in-distribution 8k checkpoints of
linear and cosine-high (3 seeds each).

Result at last run: no cost at 17 givens (solve starts at m = 1, where
t = m is right for every schedule); a consistent but sub-point cost at
28-36 givens (~-0.7pp for cosine-high vs ~-0.15pp for linear).

Run from the repo root: uv run python scripts/eval_adaptive_schedule_mismatch.py
"""
from __future__ import annotations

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
OUT = "paper/results/adaptive_schedule_mismatch.json"
GIVENS_BANDS = [(17, 17), (28, 36)]
CKPT_GLOB = "checkpoints/extreme-sched/sched-*/*/config.json"
SCHEDULERS = {"linear": LinearScheduler, "cosine-low": CosineScheduler,
              "cosine-high": CosineHighScheduler}
DECODERS = [("fixed81", dict(num_steps=81)),
            ("adaptive", dict(num_steps=81, conf_threshold=0.999))]


def load_bands():
    path = hf_hub_download("sapientinc/sudoku-extreme", "test.csv",
                           repo_type="dataset")
    df = pd.read_csv(path, dtype=str)
    df["givens"] = 81 - df["question"].str.count(r"\.")
    tok = lambda s: [0 if c == "." else int(c) for c in s]
    bands = {}
    for lo, hi in GIVENS_BANDS:
        sub = df[(df["givens"] >= lo) & (df["givens"] <= hi)]
        sub = sub.sample(n=min(PER_BAND, len(sub)), random_state=SEED)
        bands[f"{lo}-{hi}"] = torch.tensor([tok(q) for q in sub["question"]])
    return bands


def main():
    bands = load_bands()
    judge = SudokuJudge()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"seed": SEED, "per_band": PER_BAND, "ckpt_glob": CKPT_GLOB,
           "models": {}}

    for cfg_path in sorted(glob.glob(CKPT_GLOB)):
        cfg = json.load(open(cfg_path))
        if cfg["schedule"] == "cosine-low":
            continue
        final = os.path.join(os.path.dirname(cfg_path), "sudoku_dit_final.pt")
        sd = torch.load(final, map_location="cpu", weights_only=True)
        model = SudokuDiT(**config_from_state_dict(sd, cfg["num_heads"]))
        model.load_state_dict(sd)
        model.eval().to(device)
        solver = SudokuSolver(model, SCHEDULERS[cfg["schedule"]]())
        name = f"{cfg['schedule']}-s{cfg['seed']}"
        entry = {"schedule": cfg["schedule"], "seed": cfg["seed"]}
        for bname, puzzles in bands.items():
            for dec, kw in DECODERS:
                valid = torch.zeros(len(puzzles), dtype=torch.bool)
                for lo in range(0, len(puzzles), BATCH):
                    sl = slice(lo, lo + BATCH)
                    with torch.no_grad():
                        grids = solver.solve(puzzles[sl].to(device), **kw).cpu()
                    clues_ok = ((puzzles[sl] == 0)
                                | (grids == puzzles[sl])).all(dim=1)
                    valid[sl] = judge.is_solved(grids) & clues_ok
                entry[f"{bname}/{dec}"] = round(valid.float().mean().item(), 4)
        out["models"][name] = entry
        print(name, entry, flush=True)

    out["summary"] = {}
    metrics = [f"{b}/{d}" for b in bands for d, _ in DECODERS]
    for sched in sorted({e["schedule"] for e in out["models"].values()}):
        seeds = [e for e in out["models"].values() if e["schedule"] == sched]
        out["summary"][sched] = {
            m: round(sum(e[m] for e in seeds) / len(seeds), 4) for m in metrics}
        print(sched, out["summary"][sched], flush=True)

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
