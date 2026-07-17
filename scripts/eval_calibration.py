"""Artifact: paper/results/calibration.json.

Step-0 calibration (mean confidence vs masked-cell accuracy, ECE, confidence
spread) on a fixed 200-puzzle validation sample, measured for:

- every saved checkpoint of the released 1.28M run (5k..50k steps), the
  "well calibrated at every training length" claim;
- the final checkpoints of any ablation runs under checkpoints/ablate/*
  (label-smoothing, unconditional), labeled from their config.json;
- legacy run 20260629-214815 (no config recorded; its calibration profile
  identifies it behaviorally).

Step 0 = one forward pass on the untouched puzzle at t = 1 (all blanks still
masked), the pass whose confidences drive the adaptive decoder's first and
largest reveal.

Run from the repo root: uv run python scripts/eval_calibration.py
"""
from __future__ import annotations

import glob
import json
import os
import random
import re

import torch
from datasets import load_dataset

from nonet.hub import config_from_state_dict
from nonet.model import SudokuDiT

N = 200
SEED = 7
OUT = "paper/results/calibration.json"


def ece(conf, correct, bins=10):
    e = 0.0
    for lo in torch.linspace(0, 1, bins + 1)[:-1]:
        m = (conf >= lo) & (conf < lo + 1 / bins)
        if m.any():
            e += m.float().mean().item() * abs(conf[m].mean().item()
                                               - correct[m].float().mean().item())
    return e


def measure(ckpt: str, puzzles, sols, mask, num_heads=4):
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = SudokuDiT(**config_from_state_dict(sd, num_heads=num_heads))
    model.load_state_dict(sd)
    model.eval()
    with torch.no_grad():
        logits = model(puzzles, torch.ones(len(puzzles)))
    conf, pred = logits.softmax(dim=-1).max(dim=-1)
    conf, pred = conf[mask], pred[mask] + 1
    correct = pred == sols[mask]
    return {"mean_conf": round(conf.mean().item(), 4),
            "mean_acc": round(correct.float().mean().item(), 4),
            "ece": round(ece(conf, correct), 4),
            "conf_std": round(conf.std().item(), 4)}


def main():
    ds = load_dataset("Ritvik19/Sudoku-Dataset", split="validation")
    idx = random.Random(SEED).sample(range(len(ds)), N)
    puzzles = torch.tensor([[int(c) for c in ds[i]["puzzle"]] for i in idx])
    sols = torch.tensor([[int(c) for c in ds[i]["solution"]] for i in idx])
    mask = puzzles == 0

    out = {"n_puzzles": N, "n_masked_cells": int(mask.sum()), "seed": SEED,
           "models": {}}

    # released run: calibration vs training length
    run = "checkpoints/20260629-084338"
    for ckpt in sorted(glob.glob(f"{run}/sudoku_dit_*.pt"),
                       key=lambda p: (p.endswith("final.pt"),
                                      int(re.findall(r"\d+", p)[-1] or 0))):
        step = "50000(final)" if ckpt.endswith("final.pt") \
            else re.findall(r"(\d+)\.pt", ckpt)[0]
        out["models"][f"base@{step}"] = measure(ckpt, puzzles, sols, mask)

    # legacy run with no recorded config
    out["models"]["run-214815-final"] = measure(
        "checkpoints/20260629-214815/sudoku_dit_final.pt", puzzles, sols, mask)

    # ablation-queue runs (config.json records what they are)
    for cfg_path in sorted(glob.glob("checkpoints/ablate/*/*/config.json")):
        d = os.path.dirname(cfg_path)
        final = os.path.join(d, "sudoku_dit_final.pt")
        if not os.path.exists(final):
            continue
        cfg = json.load(open(cfg_path))
        name = os.path.basename(os.path.dirname(os.path.dirname(cfg_path)))
        out["models"][name] = measure(final, puzzles, sols, mask,
                                      num_heads=cfg["num_heads"])

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["models"], indent=1))


if __name__ == "__main__":
    main()
