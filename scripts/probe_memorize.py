"""Artifact: paper/results/memorize_probe.json.

The "model is healthy on the plateau" claim: the same 1.28M architecture,
trained on ONE fixed batch of 256 boards, drives the loss to ~0 (memorizes),
showing the entropy-floor plateau on the full stream is a property of the
loss landscape, not a broken model or optimizer.

Run from the repo root: uv run python scripts/probe_memorize.py
"""
from __future__ import annotations

import json

import torch
from torch.optim import AdamW

from nonet.dataset import get_train_dataloader
from nonet.model import SudokuDiT
from nonet.pipeline import MASK_TOKEN, SudokuSolver
from nonet.schedueler import LinearScheduler

STEPS = 3000
OUT = "paper/results/memorize_probe.json"


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SudokuDiT(hidden_size=128, num_heads=4, mlp_ratio=4.0,
                      num_blocks=4, grid_size=9).to(device)
    solver = SudokuSolver(model, LinearScheduler())
    opt = AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)

    train_dl, _ = get_train_dataloader(batch_size=256, seed=42)
    batch = next(iter(train_dl))
    solutions = batch["solution"].to(device)
    keep = (batch["puzzle"] != MASK_TOKEN).to(device)

    curve = []
    for step in range(STEPS):
        loss = solver.loss(solutions, keep=keep)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            curve.append((step, round(loss.item(), 4)))
            if loss.item() < 0.01:
                break

    out = {"batch_size": 256, "model": "128/4/4 (1.28M)", "lr": 3e-4,
           "final_step": curve[-1][0], "final_loss": curve[-1][1],
           "reached_loss<0.01": curve[-1][1] < 0.01, "loss_curve": curve}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "loss_curve"},
                     indent=1))


if __name__ == "__main__":
    main()
