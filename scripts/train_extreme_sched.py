"""Train the masking-schedule ablation *in-distribution* on Sudoku-Extreme.

Companion to the Ritvik19 schedule ablation (checkpoints/ablate/sched-*)
and the zero-shot givens gradient (eval_schedule_gradient.py): trains the
default 128/4/4 SudokuDiT under linear / cosine-low / cosine-high masking
schedules on the Sudoku-Extreme 3.8M-puzzle training split, same recipe
and 8k-step budget as the original ablation, three seeds per schedule.
Removing the distribution shift entirely: if the mask-fraction alignment
mechanism is right, cosine-high should still win at 17 givens when
evaluated in-distribution (eval_schedule_gradient.py --ckpt-glob
"checkpoints/extreme-sched/sched-*/*/config.json").

Checkpoints land in checkpoints/extreme-sched/sched-<name>/s<seed>/
(config.json + sudoku_dit_final.pt); runs whose final checkpoint already
exists are skipped, so the script is resumable.

Run from the repo root: uv run python scripts/train_extreme_sched.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from torch.optim import AdamW

from nonet.model import SudokuDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import CosineHighScheduler, CosineScheduler, LinearScheduler

SCHEDULERS = {"linear": LinearScheduler, "cosine-low": CosineScheduler,
              "cosine-high": CosineHighScheduler}


def load_train_split():
    path = hf_hub_download("sapientinc/sudoku-extreme", "train.csv",
                           repo_type="dataset")
    df = pd.read_csv(path, dtype=str)
    table = bytes.maketrans(b".", b"0")

    def col(c):
        raw = "".join(df[c]).encode().translate(table)
        return torch.from_numpy(
            (np.frombuffer(raw, np.uint8) - 48).reshape(-1, 81).copy())

    return col("question"), col("answer")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-steps", type=int, default=8_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--schedules", default="linear,cosine-low,cosine-high")
    p.add_argument("--ckpt-root", default="checkpoints/extreme-sched")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("loading data...", flush=True)
    tq, ta = load_train_split()
    print(f"train {len(tq)} puzzles | device {device}", flush=True)

    for sched_name in args.schedules.split(","):
        for seed in (int(s) for s in args.seeds.split(",")):
            ckpt_dir = Path(args.ckpt_root) / f"sched-{sched_name}" / f"s{seed}"
            final = ckpt_dir / "sudoku_dit_final.pt"
            if final.exists():
                print(f"skip {ckpt_dir} (exists)", flush=True)
                continue
            ckpt_dir.mkdir(parents=True, exist_ok=True)

            torch.manual_seed(seed)
            g = torch.Generator().manual_seed(seed)
            model = SudokuDiT(hidden_size=128, num_heads=4, mlp_ratio=4.0,
                              num_blocks=4, grid_size=9).to(device)
            solver = SudokuSolver(model, SCHEDULERS[sched_name]())
            opt = AdamW(model.parameters(), lr=args.lr,
                        weight_decay=args.weight_decay)
            lr_sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda s: min((s + 1) / args.warmup_steps, 1.0))

            t0 = time.time()
            model.train()
            for step in range(args.max_steps):
                idx = torch.randint(len(tq), (args.batch_size,), generator=g)
                x = ta[idx].long().to(device)
                keep = tq[idx].to(device) != 0   # conditional: clues never masked
                if step % args.log_every == 0:
                    loss, m = solver.loss(x, keep=keep, return_metrics=True)
                    print(f"{sched_name}-s{seed} step {step:>5d} | "
                          f"loss {loss.item():.4f} | cell_acc {m['cell_acc']:.3f} | "
                          f"{time.time()-t0:.0f}s", flush=True)
                else:
                    loss = solver.loss(x, keep=keep)
                loss.backward()
                opt.step()
                lr_sched.step()
                opt.zero_grad()

            torch.save(model.state_dict(), final)
            with open(ckpt_dir / "config.json", "w") as f:
                json.dump({"schedule": sched_name, "seed": seed,
                           "max_steps": args.max_steps, "hidden_size": 128,
                           "num_heads": 4, "num_blocks": 4,
                           "data": "sapientinc/sudoku-extreme train"}, f, indent=1)
            print(f"saved {final} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
