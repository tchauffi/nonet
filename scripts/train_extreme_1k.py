"""Artifact: paper/results/extreme_1k_<arm>.json.

The HRM/TRM data regime: train the default 1.28M SudokuDiT on only 1,000
Sudoku-Extreme training puzzles (they use ~1k examples plus heavy symmetry
augmentation; our standing recipe streams 3.8M fresh boards). Two arms:

  --augment 0   the 1k boards as-is (diffusion masking is the only
                augmentation)
  --augment 1   plus the Sudoku symmetry group, sampled per example per
                batch: digit relabeling (9!), transposition, band and
                within-band row permutations, stack and within-stack
                column permutations -- validity-preserving, the same
                family HRM/TRM use.

Schedule defaults to cosine-high (aligned with this target distribution;
see the schedule-gradient results). Eval: 1,024 held-out test puzzles,
adaptive tau=0.999, rating<=2 / >2 split -- same protocol as
train_extreme.py, so curves are comparable with the 3.8M-stream runs.

Run from the repo root:
    uv run python scripts/train_extreme_1k.py --augment 0
    uv run python scripts/train_extreme_1k.py --augment 1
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
from nonet.sudokuer import SudokuJudge

SCHEDULERS = {"linear": LinearScheduler, "cosine-low": CosineScheduler,
              "cosine-high": CosineHighScheduler}


def load_split(name):
    path = hf_hub_download("sapientinc/sudoku-extreme", f"{name}.csv",
                           repo_type="dataset")
    df = pd.read_csv(path, dtype=str)
    table = bytes.maketrans(b".", b"0")

    def col(c):
        raw = "".join(df[c]).encode().translate(table)
        return torch.from_numpy(
            (np.frombuffer(raw, np.uint8) - 48).reshape(-1, 81).copy())

    return col("question"), col("answer"), df["rating"].astype(int).to_numpy()


def rand_group_perm(B, g):
    """(B, 9) row (or column) permutation from the Sudoku symmetry group:
    permute the three bands, then the three rows inside each band."""
    band = torch.argsort(torch.rand(B, 3, generator=g), dim=1)      # (B, 3)
    inner = torch.argsort(torch.rand(B, 3, 3, generator=g), dim=2)  # (B, 3, 3)
    return (band.unsqueeze(-1) * 3 + torch.gather(
        inner, 1, band.unsqueeze(-1).expand(-1, -1, 3))).reshape(B, 9)


def augment(q, a, g):
    """Validity-preserving Sudoku symmetries, sampled per example: digit
    relabeling, optional transpose, band/row and stack/column permutations.
    Applied identically to puzzle and solution."""
    B = q.shape[0]
    q = q.view(B, 9, 9)
    a = a.view(B, 9, 9)
    flip = torch.rand(B, generator=g) < 0.5
    q = torch.where(flip.view(B, 1, 1), q.transpose(1, 2), q)
    a = torch.where(flip.view(B, 1, 1), a.transpose(1, 2), a)
    rows = rand_group_perm(B, g)
    cols = rand_group_perm(B, g)
    bidx = torch.arange(B).unsqueeze(-1)
    q, a = q[bidx, rows], a[bidx, rows]
    q = q.transpose(1, 2)[bidx, cols].transpose(1, 2)
    a = a.transpose(1, 2)[bidx, cols].transpose(1, 2)
    digit = torch.argsort(torch.rand(B, 9, generator=g), dim=1) + 1  # (B, 9)
    digit = torch.cat([torch.zeros(B, 1, dtype=torch.long), digit], dim=1)
    q = torch.gather(digit, 1, q.reshape(B, 81))
    a = torch.gather(digit, 1, a.reshape(B, 81))
    return q, a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-train", type=int, default=1000)
    p.add_argument("--augment", type=int, default=1)
    p.add_argument("--schedule", default="cosine-high",
                   choices=sorted(SCHEDULERS))
    p.add_argument("--max-steps", type=int, default=30_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=2_500)
    p.add_argument("--eval-n", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    arm = f"{'aug' if args.augment else 'noaug'}-{args.schedule}"
    out_path = f"paper/results/extreme_1k_{arm}.json"
    ckpt_dir = Path(f"checkpoints/extreme-1k/{arm}/s{args.seed}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tq, ta, _ = load_split("train")
    sel = torch.randperm(len(tq), generator=g)[: args.n_train]
    tq, ta = tq[sel].long(), ta[sel].long()
    vq, va, vr = load_split("test")
    vsel = torch.randperm(len(vq), generator=g)[: args.eval_n]
    vq, vr = vq[vsel].long().to(device), vr[vsel.numpy()]
    easy = torch.from_numpy(vr <= 2).to(device)
    print(f"{arm}: train {len(tq)} | eval {len(vq)} | {device}", flush=True)

    model = SudokuDiT(hidden_size=128, num_heads=4, mlp_ratio=4.0,
                      num_blocks=4, grid_size=9).to(device)
    solver = SudokuSolver(model, SCHEDULERS[args.schedule]())
    judge = SudokuJudge()
    opt = AdamW(model.parameters(), lr=args.lr,
                weight_decay=args.weight_decay)
    lr_sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / args.warmup_steps, 1.0))

    history = []
    t0 = time.time()
    model.train()
    for step in range(args.max_steps):
        idx = torch.randint(len(tq), (args.batch_size,), generator=g)
        q, a = tq[idx], ta[idx]
        if args.augment:
            q, a = augment(q, a, g)
        x = a.to(device)
        keep = q.to(device) != 0
        if step % 500 == 0:
            loss, m = solver.loss(x, keep=keep, return_metrics=True)
            print(f"{arm} step {step:>6d} | loss {loss.item():.4f} | "
                  f"cell_acc {m['cell_acc']:.3f} | {time.time()-t0:.0f}s",
                  flush=True)
        else:
            loss = solver.loss(x, keep=keep)
        loss.backward()
        opt.step()
        lr_sched.step()
        opt.zero_grad()

        if step > 0 and step % args.eval_every == 0:
            model.eval()
            with torch.no_grad():
                pred = solver.solve(vq.clone(), num_steps=81,
                                    conf_threshold=0.999)
                clues_ok = ((pred == vq) | (vq == 0)).all(dim=1)
                valid = judge.is_solved(pred) & clues_ok
            rec = {"step": step,
                   "valid": round(valid.float().mean().item(), 4),
                   "valid_rating<=2": round(valid[easy].float().mean().item(), 4),
                   "valid_rating>2": round(valid[~easy].float().mean().item(), 4)}
            history.append(rec)
            print(f"EVAL {arm} {rec}", flush=True)
            model.train()

    torch.save(model.state_dict(), ckpt_dir / "sudoku_dit_final.pt")
    with open(ckpt_dir / "config.json", "w") as f:
        json.dump({"schedule": args.schedule, "seed": args.seed,
                   "n_train": args.n_train, "augment": bool(args.augment),
                   "max_steps": args.max_steps, "hidden_size": 128,
                   "num_heads": 4, "num_blocks": 4}, f, indent=1)
    with open(out_path, "w") as f:
        json.dump({"args": vars(args), "history": history}, f, indent=2)
    print("done; wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
