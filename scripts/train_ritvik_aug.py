"""Artifact: paper/results/ritvik_aug_ablation.json (+ checkpoints for the
zero-shot transfer eval).

Does symmetry augmentation improve the *main* recipe? The released model
trains on a <1-epoch fresh-board stream with no augmentation (nothing to
overfit); but the 1k-example experiment showed the Sudoku symmetry group
does more than fight overfitting. Matched A/B: 1.28M / linear schedule /
8k steps on a 2M-board subset of Ritvik19, with and without per-batch
symmetry augmentation (digit relabel, transpose, band/row + stack/col
permutations), three seeds per arm, identical pipeline otherwise.

Each run is evaluated in-distribution on the stratified 729 set
(fixed-81 decode; valid + hard band) inline; zero-shot transfer is
measured afterwards with eval_schedule_gradient.py --ckpt-glob on each
arm's checkpoints:

    uv run python scripts/eval_schedule_gradient.py \\
        --ckpt-glob "checkpoints/ritvik-aug/noaug/*/config.json" \\
        --out paper/results/ritvik_aug_gradient_noaug.json
    uv run python scripts/eval_schedule_gradient.py \\
        --ckpt-glob "checkpoints/ritvik-aug/aug/*/config.json" \\
        --out paper/results/ritvik_aug_gradient_aug.json

Run from the repo root: uv run python scripts/train_ritvik_aug.py
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from torch.optim import AdamW

from nonet.model import SudokuDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import LinearScheduler
from nonet.sudokuer import SudokuJudge

N_TRAIN = 2_000_000
MAX_STEPS = 8_000
BATCH = 256
LR = 3e-4
WD = 1e-3
WARMUP = 200
SEEDS = (42, 43, 44)
EVAL_SEED = 7
PER_BAND = 120
OUT = "paper/results/ritvik_aug_ablation.json"
CKPT_ROOT = Path("checkpoints/ritvik-aug")
BANDS = [(lo, lo + 4) for lo in range(30, 65, 5)]


def to_tensor(strings):
    raw = "".join(strings).encode()
    return torch.from_numpy(
        (np.frombuffer(raw, np.uint8) - 48).reshape(-1, 81).copy())


def rand_group_perm(B, g):
    band = torch.argsort(torch.rand(B, 3, generator=g), dim=1)
    inner = torch.argsort(torch.rand(B, 3, 3, generator=g), dim=2)
    return (band.unsqueeze(-1) * 3 + torch.gather(
        inner, 1, band.unsqueeze(-1).expand(-1, -1, 3))).reshape(B, 9)


def augment(q, a, g):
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
    digit = torch.argsort(torch.rand(B, 9, generator=g), dim=1) + 1
    digit = torch.cat([torch.zeros(B, 1, dtype=torch.long), digit], dim=1)
    q = torch.gather(digit, 1, q.reshape(B, 81))
    a = torch.gather(digit, 1, a.reshape(B, 81))
    return q, a


def stratified_puzzles(ds):
    rng = random.Random(EVAL_SEED)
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
    idx = [i for b in BANDS for i in picked[b]]
    puzzles = torch.tensor([[int(c) for c in ds[i]["puzzle"]] for i in idx])
    hard = torch.tensor([ds[i]["puzzle"].count("0") >= 60 for i in idx])
    return puzzles, hard


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("loading data...", flush=True)
    ds = load_dataset("Ritvik19/Sudoku-Dataset", split="train")
    sel = ds.select(range(0, len(ds), max(1, len(ds) // N_TRAIN))[:N_TRAIN])
    tq, ta = to_tensor(sel["puzzle"]), to_tensor(sel["solution"])
    vds = load_dataset("Ritvik19/Sudoku-Dataset", split="validation")
    ev_puzzles, ev_hard = stratified_puzzles(vds)
    judge = SudokuJudge()
    print(f"train {len(tq)} | eval {len(ev_puzzles)} | {device}", flush=True)

    out = {"n_train": len(tq), "max_steps": MAX_STEPS, "models": {}}
    if Path(OUT).exists():
        out = json.load(open(OUT))

    for arm in ("noaug", "aug"):
        for seed in SEEDS:
            name = f"{arm}-s{seed}"
            ckpt_dir = CKPT_ROOT / arm / f"s{seed}"
            final = ckpt_dir / "sudoku_dit_final.pt"
            if name in out["models"] and final.exists():
                print(f"skip {name} (exists)", flush=True)
                continue
            ckpt_dir.mkdir(parents=True, exist_ok=True)

            torch.manual_seed(seed)
            g = torch.Generator().manual_seed(seed)
            model = SudokuDiT(hidden_size=128, num_heads=4, mlp_ratio=4.0,
                              num_blocks=4, grid_size=9).to(device)
            solver = SudokuSolver(model, LinearScheduler())
            opt = AdamW(model.parameters(), lr=LR, weight_decay=WD)
            lr_sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda s: min((s + 1) / WARMUP, 1.0))

            t0 = time.time()
            model.train()
            for step in range(MAX_STEPS):
                idx = torch.randint(len(tq), (BATCH,), generator=g)
                q, a = tq[idx].long(), ta[idx].long()
                if arm == "aug":
                    q, a = augment(q, a, g)
                x = a.to(device)
                keep = q.to(device) != 0
                if step % 1000 == 0:
                    loss, m = solver.loss(x, keep=keep, return_metrics=True)
                    print(f"{name} step {step:>5d} | loss {loss.item():.4f} | "
                          f"cell_acc {m['cell_acc']:.3f} | {time.time()-t0:.0f}s",
                          flush=True)
                else:
                    loss = solver.loss(x, keep=keep)
                loss.backward()
                opt.step()
                lr_sched.step()
                opt.zero_grad()

            torch.save(model.state_dict(), final)
            with open(ckpt_dir / "config.json", "w") as f:
                json.dump({"schedule": "linear", "seed": seed,
                           "augment": arm == "aug", "max_steps": MAX_STEPS,
                           "hidden_size": 128, "num_heads": 4,
                           "num_blocks": 4,
                           "data": f"Ritvik19 {N_TRAIN}-subset"}, f, indent=1)

            model.eval()
            valid = torch.zeros(len(ev_puzzles), dtype=torch.bool)
            for lo in range(0, len(ev_puzzles), 512):
                sl = slice(lo, lo + 512)
                with torch.no_grad():
                    grids = solver.solve(ev_puzzles[sl].to(device),
                                         num_steps=81).cpu()
                clues_ok = ((ev_puzzles[sl] == 0)
                            | (grids == ev_puzzles[sl])).all(dim=1)
                valid[sl] = judge.is_solved(grids) & clues_ok
            entry = {"arm": arm, "seed": seed,
                     "valid@81": round(valid.float().mean().item(), 4),
                     "hard@81": round(valid[ev_hard].float().mean().item(), 4),
                     "seconds": round(time.time() - t0)}
            out["models"][name] = entry
            print(name, entry, flush=True)
            with open(OUT, "w") as f:
                json.dump(out, f, indent=1)

    out["summary"] = {}
    for arm in ("noaug", "aug"):
        seeds = [e for e in out["models"].values() if e["arm"] == arm]
        out["summary"][arm] = {
            m: {"mean": round(sum(e[m] for e in seeds) / len(seeds), 4),
                "min": min(e[m] for e in seeds),
                "max": max(e[m] for e in seeds)}
            for m in ("valid@81", "hard@81")}
        print(arm, out["summary"][arm], flush=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
