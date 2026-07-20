"""Train GridDiT on the maze path-planning task with the released Sudoku
recipe (conditional masked-diffusion, same optimizer/warmup/budget), one run
per masking schedule -- the transfer test for the paper's schedule-alignment
rule on a task outside the all-different constraint family.

    uv run python scripts/gen_maze_data.py                 # once
    uv run python scripts/train_maze.py --schedule linear --seed 42

Reuses SudokuSolver untouched: its loss and greedy adaptive/fixed decoding are
vocabulary-agnostic (MASK token 0, classes 1..C); Sudoku-specific extras
(constraint tie-break, ancestral sampling) are simply not used here.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from nonet.maze import MASK, MazeJudge
from nonet.model import GridDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import CosineHighScheduler, CosineScheduler, LinearScheduler

SCHEDULERS = {"linear": LinearScheduler, "cosine-low": CosineScheduler,
              "cosine-high": CosineHighScheduler}


def load_split(path: Path, device=None):
    d = np.load(path)
    q = torch.from_numpy(d["question"].astype(np.int64))
    a = torch.from_numpy(d["answer"].astype(np.int64))
    lens = torch.from_numpy(d["path_len"].astype(np.int64))
    if device:
        q, a, lens = q.to(device), a.to(device), lens.to(device)
    return q, a, lens


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-steps", type=int, default=8_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=1_000)
    p.add_argument("--eval-n", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--num-blocks", type=int, default=4)
    p.add_argument("--schedule", default="linear", choices=sorted(SCHEDULERS))
    p.add_argument("--data-dir", default="data/maze")
    p.add_argument("--side", type=int, default=15)
    p.add_argument("--ckpt-dir", default=None,
                   help="default: checkpoints/maze-<schedule>-s<seed>")
    p.add_argument("--out", default=None,
                   help="default: paper/results/maze_<schedule>_s<seed>.json")
    args = p.parse_args()

    schedule, seed = args.schedule, args.seed
    ckpt_dir = Path(args.ckpt_dir or f"checkpoints/maze-{schedule}-s{seed}")
    out_path = args.out or f"paper/results/maze_{schedule}_s{seed}.json"

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Path(args.data_dir)

    tq, ta, _ = load_split(data / f"train_{args.side}x{args.side}.npz")
    vq, va, vlens = load_split(data / f"val_{args.side}x{args.side}.npz")
    g = torch.Generator().manual_seed(seed)
    vsel = torch.randperm(len(vq), generator=g)[: args.eval_n]
    vq, va, vlens = vq[vsel].to(device), va[vsel].to(device), vlens[vsel]
    cuts = np.percentile(vlens.numpy(), [33.3, 66.7]).astype(int)
    bands = {"short": vlens <= cuts[0],
             "mid": (vlens > cuts[0]) & (vlens <= cuts[1]),
             "long": vlens > cuts[1]}
    bands = {k: v.to(device) for k, v in bands.items()}
    max_blanks = int((vq == MASK).sum(dim=1).max())
    print(f"train {len(tq)} | eval {len(vq)} | path-len band cuts {cuts.tolist()} "
          f"| blanks/board {max_blanks}", flush=True)

    model = GridDiT(hidden_size=args.hidden_size, num_heads=args.num_heads,
                    mlp_ratio=4.0, num_blocks=args.num_blocks,
                    grid_size=args.side, num_classes=3).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model {args.hidden_size}/{args.num_heads}/{args.num_blocks}: "
          f"{n_params / 1e6:.2f}M params | schedule {schedule} | seed {seed}",
          flush=True)
    solver = SudokuSolver(model, SCHEDULERS[schedule]())
    judge = MazeJudge(side=args.side)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / args.warmup_steps, 1.0))

    def evaluate(step):
        model.eval()
        rec = {"step": step}
        with torch.no_grad():
            for name, kw in (("adaptive",
                              dict(num_steps=max_blanks, conf_threshold=0.999)),
                             ("fixed27", dict(num_steps=27))):
                pred = solver.solve(vq.clone(), **kw)
                valid = judge.is_valid(pred, vq)
                rec[f"valid_{name}"] = round(valid.float().mean().item(), 4)
                rec[f"exact_{name}"] = round(
                    (pred == va).all(dim=1).float().mean().item(), 4)
                for band, m in bands.items():
                    rec[f"valid_{name}_{band}"] = round(
                        valid[m].float().mean().item(), 4)
        model.train()
        return rec

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history = []
    t0 = time.time()
    model.train()
    for step in range(args.max_steps):
        idx = torch.randint(len(tq), (args.batch_size,), generator=g)
        x = ta[idx].to(device)
        keep = tq[idx].to(device) != MASK   # walls + start/goal never masked
        log = step % args.log_every == 0
        out = solver.loss(x, keep=keep, return_metrics=log)
        if log:
            loss, m = out
            print(f"step {step:>5d} | loss {loss.item():.4f} | "
                  f"cell_acc {m['cell_acc']:.3f} | {time.time() - t0:.0f}s",
                  flush=True)
        else:
            loss = out
        loss.backward()
        opt.step()
        sched.step()
        opt.zero_grad()

        if step > 0 and step % args.eval_every == 0:
            rec = evaluate(step)
            history.append(rec)
            print(f"EVAL {rec}", flush=True)

    rec = evaluate(args.max_steps)
    history.append(rec)
    print(f"FINAL {rec}", flush=True)

    torch.save(model.state_dict(), ckpt_dir / "maze_dit_final.pt")
    with open(ckpt_dir / "config.json", "w") as f:
        json.dump({"schedule": schedule, "seed": seed,
                   "max_steps": args.max_steps, "side": args.side,
                   "hidden_size": args.hidden_size,
                   "num_heads": args.num_heads,
                   "num_blocks": args.num_blocks}, f, indent=1)
    with open(out_path, "w") as f:
        json.dump({"args": vars(args), "n_params": n_params,
                   "band_cuts": cuts.tolist(), "history": history}, f, indent=2)
    print("done; wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
