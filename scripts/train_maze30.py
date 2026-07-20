"""Train GridDiT on sapientinc/maze-30x30-hard-1k with the released recipe --
the HRM 1k-example regime, on HRM's own maze benchmark.

    uv run python scripts/train_maze30.py --schedule cosine-high

1,000 training mazes only, so augmentation carries the run (the Sudoku 1k
study found raw-1k training collapses while symmetry augmentation restores
the full-stream result): every batch draws a random dihedral transform
(8 orientations) per board. Eval reports the honest metric valid_shortest
(any optimal-length simple S->G path; shortest paths are ~1e7-fold degenerate
in these mazes, so exact match to the stored answer only grades tie-break
mimicry) alongside exact for HRM comparability.

Checkpoint selection uses a validation set held out from the TRAINING mazes
(--val-n, un-augmented); the test split is never read during training.
(Earlier versions selected on a 256-maze subset of the test split -- a
peak-picking leak flagged in review; results from those runs are biased.)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from nonet.maze import MASK, PATH, MazeJudge
from nonet.model import GridDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import CosineHighScheduler, CosineScheduler, LinearScheduler

import sys
sys.path.insert(0, str(Path(__file__).parent))
from eval_maze30 import load_split  # noqa: E402

SCHEDULERS = {"linear": LinearScheduler, "cosine-low": CosineScheduler,
              "cosine-high": CosineHighScheduler}


def dihedral(boards: torch.Tensor, ops: torch.Tensor, side: int) -> torch.Tensor:
    """Apply a per-board dihedral-group transform (0..7) to flat boards."""
    g = boards.view(-1, side, side)
    out = torch.empty_like(g)
    for k in range(8):
        m = ops == k
        if not m.any():
            continue
        sub = g[m]
        if k >= 4:
            sub = torch.flip(sub, dims=(2,))
        out[m] = torch.rot90(sub, k % 4, dims=(1, 2))
    return out.reshape(boards.shape)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-steps", type=int, default=20_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--lr-final-frac", type=float, default=0.1,
                   help="cosine-decay lr to this fraction by max-steps "
                        "(1.0 = constant lr after warmup)")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=2_000)
    p.add_argument("--val-n", type=int, default=128,
                   help="mazes held out from the TRAIN split for checkpoint "
                        "selection; the test split is never read here")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--num-blocks", type=int, default=4)
    p.add_argument("--schedule", default="cosine-high", choices=sorted(SCHEDULERS))
    p.add_argument("--no-aug", action="store_true",
                   help="disable dihedral augmentation (collapse control)")
    p.add_argument("--tau", type=float, default=0.999)
    p.add_argument("--init-from", default=None,
                   help="checkpoint .pt to continue training from")
    p.add_argument("--cache-dir", default="data/maze30")
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    tag = f"maze30-{args.schedule}{'-noaug' if args.no_aug else ''}-s{args.seed}"
    ckpt_dir = Path(args.ckpt_dir or f"checkpoints/{tag}")
    out_path = args.out or f"paper/results/{tag}.json"
    side = 30

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tq, ta, tr = load_split("train", Path(args.cache_dir))
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(tq), generator=g)
    vsel, tsel = perm[: args.val_n], perm[args.val_n:]
    vq, va, vr = tq[vsel].to(device), ta[vsel].to(device), tr[vsel].to(device)
    tq, ta = tq[tsel].to(device), ta[tsel].to(device)
    max_blanks = int((vq == MASK).sum(dim=1).max())
    print(f"train {len(tq)} mazes (aug={not args.no_aug}) | "
          f"val {len(vq)} (held out from train) | "
          f"blanks up to {max_blanks}", flush=True)

    model = GridDiT(hidden_size=args.hidden_size, num_heads=args.num_heads,
                    mlp_ratio=4.0, num_blocks=args.num_blocks,
                    grid_size=side, num_classes=3).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model {args.hidden_size}/{args.num_heads}/{args.num_blocks}: "
          f"{n_params / 1e6:.2f}M params | schedule {args.schedule}", flush=True)
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location=device))
        print(f"initialized from {args.init_from}", flush=True)
    solver = SudokuSolver(model, SCHEDULERS[args.schedule]())
    judge = MazeJudge(side=side)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    def lr_lambda(s):
        if s < args.warmup_steps:
            return (s + 1) / args.warmup_steps
        prog = (s - args.warmup_steps) / max(args.max_steps - args.warmup_steps, 1)
        return args.lr_final_frac + (1 - args.lr_final_frac) * 0.5 * (
            1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    def evaluate(step):
        model.eval()
        with torch.no_grad():
            pred = solver.solve(vq.clone(), num_steps=max_blanks,
                                conf_threshold=args.tau)
            v = judge.is_valid(pred, vq)
            vs = v & ((pred == PATH).sum(dim=1) == vr)
            rec = {"step": step,
                   "valid_any": round(v.float().mean().item(), 4),
                   "valid_shortest": round(vs.float().mean().item(), 4),
                   "exact": round((pred == va).all(dim=1).float().mean().item(), 4)}
        model.train()
        return rec

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best = {"step": -1, "valid_shortest": -1.0}
    t0 = time.time()
    model.train()
    for step in range(args.max_steps):
        idx = torch.randint(len(tq), (args.batch_size,), generator=g)
        x, q = ta[idx], tq[idx]
        if not args.no_aug:
            ops = torch.randint(8, (len(idx),), generator=g).to(device)
            x, q = dihedral(x, ops, side), dihedral(q, ops, side)
        keep = q != MASK                 # walls + start/goal never masked
        log = step % args.log_every == 0
        out = solver.loss(x, keep=keep, return_metrics=log)
        if log:
            loss, m = out
            print(f"step {step:>6d} | loss {loss.item():.4f} | "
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
            if rec["valid_shortest"] > best["valid_shortest"]:
                best = rec
                torch.save(model.state_dict(), ckpt_dir / "maze_dit_best.pt")
                print(f"BEST saved at step {step}", flush=True)

    rec = evaluate(args.max_steps)
    history.append(rec)
    if rec["valid_shortest"] > best["valid_shortest"]:
        best = rec
        torch.save(model.state_dict(), ckpt_dir / "maze_dit_best.pt")
    print(f"FINAL {rec} | BEST {best}", flush=True)

    torch.save(model.state_dict(), ckpt_dir / "maze_dit_final.pt")
    with open(ckpt_dir / "config.json", "w") as f:
        json.dump({"schedule": args.schedule, "seed": args.seed,
                   "max_steps": args.max_steps, "side": side,
                   "hidden_size": args.hidden_size,
                   "num_heads": args.num_heads,
                   "num_blocks": args.num_blocks,
                   "aug": not args.no_aug,
                   "val_n": args.val_n,
                   "val_indices": vsel.tolist()}, f, indent=1)
    with open(out_path, "w") as f:
        json.dump({"args": vars(args), "n_params": n_params,
                   "best": best, "history": history}, f, indent=2)
    print("done; wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
