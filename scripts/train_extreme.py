"""Test run: train SudokuDiT with the released recipe on the Sudoku-Extreme
training split (sapientinc/sudoku-extreme, 3.8M puzzles) and evaluate on its
test split -- to separate the data gap from the architecture gap behind the
zero-shot transfer number.

    uv run python scripts/train_extreme.py --max-steps 20000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch.optim import AdamW

from nonet.model import SudokuDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import CosineHighScheduler, CosineScheduler, LinearScheduler
from nonet.sudokuer import SudokuJudge

SCHEDULERS = {"linear": LinearScheduler, "cosine-low": CosineScheduler,
              "cosine-high": CosineHighScheduler}


def load_split(name: str) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    path = hf_hub_download("sapientinc/sudoku-extreme", f"{name}.csv",
                           repo_type="dataset")
    df = pd.read_csv(path, dtype=str)
    table = bytes.maketrans(b".", b"0")

    def col(c):
        raw = "".join(df[c]).encode().translate(table)
        return torch.from_numpy(
            (np.frombuffer(raw, np.uint8) - 48).reshape(-1, 81).copy())

    return col("question"), col("answer"), df["rating"].astype(int).to_numpy()


def legal_wrong_digits(z_t):
    """Per cell, a wrong digit sampled uniformly from those *legal on the
    visible board* (no collision in the cell's row/col/box of z_t), plus a
    (B, 81) bool of cells where such a digit exists. A legal wrong digit is
    locally undetectable -- like the model's own decode mistakes, which are
    committed precisely because they fit everything visible."""
    B = z_t.shape[0]
    dev = z_t.device
    oh = F.one_hot(z_t.clamp(min=0), 10)[..., 1:].bool()              # (B,81,9)
    grid = oh.view(B, 9, 9, 9)
    idx = torch.arange(81, device=dev)
    r, c = idx // 9, idx % 9
    b = (r // 3) * 3 + (c // 3)
    boxes = grid.view(B, 3, 3, 3, 3, 9).any(dim=4).any(dim=2).reshape(B, 9, 9)
    seen = grid.any(dim=2)[:, r, :] | grid.any(dim=1)[:, c, :] | boxes[:, b, :]
    legal = ~seen              # own visible digit is seen, so never sampled
    has = legal.any(dim=-1)
    w = legal.float() + (~has).unsqueeze(-1).float()   # dummy rows: uniform
    d = torch.multinomial(w.view(-1, 9), 1).view(B, 81) + 1
    return d, has


def eraser_loss(solver, x, keep, corrupt_frac, corrupt_legal=False,
                return_metrics=False):
    """Masked CE extended for the eraser: after the usual forward masking, a
    fraction of the *visible* non-clue cells is overwritten with a wrong
    digit, and the loss covers every non-clue position -- masked cells (as in
    the base recipe), echoed-correct cells and corrupted cells alike, always
    targeting the true digit. p(visible digit) then becomes a calibrated
    is-this-committed-cell-correct signal instead of a pure echo, which is
    what confidence-triggered remasking needs at decode time.

    The corruption rate ramps with solve progress: per-cell probability is
    ``corrupt_frac * alpha(t)`` (revealed fraction: 0 at t=1, corrupt_frac at
    t=0), matching where decode-time mistakes live -- late in the solve, on a
    mostly committed board -- while keeping the sparse early boards clean."""
    t = solver.sample_t(x.shape[0])
    z_t, masked = solver.q_sample(x, t, keep=keep)
    committed = ~masked & ~keep
    rate = corrupt_frac * solver.scheduler.alpha(t).unsqueeze(1)      # (B, 1)
    corrupt = committed & (torch.rand(x.shape, device=x.device) < rate)
    if corrupt_legal:
        wrong, has = legal_wrong_digits(z_t)
        corrupt = corrupt & has
    else:
        shift = torch.randint(1, 9, x.shape, device=x.device)
        wrong = (x - 1 + shift) % 9 + 1
    z_t = torch.where(corrupt, wrong, z_t)

    logits = solver.model(z_t, t)
    score = masked | committed
    loss = F.cross_entropy(logits.permute(0, 2, 1), x - 1, reduction="none")
    loss = (loss * score).sum(dim=1) / score.sum(dim=1).clamp(min=1)
    loss = loss.mean()
    if return_metrics:
        with torch.no_grad():
            pred = logits.argmax(dim=-1) + 1
            acc = (((pred == x) & masked).sum() / masked.sum().clamp(min=1)).item()
            det = None
            if corrupt.any():  # eraser signal: corrupted cells repaired
                det = (((pred == x) & corrupt).sum() / corrupt.sum()).item()
        return loss, {"cell_acc": acc, "repair_acc": det}
    return loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-steps", type=int, default=20_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=2_000)
    p.add_argument("--eval-n", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--num-blocks", type=int, default=4)
    p.add_argument("--schedule", default="linear", choices=sorted(SCHEDULERS))
    p.add_argument("--corrupt-legal", action="store_true",
                   help="corrupt with digits that are legal on the visible "
                        "board (locally undetectable, like real decode "
                        "mistakes) instead of uniform wrong digits")
    p.add_argument("--corrupt-frac", type=float, default=0.0,
                   help="corrupt this fraction of visible non-clue cells with "
                        "a wrong digit and supervise all non-clue positions "
                        "(trains the eraser: p(visible digit) becomes a "
                        "calibrated is-this-cell-correct signal)")
    p.add_argument("--ckpt-dir", default="checkpoints/extreme-test")
    p.add_argument("--out", default="paper/results/extreme_train_test.json")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("loading data...", flush=True)
    tq, ta, _ = load_split("train")
    vq, va, vr = load_split("test")
    print(f"train {len(tq)} | test {len(vq)}", flush=True)
    g = torch.Generator().manual_seed(args.seed)
    vsel = torch.randperm(len(vq), generator=g)[: args.eval_n]
    vq, va, vr = vq[vsel].long().to(device), va[vsel].long().to(device), vr[vsel.numpy()]
    easy = torch.from_numpy(vr <= 2).to(device)  # low search depth band

    model = SudokuDiT(hidden_size=args.hidden_size, num_heads=args.num_heads,
                      mlp_ratio=4.0, num_blocks=args.num_blocks,
                      grid_size=9).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model {args.hidden_size}/{args.num_heads}/{args.num_blocks}: {n_params/1e6:.2f}M params", flush=True)
    solver = SudokuSolver(model, SCHEDULERS[args.schedule]())
    judge = SudokuJudge()
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / args.warmup_steps, 1.0))

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history = []
    t0 = time.time()
    model.train()
    for step in range(args.max_steps):
        idx = torch.randint(len(tq), (args.batch_size,), generator=g)
        x = ta[idx].long().to(device)
        keep = tq[idx].to(device) != 0          # conditional: clues never masked
        log = step % args.log_every == 0
        if args.corrupt_frac > 0:
            out = eraser_loss(solver, x, keep, args.corrupt_frac,
                              corrupt_legal=args.corrupt_legal,
                              return_metrics=log)
        else:
            out = solver.loss(x, keep=keep, return_metrics=log)
        if log:
            loss, m = out
            extra = (f" | repair_acc {m['repair_acc']:.3f}"
                     if m.get("repair_acc") is not None else "")
            print(f"step {step:>6d} | loss {loss.item():.4f} | "
                  f"cell_acc {m['cell_acc']:.3f}{extra} | {time.time()-t0:.0f}s",
                  flush=True)
        else:
            loss = out
        loss.backward()
        opt.step()
        sched.step()
        opt.zero_grad()

        if step > 0 and step % args.eval_every == 0:
            model.eval()
            with torch.no_grad():
                pred = solver.solve(vq.clone(), num_steps=81, conf_threshold=0.999)
                clues_ok = ((pred == vq) | (vq == 0)).all(dim=1)
                valid = judge.is_solved(pred) & clues_ok
            rec = {"step": step,
                   "valid": round(valid.float().mean().item(), 4),
                   "valid_rating<=2": round(valid[easy].float().mean().item(), 4),
                   "valid_rating>2": round(valid[~easy].float().mean().item(), 4)}
            history.append(rec)
            print(f"EVAL {rec}", flush=True)
            model.train()

    torch.save(model.state_dict(), ckpt_dir / "sudoku_dit_extreme.pt")
    # also under the ablation naming so eval_schedule_gradient.py --ckpt-glob
    # can pick the run up directly
    torch.save(model.state_dict(), ckpt_dir / "sudoku_dit_final.pt")
    with open(ckpt_dir / "config.json", "w") as f:
        json.dump({"schedule": args.schedule, "seed": args.seed,
                   "max_steps": args.max_steps,
                   "hidden_size": args.hidden_size,
                   "num_heads": args.num_heads,
                   "num_blocks": args.num_blocks}, f, indent=1)
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "history": history}, f, indent=2)
    print("done; wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
