"""Verifier-guided restart sampling: solve-rate vs attempt budget k.

One run yields the whole curve: attempt 1 is the greedy adaptive decode,
attempts 2..k re-solve the still-invalid boards with temperature-1 sampling
(randomness enters only at the forced below-tau reveals, the branch points);
the exact checker accepts the first valid grid and we record at which
attempt each board solved.

    uv run python scripts/eval_restart_kcurve.py --ckpt hub --k 512 --n 8192
"""
from __future__ import annotations

import argparse
import json

import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from nonet.hub import BASE_REPO, load_solver
from nonet.model import SudokuDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import LinearScheduler
from nonet.sudokuer import SudokuJudge


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="hub", help="'hub' or path to a .pt")
    p.add_argument("--k", type=int, default=512)
    p.add_argument("--n", type=int, default=8192)
    p.add_argument("--tau", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="paper/results/extreme_restart_kcurve.json")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.ckpt == "hub":
        solver = load_solver(BASE_REPO, device=device)
    else:
        sd = torch.load(args.ckpt, map_location=device)
        hidden = sd["square_embed.weight"].shape[1]
        blocks = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
        m = SudokuDiT(hidden_size=hidden, num_heads={128: 4, 256: 8}[hidden],
                      mlp_ratio=4.0, num_blocks=blocks, grid_size=9).to(device)
        m.load_state_dict(sd)
        m.eval()
        solver = SudokuSolver(m, LinearScheduler())
    judge = SudokuJudge()

    path = hf_hub_download("sapientinc/sudoku-extreme", "test.csv",
                           repo_type="dataset")
    df = pd.read_csv(path, dtype=str).sample(n=args.n, random_state=args.seed)
    ratings = torch.tensor(df["rating"].astype(int).to_numpy())
    tok = lambda s: [0 if c == "." else int(c) for c in s]
    X = torch.tensor([tok(q) for q in df["question"]], device=device)
    keep = X != 0

    g = torch.Generator(device=device).manual_seed(args.seed)
    solved_at = torch.zeros(args.n, dtype=torch.long)      # 0 = never solved
    with torch.no_grad():
        for attempt in range(1, args.k + 1):
            idx = (solved_at == 0).nonzero(as_tuple=True)[0]
            if len(idx) == 0:
                break
            b = X[idx]
            out = solver.solve(b.clone(), num_steps=81, conf_threshold=args.tau,
                               temperature=0.0 if attempt == 1 else 1.0,
                               generator=g)
            ok = judge.is_solved(out) & ((out == b) | ~keep[idx]).all(dim=1)
            solved_at[idx[ok.cpu()]] = attempt
            if attempt in (1, 2) or attempt % 32 == 0:
                print(f"attempt {attempt:>4d} | solved "
                      f"{(solved_at > 0).float().mean():.4f} | "
                      f"active {len(idx)}", flush=True)

    bands = {"overall": torch.ones_like(ratings, dtype=torch.bool),
             "r<=2": ratings <= 2,
             "r3-9": (ratings > 2) & (ratings <= 9),
             "r10+": ratings > 9}
    ks = [k for k in (1, 2, 4, 8, 16, 32, 48, 64, 128, 256, 512) if k <= args.k]
    curve = [{"k": k, **{name: round(((solved_at > 0) & (solved_at <= k))[m]
                                     .float().mean().item(), 4)
                         for name, m in bands.items()}} for k in ks]
    with open(args.out, "w") as f:
        json.dump(curve, f, indent=1)
    for row in curve:
        print(row, flush=True)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
