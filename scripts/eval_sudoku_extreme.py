"""Evaluate the released SudokuDiT checkpoint on the Sudoku-Extreme test set
(sapientinc/sudoku-extreme; the HRM/TRM benchmark) -- zero-shot: the model was
trained on Ritvik19/Sudoku-Dataset and has never seen this distribution.

    uv run python scripts/eval_sudoku_extreme.py [--limit N] [--tau 0.999]

Reports valid_sudoku / exact_match overall, by givens count, and by rating
band, and writes a JSON summary to paper/results/sudoku_extreme_eval.json.
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from nonet.hub import BASE_REPO, load_solver
from nonet.sudokuer import SudokuJudge


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=0, help="0 = full test set")
    p.add_argument("--tau", type=float, default=0.999)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="paper/results/sudoku_extreme_eval.json")
    p.add_argument("--dump", default="paper/results/sudoku_extreme_per_puzzle.csv.gz",
                   help="per-puzzle log (source,givens,rating,valid,exact); '' to skip")
    args = p.parse_args()

    path = hf_hub_download("sapientinc/sudoku-extreme", "test.csv",
                           repo_type="dataset")
    df = pd.read_csv(path, dtype=str)
    df["rating"] = df["rating"].astype(int)
    if args.limit:
        df = df.sample(n=args.limit, random_state=args.seed)
    print(f"{len(df)} puzzles | givens "
          f"{(81 - df['question'].str.count(r'\.')).describe().round(1).to_dict()}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    solver = load_solver(BASE_REPO, device=device)
    solver.model.eval()
    print("running on", device)
    judge = SudokuJudge()

    tok = lambda s: [0 if c == "." else int(c) for c in s]
    valid = torch.zeros(len(df), dtype=torch.bool)
    exact = torch.zeros(len(df), dtype=torch.bool)
    t0 = time.time()
    qs = df["question"].tolist()
    ans = df["answer"].tolist()
    for lo in range(0, len(df), args.batch_size):
        hi = min(lo + args.batch_size, len(df))
        x = torch.tensor([tok(q) for q in qs[lo:hi]], device=device)
        sol = torch.tensor([tok(a) for a in ans[lo:hi]], device=device)
        out = solver.solve(x, num_steps=81, conf_threshold=args.tau)
        keep = x != 0
        clues_ok = ((out == x) | ~keep).all(dim=1)
        valid[lo:hi] = (judge.is_solved(out) & clues_ok).cpu()
        exact[lo:hi] = (out == sol).all(dim=1).cpu()
        if (lo // args.batch_size) % 50 == 0:
            done = hi
            print(f"{done}/{len(df)} valid={valid[:done].float().mean():.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    df = df.reset_index(drop=True)
    df["valid"] = valid.numpy()
    df["exact"] = exact.numpy()
    df["givens"] = 81 - df["question"].str.count(r"\.")

    summary = {
        "n": len(df),
        "tau": args.tau,
        "valid": round(df["valid"].mean(), 4),
        "exact": round(df["exact"].mean(), 4),
        "by_rating": {},
        "by_givens": {},
        "seconds": round(time.time() - t0, 1),
    }
    for lab, m in [("1-9", df.rating <= 9), ("10-99", (df.rating > 9) & (df.rating <= 99)),
                   ("100-999", (df.rating > 99) & (df.rating <= 999)),
                   ("1000+", df.rating > 999)]:
        if m.any():
            summary["by_rating"][lab] = {
                "n": int(m.sum()), "valid": round(df.loc[m, "valid"].mean(), 4)}
    for g in sorted(df["givens"].unique()):
        m = df.givens == g
        summary["by_givens"][int(g)] = {
            "n": int(m.sum()), "valid": round(df.loc[m, "valid"].mean(), 4)}

    print(json.dumps(summary, indent=2))
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print("wrote", args.out)
    if args.dump:
        df[["source", "givens", "rating", "valid", "exact"]].to_csv(
            args.dump, index=False, compression="gzip")
        print("wrote", args.dump)


if __name__ == "__main__":
    main()
