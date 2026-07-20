"""Measure the maze task's difficulty profile d(r): masked-cell error as a
function of mask ratio r, for a trained checkpoint -- the measurement that
turns the paper's schedule-alignment rule into a falsifiable prediction.

    uv run python scripts/eval_maze_profile.py --ckpt-dir checkpoints/maze-linear-s42

Protocol (step 1-2 of the transfer test): train ONE model with the linear
schedule, run this script to get d(r), preregister the predicted schedule
ranking from d(r) and each schedule's mask-ratio mass, and only then train
the cosine variants. The script reports, per schedule, the expected
difficulty encountered during training, E_{t~U}[d(1 - alpha(t))] -- the
candidate quantitative predictor; the preregistered prediction itself is
written by hand into the output's ``prediction`` field before the ablation
runs.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nonet.maze import MASK, OPEN, PATH
from nonet.model import GridDiT
from nonet.schedueler import CosineHighScheduler, CosineScheduler, LinearScheduler

SCHEDULERS = {"linear": LinearScheduler, "cosine-low": CosineScheduler,
              "cosine-high": CosineHighScheduler}

# t such that the schedule's mask ratio 1 - alpha(t) equals r
T_OF_R = {"linear": lambda r: r,
          "cosine-low": lambda r: (2 / math.pi) * math.acos(1 - r),
          "cosine-high": lambda r: (2 / math.pi) * math.asin(r)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", default="checkpoints/maze-linear-s42")
    p.add_argument("--data-dir", default="data/maze")
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--r-grid", type=int, default=19,
                   help="mask ratios 0.05..0.95, this many points")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="paper/results/maze_difficulty_profile.json")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = Path(args.ckpt_dir)
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    side = cfg["side"]

    model = GridDiT(hidden_size=cfg["hidden_size"], num_heads=cfg["num_heads"],
                    mlp_ratio=4.0, num_blocks=cfg["num_blocks"],
                    grid_size=side, num_classes=3).to(device)
    model.load_state_dict(torch.load(ckpt_dir / "maze_dit_final.pt",
                                     map_location=device))
    model.eval()
    t_of_r = T_OF_R[cfg["schedule"]]

    d = np.load(Path(args.data_dir) / f"val_{side}x{side}.npz")
    g = torch.Generator().manual_seed(args.seed)
    sel = torch.randperm(len(d["question"]), generator=g)[: args.n]
    q = torch.from_numpy(d["question"].astype(np.int64))[sel]
    a = torch.from_numpy(d["answer"].astype(np.int64))[sel]

    rs = np.linspace(0.05, 0.95, args.r_grid)
    profile = []
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    for r in rs:
        sums = {k: 0.0 for k in ("err", "ce", "n", "err_path", "n_path",
                                 "err_open", "n_open")}
        for i in range(0, len(q), args.batch_size):
            qb = q[i:i + args.batch_size].to(device)
            ab = a[i:i + args.batch_size].to(device)
            blank = qb == MASK
            n_blank = blank.sum(dim=1)
            k = (r * n_blank.float()).round().long().clamp(min=1)
            score = torch.rand(qb.shape, generator=gen).to(device)
            score = score.masked_fill(~blank, -1.0)
            rank = score.argsort(dim=1, descending=True).argsort(dim=1)
            masked = (rank < k.unsqueeze(1)) & blank
            z = torch.where(blank & ~masked, ab, qb)
            z = torch.where(masked, torch.zeros_like(z), z)
            t = torch.full((len(qb),), t_of_r(float(r)), device=device)
            with torch.no_grad():
                logits = model(z, t)
                pred = logits.argmax(dim=-1) + 1
                ce = F.cross_entropy(logits.permute(0, 2, 1), ab - 1,
                                     reduction="none")
            wrong = (pred != ab).float()
            mp, mo = masked & (ab == PATH), masked & (ab == OPEN)
            sums["err"] += (wrong * masked).sum().item()
            sums["ce"] += (ce * masked).sum().item()
            sums["n"] += masked.sum().item()
            sums["err_path"] += (wrong * mp).sum().item()
            sums["n_path"] += mp.sum().item()
            sums["err_open"] += (wrong * mo).sum().item()
            sums["n_open"] += mo.sum().item()
        profile.append({
            "r": round(float(r), 3),
            "err": round(sums["err"] / max(sums["n"], 1), 5),
            "ce": round(sums["ce"] / max(sums["n"], 1), 5),
            "err_path": round(sums["err_path"] / max(sums["n_path"], 1), 5),
            "err_open": round(sums["err_open"] / max(sums["n_open"], 1), 5),
        })
        print(profile[-1], flush=True)

    # each schedule's mask-ratio mass and the expected difficulty it trains on
    tgrid = torch.linspace(1e-3, 1 - 1e-3, 2001)
    err_interp = np.interp
    errs = np.array([p["err"] for p in profile])
    sched_stats = {}
    for name, cls in SCHEDULERS.items():
        r_of_t = (1 - cls().alpha(tgrid)).numpy()
        sched_stats[name] = {
            "median_r": round(float(np.median(r_of_t)), 3),
            "expected_err": round(float(err_interp(r_of_t, rs, errs).mean()), 5),
        }
    out = {"args": vars(args), "ckpt_config": cfg, "profile": profile,
           "schedule_stats": sched_stats,
           "prediction": None}  # preregister by hand before the ablation runs
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("\nschedule stats:", json.dumps(sched_stats, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
