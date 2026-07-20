"""Export the maze GridDiT denoiser to ONNX for in-browser inference, plus a
pool of test mazes for the web demo to draw from.

    uv run python scripts/export_maze_onnx.py

Writes ``web/public/maze_dit.onnx`` (a single forward pass
``logits = model(board, t)``; the decode loop is reimplemented in
``web/lib/mazeSolver.ts``) and ``web/public/mazes.json`` (question grids +
reference answers + BFS-optimal path lengths, so the page can grade a solve
without shipping a solver).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from nonet.maze import MASK, PATH
from nonet.model import GridDiT

sys.path.insert(0, str(Path(__file__).parent))
from eval_maze30 import load_split  # noqa: E402
from eval_maze30_restart import bfs_shortest_cells  # noqa: E402

SIDE = 30


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", default="checkpoints/maze30-60k-best-s42")
    p.add_argument("--ckpt-file", default="maze_dit_final.pt")
    p.add_argument("--pool-size", type=int, default=60, help="mazes bundled with the page")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--cache-dir", default="data/maze30")
    p.add_argument("--out", default="web/public/maze_dit.onnx")
    p.add_argument("--pool-out", default="web/public/mazes.json")
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()

    ckpt_dir = Path(args.ckpt_dir)
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    model = GridDiT(hidden_size=cfg["hidden_size"], num_heads=cfg["num_heads"],
                    mlp_ratio=4.0, num_blocks=cfg["num_blocks"],
                    grid_size=SIDE, num_classes=3)
    sd = torch.load(ckpt_dir / args.ckpt_file, map_location="cpu")
    sd.pop("pos_embed", None)          # regenerated deterministically in __init__
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and missing == ["pos_embed"], (missing, unexpected)
    model.eval()

    # explicit-softmax attention exports far more portably than fused SDPA
    for blk in model.blocks:
        blk.attn.fused_attn = False

    board = torch.randint(0, 4, (1, SIDE * SIDE), dtype=torch.long)
    t = torch.rand(1, dtype=torch.float32)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.onnx.export(
        model, (board, t), args.out,
        input_names=["board", "t"], output_names=["logits"],
        opset_version=args.opset, dynamo=False,
    )

    import onnxruntime as ort
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    max_err = 0.0
    with torch.no_grad():
        for _ in range(5):
            b = torch.randint(0, 4, (1, SIDE * SIDE), dtype=torch.long)
            tt = torch.rand(1, dtype=torch.float32)
            ref = model(b, tt).numpy()
            got = sess.run(["logits"], {"board": b.numpy(), "t": tt.numpy()})[0]
            max_err = max(max_err, float(np.abs(ref - got).max()))
    sz = os.path.getsize(args.out) / 1e6
    print(f"wrote {args.out}  ({sz:.1f} MB, opset {args.opset})")
    print(f"max |pytorch - onnx| over 5 boards: {max_err:.2e}  "
          f"-> {'OK' if max_err < 1e-3 else 'MISMATCH'}")

    # ---- maze pool ----------------------------------------------------------
    q, a, rating = load_split("test", Path(args.cache_dir))
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(q), size=min(args.pool_size, len(q)), replace=False)
    pool = []
    for i in idx:
        qi = q[int(i)]
        opt = bfs_shortest_cells(qi)
        assert opt == int(rating[int(i)]), (opt, int(rating[int(i)]))
        pool.append({
            "question": "".join(str(v) for v in qi.tolist()),
            "answer": "".join(str(v) for v in a[int(i)].tolist()),
            "optimal": opt,
        })
    pool.sort(key=lambda r: r["optimal"])
    with open(args.pool_out, "w") as f:
        json.dump(pool, f)
    lo, hi = pool[0]["optimal"], pool[-1]["optimal"]
    blanks = [r["question"].count(str(MASK)) for r in pool]
    print(f"wrote {args.pool_out}  ({len(pool)} mazes, optimal path {lo}-{hi} cells, "
          f"{min(blanks)}-{max(blanks)} cells to label)")
    assert all(r["question"].count(str(PATH)) == 2 for r in pool), "S/G malformed"


if __name__ == "__main__":
    main()
