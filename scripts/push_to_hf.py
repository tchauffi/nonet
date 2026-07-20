"""Publish a trained SudokuDiT checkpoint to the Hugging Face Hub.

    uv run python scripts/push_to_hf.py \
        --ckpt checkpoints/<run>/sudoku_dit_final.pt \
        --repo <user>/sudoku-dit --num-heads 4

    # the Sudoku-Extreme 1k-example model (different card, different repo)
    uv run python scripts/push_to_hf.py --variant extreme-1k \
        --ckpt checkpoints/extreme-1k/aug-cosine-high/s42/sudoku_dit_final.pt \
        --repo <user>/sudoku-dit-extreme-1k

    # the maze GridDiT (different architecture: grid side comes from pos_embed)
    uv run python scripts/push_to_hf.py --variant maze30 \
        --ckpt checkpoints/maze30-60k-best-s42/maze_dit_final.pt \
        --repo <user>/maze-dit

Requires authentication first (run once):  uv run huggingface-cli login
Uploads weights as model.safetensors, a config.json, and a model card.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch

from nonet.hub import (CONFIG_FILE, DEFAULT_REPO, WEIGHTS_FILE, config_from_state_dict,
                       grid_config_from_state_dict)

BASE_CARD = """---
license: apache-2.0
pipeline_tag: other
library_name: pytorch
tags:
  - sudoku
  - masked-diffusion
  - diffusion-transformer
  - dit
datasets:
  - Ritvik19/Sudoku-Dataset
---

# SudokuDiT

A compact **Diffusion Transformer (NPARAMS M params)** that solves Sudoku as a
**masked discrete diffusion** (MDLM-style) denoiser: it fills a puzzle by iteratively
un-masking the cells it is most confident about, MaskGIT-style.

![watch it solve](solve.gif)

- **Architecture:** DiT with adaLN-Zero conditioning — `hidden=HIDDEN`, `heads=HEADS`,
  `blocks=BLOCKS`; per-cell token + 2-D positional + 3x3-box embeddings, plus a timestep.
- **Code, training and an interactive web demo:** <https://github.com/tchauffi/nonet>

## Input / output

A board is **81 tokens, row-major**: `0` = empty / `[MASK]`, `1..9` = digits. The solver
clamps the given clues and only fills the blanks.

## Usage

```python
import torch
from nonet.hub import load_solver   # pip install git+https://github.com/tchauffi/nonet

solver = load_solver("REPO_ID")     # downloads model.safetensors + config.json
puzzle = "402609001000000000700002084000080500030005007004060930008021406005000000147030000"
x = torch.tensor([[int(c) for c in puzzle]])      # (1, 81), 53 blanks
solution = solver.solve(x, conf_threshold=0.999)  # adaptive reveal (recommended)
# fixed-budget alternative: solver.solve(x, num_steps=81)

"".join(map(str, solution[0].tolist()))
# 482659371613874295759312684971483562836295147524167938398721456265948713147536829
```

## Performance

Held-out validation puzzles, adaptive decoder (tau = 0.999):

| metric | value |
|--------|-------|
| valid solutions | **99.8 %** |
| exact match vs reference | 94.3 % |
| avg reveal steps / puzzle | 3.6 |

Solve rate is 100 % up to ~39 blanks and ~98 % on the hard 50+ blank tail (where the adaptive
decoder spends more steps). `exact_match` is lower than `valid` only because the dataset's
high-blank puzzles aren't always uniquely solvable, so the model may return a *different*
valid grid.

## Training

- Data: [`Ritvik19/Sudoku-Dataset`](https://huggingface.co/datasets/Ritvik19/Sudoku-Dataset)
  (~17 M puzzles), tokenized on the fly.
- Objective: masked cross-entropy over masked cells, conditional (given clues are never
  masked), with a linear masking schedule.
- ~50 k steps, AdamW, batch 256. Kept deliberately small — larger models sit at the entropy
  floor far longer before the loss breaks through.

## Limitations

- Not a guaranteed solver: a small fraction of very hard (60+ blank) boards come out invalid.
- Trained only on standard 9x9 Sudoku from the dataset above.
"""

EXTREME_CARD = """---
license: apache-2.0
pipeline_tag: other
library_name: pytorch
tags:
  - sudoku
  - masked-diffusion
  - diffusion-transformer
  - dit
  - reasoning
datasets:
  - sapientinc/sudoku-extreme
---

# SudokuDiT-Extreme-1k

A **NPARAMS M-parameter** Diffusion Transformer trained on **only 1,000 Sudoku-Extreme
puzzles** — the same small-data regime HRM and TRM report on. It solves Sudoku as a
**masked discrete diffusion** denoiser: fill the cells you are most confident about,
re-read the board, repeat.

![watch it solve](solve.gif)

*This model solving a 51-blank board over 24 reveal steps. Given clues stay grey; filled
cells are tinted by the model's step-0 confidence (blue = unsure -> green = sure).*

- **Architecture:** DiT with adaLN-Zero conditioning — `hidden=HIDDEN`, `heads=HEADS`,
  `blocks=BLOCKS`; per-cell token + 2-D positional + 3x3-box embeddings, plus a timestep.
- **Sibling model:** [`tchauffi/sudoku-dit`](https://huggingface.co/tchauffi/sudoku-dit),
  same architecture trained on a 3.8 M-board stream of ordinary Sudoku.
- **Code, training and an interactive web demo:** <https://github.com/tchauffi/nonet>

## Input / output

A board is **81 tokens, row-major**: `0` = empty / `[MASK]`, `1..9` = digits. The solver
clamps the given clues and only fills the blanks.

## Usage

```python
import torch
from nonet.hub import load_solver   # pip install git+https://github.com/tchauffi/nonet

solver = load_solver("REPO_ID")   # the config records the cosine-high schedule
puzzle = "402609001000000000700002084000080500030005007004060930008021406005000000147030000"
x = torch.tensor([[int(c) for c in puzzle]])      # (1, 81), 53 blanks
solution = solver.solve(x, conf_threshold=0.999)  # adaptive reveal

"".join(map(str, solution[0].tolist()))
# 482659371613874295759312684971483562836295147524167938398721456265948713147536829
```

This is also the default model for `load_solver()` with no arguments.

## Performance

Held-out **Sudoku-Extreme** test puzzles, adaptive decoder (tau = 0.999). Because every
solution is exactly checkable, a wrong answer can simply be *retried*: attempt 1 is the
greedy decode, later attempts resample at temperature 1 (randomness enters only at the
forced below-tau reveals). `k` is the attempt budget.

| attempts `k` | overall | rating <= 2 | rating 3-9 | rating 10+ |
|---|---|---|---|---|
| 1 (greedy) | 22.7 % | 75.2 % | 11.1 % | 3.9 % |
| 8 | 33.1 % | 86.1 % | 21.5 % | 14.1 % |
| 32 | 49.7 % | 95.6 % | 42.1 % | 32.8 % |
| **64** | **60.4 %** | 97.6 % | 53.8 % | 46.8 % |

For reference, **HRM reports 55.0 %** on this benchmark at **27 M parameters** (~21x
larger). The comparison is *not* compute-matched: our 60.4 % spends 64 decode attempts per
puzzle, and the curve is still unsaturated at k = 64. The honest reading is that a tiny
diffusion denoiser plus a verifier covers this regime, not that it is cheaper per puzzle.

## Training

- Data: 1,000 puzzles from
  [`sapientinc/sudoku-extreme`](https://huggingface.co/datasets/sapientinc/sudoku-extreme),
  plus the Sudoku symmetry group sampled per example per batch (digit relabeling, transpose,
  band/row and stack/column permutations) — validity-preserving, the same family HRM/TRM use.
- Objective: masked cross-entropy over masked cells, conditional (given clues are never
  masked), **cosine-high** masking schedule (mass where deduction is hard).
- 30 k steps, AdamW, batch 256, lr 3e-4.

**Augmentation is load-bearing.** The identical run on the raw 1,000 boards without symmetry
augmentation memorizes them and collapses to **0.1 %** test-valid. With augmentation the
effective board count is large enough to generalize.

## Limitations

- Not a guaranteed solver: the hardest rating bands remain below 50 % even at k = 64.
- The headline number depends on a verifier and a 64x decode budget; single-shot accuracy is
  22.7 %.
- Trained only on standard 9x9 Sudoku.
"""

MAZE_CARD = """---
license: apache-2.0
pipeline_tag: other
library_name: pytorch
tags:
  - maze
  - path-planning
  - masked-diffusion
  - diffusion-transformer
  - dit
  - reasoning
datasets:
  - sapientinc/maze-30x30-hard-1k
---

# MazeDiT-30x30

A **NPARAMS M-parameter** Diffusion Transformer that solves 30x30 maze path-planning as
**masked discrete diffusion**. It labels *every* open cell as on-path or off-path, most
confident first — it never traces a route.

![watch it solve](solve.gif)

*A 131-cell shortest path recovered in 40 adaptive steps. Walls are near-black, cells not
yet labelled stay slate, and path cells are tinted by the model's step-0 confidence
(blue = unsure -> green = sure).*

Same recipe as [`tchauffi/sudoku-dit`](https://huggingface.co/tchauffi/sudoku-dit), with the
9-digit vocabulary swapped for 3 tokens (wall / open / path).

- **Architecture:** GridDiT — DiT with adaLN-Zero conditioning, `hidden=HIDDEN`,
  `heads=HEADS`, `blocks=BLOCKS`; per-cell token + 2-D positional embeddings, plus a
  timestep. No Sudoku box embedding.
- **Code, training and an interactive web demo:** <https://github.com/tchauffi/nonet>

## Input / output

A maze is **900 tokens, row-major**: `0` = `[MASK]` (an open cell to label), `1` = wall,
`2` = open/off-path, `3` = path. The question marks walls and the two endpoints (start and
goal, both token `3`) and masks everything else; the solver clamps the givens.

## Usage

```python
import torch
from nonet.hub import load_maze_solver   # pip install git+https://github.com/tchauffi/nonet

solver = load_maze_solver("REPO_ID")     # config records the cosine-high schedule
question = torch.tensor([[...]])         # (1, 900), see the encoding above
pred = solver.solve(question, num_steps=900, conf_threshold=0.999)
```

`scripts/eval_maze30.py` in the repo downloads the benchmark and reproduces the table below.

## The metric matters here

Shortest paths on these mazes are **massively non-unique** — a median of ~10^7 distinct
optimal routes per maze. Grading against the dataset's single reference answer therefore
measures *tie-break mimicry*, not solving. We report **`valid_shortest`**: the prediction is
a valid simple start-to-goal path **and** its length equals the BFS optimum. Both are
checkable from the question alone, without the reference.

## Performance

Full 1,000-maze test split, adaptive decoder (tau = 0.999):

| metric | value |
|--------|-------|
| valid_shortest (**the honest metric**) | **52.4 %** |
| valid simple S->G path | 61.8 % |
| + restart sampling, k = 32 | **57.2 %** valid_shortest |
| exact match vs reference | 6.9 % |

The gap between 61.8 % valid and 6.9 % exact is the degeneracy above: the model routinely
finds *a* correct path that is not the one the generator happened to emit.

For reference, **HRM reports 74.5 %** on this benchmark at **27 M parameters** (~20x larger)
under the exact-match protocol, which the degeneracy finding makes hard to compare directly.

Restart sampling climbs slowly here (52.4 -> 57.2 % over 32 attempts) and is still
unplateaued — nothing like the near-doubling the same trick gives on Sudoku-Extreme. That
says the residual failures are a systematic data ceiling, not decoding luck.

## Training

- Data: the **1,000 training mazes** provided by
  [`sapientinc/maze-30x30-hard-1k`](https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k),
  plus dihedral x8 augmentation (the square's symmetry group).
- Objective: masked cross-entropy over masked cells, conditional (walls and endpoints are
  never masked), **cosine-high** masking schedule.
- ~18 k steps at the selected checkpoint, AdamW, batch 256, cosine lr decay.

## Limitations

- **Checkpoint selection** used a 256-maze subset of the same test split; no separate
  validation split ships with the benchmark (HRM's protocol shares this).
- **Memorization collapse:** dihedral x8 over 1,000 mazes yields only ~8 k effective boards.
  Past ~20 k steps the model memorizes them — a 60 k-step run drives train cell-accuracy to
  1.000 and test-valid to 0 %. This checkpoint is the step-18k peak; longer training is
  strictly worse.
- Trained only on 30x30 mazes of this generator; the released weights regenerate `pos_embed`
  for the grid size, but nothing about other sizes is tested.
"""

# card + the local GIF uploaded as solve.gif alongside it (each card shows the
# model it is actually about, so a variant never illustrates itself with another
# checkpoint's solve). ``arch`` picks the config reader: GridDiT's grid size comes
# from pos_embed, not from square_embed.
CARDS = {
    "base": (BASE_CARD, "assets/iterative_solve.gif", "sudoku"),
    "extreme-1k": (EXTREME_CARD, "assets/extreme_1k_solve.gif", "sudoku"),
    "maze30": (MAZE_CARD, "assets/maze_solve.gif", "grid"),
}


def check_arch(sd: dict, arch: str, ckpt: str, variant: str) -> None:
    """Refuse to publish a checkpoint whose architecture doesn't match the variant.

    The two model families share most parameter names, so a mismatch does not
    raise on its own -- it produces a *plausible but wrong* config. A GridDiT
    read as a SudokuDiT reports ``grid_size = 3`` (it measures the 3-token maze
    vocabulary instead of the board side), which uploads cleanly and then fails
    for everyone who downloads it. Checked here rather than trusted.
    """
    # Both families carry pos_embed, so its presence proves nothing. The 3x3-box
    # embedding is SudokuDiT-only, and the vocabularies differ (9 digits + MASK
    # vs 3 maze tokens + MASK); require both to agree.
    has_box = any(k.startswith("box_embed") for k in sd)
    vocab = sd["square_embed.weight"].shape[0]
    expected = "sudoku" if has_box else "grid"
    want_vocab = 10 if arch == "sudoku" else 4
    if expected != arch or vocab != want_vocab:
        raise SystemExit(
            f"refusing to push: {ckpt} looks like a {expected} model "
            f"(box_embed {'present' if has_box else 'absent'}, {vocab}-token vocabulary), "
            f"but --variant {variant} publishes a {arch} model expecting "
            f"{want_vocab} tokens.\nPass the checkpoint that matches the variant.")


def main():
    p = argparse.ArgumentParser(description="Push a SudokuDiT checkpoint to the HF Hub.")
    p.add_argument("--ckpt", required=True, help="checkpoint .pt to publish")
    p.add_argument("--repo", default=DEFAULT_REPO, help="target Hub repo, e.g. user/sudoku-dit")
    p.add_argument("--num-heads", type=int, default=4, help="attention heads used at training")
    p.add_argument("--variant", choices=sorted(CARDS), default="base",
                   help="which model card to publish alongside the weights")
    p.add_argument("--schedule", default=None,
                   help="masking schedule to record (grid models; default: the run's config.json)")
    p.add_argument("--private", action="store_true", help="create a private repo")
    args = p.parse_args()

    template, gif, arch = CARDS[args.variant]
    ckpt = args.ckpt
    sd = {k: v.contiguous() for k, v in torch.load(ckpt, map_location="cpu").items()}
    check_arch(sd, arch, ckpt, args.variant)
    cfg = (grid_config_from_state_dict if arch == "grid" else config_from_state_dict)(
        sd, args.num_heads)
    params = sum(v.numel() for v in sd.values()) / 1e6
    # the solver needs the masking schedule to reconstruct the model's timestep
    # conditioning; the training run records it next to the weights, so carry it
    # into the published config rather than letting loaders assume linear.
    run_cfg = Path(ckpt).parent / "config.json"
    cfg["schedule"] = args.schedule or (
        json.loads(run_cfg.read_text()).get("schedule", "linear")
        if run_cfg.exists() else "linear")
    print(f"checkpoint {ckpt}\nconfig {cfg}  ({params:.2f}M params)")

    from huggingface_hub import HfApi, create_repo
    from safetensors.torch import save_file

    create_repo(args.repo, exist_ok=True, private=args.private)
    api = HfApi()
    card = (template.replace("REPO_ID", args.repo).replace("NPARAMS", f"{params:.2f}")
                .replace("HIDDEN", str(cfg["hidden_size"]))
                .replace("HEADS", str(cfg["num_heads"]))
                .replace("BLOCKS", str(cfg["num_blocks"])))
    with tempfile.TemporaryDirectory() as d:
        save_file(sd, os.path.join(d, WEIGHTS_FILE))
        with open(os.path.join(d, CONFIG_FILE), "w") as f:
            json.dump(cfg, f, indent=2)
        if os.path.exists(gif):
            shutil.copyfile(gif, os.path.join(d, "solve.gif"))
        else:
            card = card.replace("![watch it solve](solve.gif)\n\n", "")
        with open(os.path.join(d, "README.md"), "w") as f:
            f.write(card)
        api.upload_folder(repo_id=args.repo, folder_path=d, commit_message="Update SudokuDiT card + assets")
    print(f"\n  ▸ pushed to https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
