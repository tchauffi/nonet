"""Load and publish SudokuDiT weights on the Hugging Face Hub.

The Hub repo holds the weights as ``model.safetensors`` plus a ``config.json`` with
the architecture dims (``num_heads`` in particular is not recoverable from the
weights alone). Load a published model with :func:`load_pretrained` /
:func:`load_solver`; publish a local checkpoint with ``scripts/push_to_hf.py``.
"""
from __future__ import annotations

import json

import torch

from nonet.model import GridDiT, SudokuDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import CosineHighScheduler, CosineScheduler, LinearScheduler

# The default solver is the 1k-example Sudoku-Extreme model: it matches the
# original on ordinary puzzles (99.6% valid, and slightly better on the 50+ blank
# tail) while being far stronger on hard ones. BASE_REPO is the original, kept
# addressable because the paper's artifacts were measured on it -- the scripts
# under scripts/ that regenerate paper/results/ pin it explicitly so that
# changing this default never silently restates a published number.
DEFAULT_REPO = "tchauffi/sudoku-dit-extreme-1k"
BASE_REPO = "tchauffi/sudoku-dit"
MAZE_REPO = "tchauffi/maze-dit"
WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"

SCHEDULERS = {"linear": LinearScheduler, "cosine-low": CosineScheduler,
              "cosine-high": CosineHighScheduler}


def config_from_state_dict(sd: dict, num_heads: int) -> dict:
    """Infer SudokuDiT constructor kwargs from a state dict (+ num_heads, which the
    weights don't encode)."""
    hidden = sd["square_embed.weight"].shape[1]
    return {
        "hidden_size": hidden,
        "num_heads": num_heads,
        "mlp_ratio": sd["blocks.0.mlp.0.weight"].shape[0] / hidden,
        "num_blocks": len({k.split(".")[1] for k in sd if k.startswith("blocks.")}),
        "grid_size": sd["square_embed.weight"].shape[0] - 1,  # vocab = digits + MASK
    }


def load_pretrained(repo_id: str = DEFAULT_REPO, device: str = "cpu") -> SudokuDiT:
    """Download a published SudokuDiT from the Hub and return it in eval mode."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    with open(hf_hub_download(repo_id, CONFIG_FILE)) as f:
        cfg = json.load(f)
    cfg.pop("schedule", None)                     # solver-side, not a constructor arg
    model = SudokuDiT(**cfg).to(device)
    model.load_state_dict(load_file(hf_hub_download(repo_id, WEIGHTS_FILE), device=device))
    model.eval()
    return model


def published_schedule(repo_id: str) -> str:
    """The masking schedule a published model was trained under. Older repos
    predate the field and were all linear."""
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(repo_id, CONFIG_FILE)) as f:
        return json.load(f).get("schedule", "linear")


def load_solver(repo_id: str = DEFAULT_REPO, device: str = "cpu") -> SudokuSolver:
    """Convenience: a ready-to-use SudokuSolver around the published model.

    The scheduler comes from the repo's config, because it has to match how the
    model was trained: it sets the timestep conditioning in fixed-``num_steps``
    decoding. (Adaptive ``conf_threshold`` decoding derives t from the board's
    masked fraction and is unaffected.)
    """
    return SudokuSolver(load_pretrained(repo_id, device),
                        SCHEDULERS[published_schedule(repo_id)]())


def grid_config_from_state_dict(sd: dict, num_heads: int) -> dict:
    """Infer GridDiT constructor kwargs from a state dict.

    Unlike SudokuDiT, the grid side comes from ``pos_embed`` (one row per cell)
    and ``square_embed`` carries the *vocabulary* (num_classes + MASK), not the
    digits-per-side; reading it the SudokuDiT way would report a 3x3 grid.
    """
    hidden = sd["square_embed.weight"].shape[1]
    side = round(sd["pos_embed"].shape[1] ** 0.5)
    assert side * side == sd["pos_embed"].shape[1], "pos_embed is not a square grid"
    return {
        "hidden_size": hidden,
        "num_heads": num_heads,
        "mlp_ratio": sd["blocks.0.mlp.0.weight"].shape[0] / hidden,
        "num_blocks": len({k.split(".")[1] for k in sd if k.startswith("blocks.")}),
        "grid_size": side,
        "num_classes": sd["square_embed.weight"].shape[0] - 1,
    }


def load_maze_pretrained(repo_id: str = MAZE_REPO, device: str = "cpu") -> GridDiT:
    """Download a published maze GridDiT from the Hub and return it in eval mode."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    with open(hf_hub_download(repo_id, CONFIG_FILE)) as f:
        cfg = json.load(f)
    cfg.pop("schedule", None)                     # solver-side, not a constructor arg
    model = GridDiT(**cfg).to(device)
    model.load_state_dict(load_file(hf_hub_download(repo_id, WEIGHTS_FILE), device=device))
    model.eval()
    return model


def load_maze_solver(repo_id: str = MAZE_REPO, device: str = "cpu") -> SudokuSolver:
    """A ready-to-use solver around the published maze model, with the masking
    schedule it was trained under (the config records it)."""
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(repo_id, CONFIG_FILE)) as f:
        schedule = json.load(f).get("schedule", "linear")
    return SudokuSolver(load_maze_pretrained(repo_id, device), SCHEDULERS[schedule]())
