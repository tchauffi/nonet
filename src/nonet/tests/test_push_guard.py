"""The publish guard must reject architecture/variant mismatches.

Regression test for a real incident: `push_to_hf.py --variant base` was run with
the maze checkpoint, which uploaded GridDiT weights under a SudokuDiT config
claiming `grid_size: 3` (it had measured the 3-token maze vocabulary instead of
the board side). Nothing raised -- the wrong model shipped and only failed for
people downloading it.

The first fix keyed off `pos_embed`, which *both* families carry, so it caught
one direction and waved the other through. Hence a test over all four
combinations rather than a spot check.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from push_to_hf import check_arch  # noqa: E402


def sudoku_sd(hidden: int = 8) -> dict:
    """The parameter names check_arch keys off, for a SudokuDiT."""
    return {
        "square_embed.weight": torch.zeros(10, hidden),   # 9 digits + MASK
        "box_embed.weight": torch.zeros(9, hidden),       # SudokuDiT only
        "pos_embed": torch.zeros(1, 81, hidden),          # both families have this
    }


def grid_sd(hidden: int = 8, side: int = 30, classes: int = 3) -> dict:
    """...and for a GridDiT: no box embedding, smaller vocabulary."""
    return {
        "square_embed.weight": torch.zeros(classes + 1, hidden),
        "pos_embed": torch.zeros(1, side * side, hidden),
    }


def test_matching_arch_is_accepted():
    check_arch(sudoku_sd(), "sudoku", "s.pt", "base")
    check_arch(grid_sd(), "grid", "m.pt", "maze30")


@pytest.mark.parametrize(
    "sd, arch, variant",
    [
        (grid_sd(), "sudoku", "base"),        # the incident: maze weights as a Sudoku model
        (sudoku_sd(), "grid", "maze30"),      # and the reverse, which the first fix missed
    ],
)
def test_mismatched_arch_is_refused(sd, arch, variant):
    with pytest.raises(SystemExit, match="refusing to push"):
        check_arch(sd, arch, "ckpt.pt", variant)


def test_pos_embed_alone_does_not_decide():
    """Both families carry pos_embed, so it cannot be the discriminator."""
    assert "pos_embed" in sudoku_sd() and "pos_embed" in grid_sd()
