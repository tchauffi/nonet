"""Maze path-planning task for the schedule-transfer study.

A sample is a perfect maze (recursive backtracker, so the corridor graph is a
tree) with a start and goal room: the S->G path is unique by construction,
so valid == exact and the uniqueness audit that Sudoku needed is moot.

Board encoding, mirroring the Sudoku token layout (MASK_TOKEN = 0):

    0 = [MASK] / blank        (open cell the model must label)
    1 = wall                  (given, never masked)
    2 = open, not on the path
    3 = on the path           (start and goal are given as 3)

``question`` has walls + start/goal filled and 0 elsewhere; ``answer`` is the
fully labeled board. ``keep = question != 0`` reproduces the conditional
training regime (clues never masked, never scored).
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import nn

MASK, WALL, OPEN, PATH = 0, 1, 2, 3
NUM_CLASSES = 3  # wall / open / path (MASK excluded, as with Sudoku's digits)


def generate_maze(rooms: int, rng: np.random.Generator) -> np.ndarray:
    """Perfect maze via iterative recursive backtracker.

    Returns (H, H) uint8 with 1 = wall, 0 = open, H = 2 * rooms + 1. Rooms sit
    at odd coordinates; carving a passage opens the wall cell between rooms.
    """
    H = 2 * rooms + 1
    g = np.ones((H, H), np.uint8)
    r0, c0 = int(rng.integers(rooms)), int(rng.integers(rooms))
    visited = np.zeros((rooms, rooms), bool)
    visited[r0, c0] = True
    g[2 * r0 + 1, 2 * c0 + 1] = 0
    stack = [(r0, c0)]
    while stack:
        r, c = stack[-1]
        nbrs = [(r + dr, c + dc)
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if 0 <= r + dr < rooms and 0 <= c + dc < rooms
                and not visited[r + dr, c + dc]]
        if not nbrs:
            stack.pop()
            continue
        nr, nc = nbrs[rng.integers(len(nbrs))]
        visited[nr, nc] = True
        g[2 * nr + 1, 2 * nc + 1] = 0
        g[r + nr + 1, c + nc + 1] = 0  # wall cell between the two rooms
        stack.append((nr, nc))
    return g


def _bfs_path(g: np.ndarray, s: tuple[int, int],
              t: tuple[int, int]) -> list[tuple[int, int]]:
    """Shortest open-cell path from s to t (unique in a perfect maze)."""
    H, W = g.shape
    prev: dict[tuple[int, int], tuple[int, int]] = {s: s}
    q = deque([s])
    while q:
        cur = q.popleft()
        if cur == t:
            break
        r, c = cur
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (r + dr, c + dc)
            if (0 <= nxt[0] < H and 0 <= nxt[1] < W
                    and g[nxt] == 0 and nxt not in prev):
                prev[nxt] = cur
                q.append(nxt)
    path = [t]
    while path[-1] != s:
        path.append(prev[path[-1]])
    return path[::-1]


def make_samples(n: int, rooms: int = 7, samples_per_maze: int = 4,
                 seed: int = 0, log_every: int = 0
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (question, answer, path_len) arrays of n samples, flattened
    row-major to (n, (2*rooms+1)**2) uint8. Each maze contributes up to
    ``samples_per_maze`` distinct start/goal pairs."""
    rng = np.random.default_rng(seed)
    H = 2 * rooms + 1
    qs = np.empty((n, H * H), np.uint8)
    ans = np.empty((n, H * H), np.uint8)
    lens = np.empty(n, np.uint16)
    i = 0
    while i < n:
        g = generate_maze(rooms, rng)
        base = np.where(g == 1, WALL, OPEN).astype(np.uint8)
        qbase = np.where(g == 1, WALL, MASK).astype(np.uint8)
        for _ in range(min(samples_per_maze, n - i)):
            a, b = rng.choice(rooms * rooms, size=2, replace=False)
            s = (2 * int(a // rooms) + 1, 2 * int(a % rooms) + 1)
            t = (2 * int(b // rooms) + 1, 2 * int(b % rooms) + 1)
            path = _bfs_path(g, s, t)
            answer = base.copy()
            question = qbase.copy()
            for cell in path:
                answer[cell] = PATH
            question[s] = PATH
            question[t] = PATH
            qs[i] = question.reshape(-1)
            ans[i] = answer.reshape(-1)
            lens[i] = len(path)
            i += 1
            if log_every and i % log_every == 0:
                print(f"  {i}/{n} samples", flush=True)
    return qs, ans, lens


class MazeJudge(nn.Module):
    """Structural validity check for predicted maze boards, batched.

    A prediction is valid iff it agrees with every given cell (walls,
    start/goal), labels every blank as OPEN or PATH, and its PATH cells form a
    simple path between the two given endpoints: endpoints have exactly one
    PATH neighbor, interior PATH cells exactly two, and the set is connected.
    In a perfect maze the unique such set is the true path, so valid == exact;
    the structural check is kept as the honest metric (it would also grade
    braided, multi-solution mazes).
    """

    def __init__(self, side: int):
        super().__init__()
        self.side = side

    @staticmethod
    def _neighbor_count(P: torch.Tensor) -> torch.Tensor:
        nb = torch.zeros_like(P, dtype=torch.int8)
        nb[:, 1:, :] += P[:, :-1, :].to(torch.int8)
        nb[:, :-1, :] += P[:, 1:, :].to(torch.int8)
        nb[:, :, 1:] += P[:, :, :-1].to(torch.int8)
        nb[:, :, :-1] += P[:, :, 1:].to(torch.int8)
        return nb

    def is_valid(self, pred: torch.Tensor, question: torch.Tensor) -> torch.Tensor:
        s = self.side
        B = pred.shape[0] if pred.dim() > 1 else 1
        pred = pred.view(B, s, s)
        question = question.view(B, s, s)

        given = question != MASK
        agrees = ((pred == question) | ~given).all(dim=(1, 2))
        filled = ((pred == OPEN) | (pred == PATH) | (pred == WALL)).all(dim=(1, 2))
        no_new_walls = ((pred == WALL) == (question == WALL)).all(dim=(1, 2))

        P = pred == PATH
        e = question == PATH                       # the two endpoints
        deg = self._neighbor_count(P)
        deg_ok = (~P | (e & (deg == 1)) | (~e & (deg == 2))).all(dim=(1, 2))

        # connectivity: flood-fill from one endpoint through PATH cells
        seed = torch.zeros_like(P)
        flat = e.view(B, -1)
        seed.view(B, -1).scatter_(1, flat.float().argmax(dim=1, keepdim=True), True)
        reach = seed & P
        for _ in range(s * s):
            grown = reach.clone()
            grown[:, 1:, :] |= reach[:, :-1, :]
            grown[:, :-1, :] |= reach[:, 1:, :]
            grown[:, :, 1:] |= reach[:, :, :-1]
            grown[:, :, :-1] |= reach[:, :, 1:]
            grown &= P
            grown |= reach
            if torch.equal(grown, reach):
                break
            reach = grown
        connected = (reach == P).all(dim=(1, 2))

        return agrees & filled & no_new_walls & deg_ok & connected


if __name__ == "__main__":
    import time

    t0 = time.time()
    q, a, lens = make_samples(1000, rooms=7, seed=0)
    print(f"1000 samples in {time.time() - t0:.2f}s | "
          f"path len min/median/max = {lens.min()}/{int(np.median(lens))}/{lens.max()} | "
          f"blanks per board = {(q == MASK).sum(1).min()}-{(q == MASK).sum(1).max()}")
    judge = MazeJudge(side=15)
    ans = torch.from_numpy(a.astype(np.int64))
    qs = torch.from_numpy(q.astype(np.int64))
    print("true answers valid:", judge.is_valid(ans, qs).float().mean().item())
    broken = ans.clone()
    first_open = ((ans == OPEN) & (qs == MASK)).float().argmax(dim=1)
    broken[torch.arange(1000), first_open] = PATH
    flipped = ans.clone()
    first_path = ((ans == PATH) & (qs == MASK)).float().argmax(dim=1)
    flipped[torch.arange(1000), first_path] = OPEN
    print("corrupted (+PATH) valid:", judge.is_valid(broken, qs).float().mean().item())
    print("corrupted (-PATH) valid:", judge.is_valid(flipped, qs).float().mean().item())
