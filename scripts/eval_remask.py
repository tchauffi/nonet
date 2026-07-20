"""Confidence-triggered remasking decode ("the eraser") on Sudoku-Extreme.

Standard adaptive decode commits greedily and never retracts. This variant
additionally re-examines committed non-clue cells at every step: if the
model's current probability of the digit it wrote earlier falls below a
remask threshold rho (the newer context contradicts it), the cell is
returned to [MASK] and re-decided later. Loop capped at --max-steps with a
forced fill at the end.

    uv run python scripts/eval_remask.py --ckpt <path|hub> --n 4096
"""
from __future__ import annotations

import argparse
import json

import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from nonet.hub import BASE_REPO, load_solver
from nonet.model import SudokuDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import LinearScheduler
from nonet.sudokuer import SudokuJudge


@torch.no_grad()
def solve_remask(solver, problem, tau=0.999, rho=0.5, max_steps=300):
    model = solver.model
    x = problem.clone()
    keep = x != 0
    n_blank = (~keep).sum(dim=1)
    for step in range(max_steps):
        is_mask = x == 0
        if not is_mask.any():
            break
        t = (is_mask.sum(dim=1).float() / n_blank.clamp(min=1)).clamp(0.0, 1.0)
        probs = F.softmax(model(x, t), dim=-1)                    # (B, L, 9)
        conf, pred = probs.max(dim=-1)
        pred = pred + 1
        # -- erase: committed non-clue cells the model no longer believes in
        committed = ~is_mask & ~keep
        p_own = probs.gather(-1, (x - 1).clamp(min=0).unsqueeze(-1)).squeeze(-1)
        remask = committed & (p_own < rho)
        if step < max_steps - 10:                  # stop erasing near the cap
            x = torch.where(remask, torch.zeros_like(x), x)
            is_mask = x == 0
        # -- reveal: adaptive threshold, min 1 for progress
        conf = conf.masked_fill(~is_mask, -1.0)
        k = (is_mask & (conf >= tau)).sum(dim=1).clamp(min=1)
        if step >= max_steps - 5:                  # force finish
            k = is_mask.sum(dim=1)
        rank = conf.argsort(dim=1, descending=True).argsort(dim=1)
        reveal = (rank < k.unsqueeze(1)) & is_mask
        x = torch.where(reveal, pred, x)
    return x


@torch.no_grad()
def solve_probe_remask(solver, problem, judge, tau=0.999, frac=0.3,
                       rounds=20, seed=0):
    """Honest eraser: the model can't judge cells it can see (it echoes
    them), so probe by re-masking. Solve; on still-invalid boards, re-mask a
    random fraction of non-clue cells and re-solve from that partial state;
    accept the first verified-valid grid. Uses the task's free exact checker."""
    g = torch.Generator(device=problem.device).manual_seed(seed)
    keep = problem != 0
    x = solver.solve(problem.clone(), num_steps=81, conf_threshold=tau)
    for _ in range(rounds):
        ok = judge.is_solved(x) & ((x == problem) | ~keep).all(dim=1)
        if ok.all():
            break
        m = (torch.rand(x.shape, device=x.device, generator=g) < frac) \
            & ~keep & ~ok.unsqueeze(1)
        retry = torch.where(m, torch.zeros_like(x), x)
        retry = solver.solve(retry, num_steps=81, conf_threshold=tau)
        x = torch.where(ok.unsqueeze(1), x, retry)
    return x


@torch.no_grad()
def violated_unit_cells(board):
    """(B, 81) bool: cells belonging to a row/col/box that violates Sudoku."""
    B = board.shape[0]
    dev = board.device
    oh = F.one_hot(board.clamp(min=0), 10)[..., 1:]              # (B,81,9)
    grid = oh.view(B, 9, 9, 9)
    idx = torch.arange(81, device=dev)
    r, c = idx // 9, idx % 9
    b = (r // 3) * 3 + (c // 3)
    row_bad = (grid.sum(dim=2) > 1).any(dim=-1)                  # (B,9)
    col_bad = (grid.sum(dim=1) > 1).any(dim=-1)
    box_bad = (grid.view(B, 3, 3, 3, 3, 9).sum(dim=(2, 4)) > 1) \
        .any(dim=-1).view(B, 9)
    return row_bad[:, r] | col_bad[:, c] | box_bad[:, b]


@torch.no_grad()
def solve_targeted_repair(solver, problem, judge, tau=0.999, frac=0.15,
                          rounds=20, seed=0):
    """Targeted eraser: remask every non-clue cell in a *violated* unit (the
    checker says exactly where the contradiction lives) plus a small random
    fraction for slack, then re-solve; accept the first verified-valid grid.
    Random remasking alone barely helps because surviving wrong cells drag
    the deterministic re-solve back to the same board."""
    g = torch.Generator(device=problem.device).manual_seed(seed)
    keep = problem != 0
    x = solver.solve(problem.clone(), num_steps=81, conf_threshold=tau)
    for _ in range(rounds):
        ok = judge.is_solved(x) & ((x == problem) | ~keep).all(dim=1)
        if ok.all():
            break
        bad = violated_unit_cells(x)
        rand = torch.rand(x.shape, device=x.device, generator=g) < frac
        m = (bad | rand) & ~keep & ~ok.unsqueeze(1)
        retry = torch.where(m, torch.zeros_like(x), x)
        retry = solver.solve(retry, num_steps=81, conf_threshold=tau)
        x = torch.where(ok.unsqueeze(1), x, retry)
    return x


@torch.no_grad()
def solve_restart_sample(solver, problem, judge, tau=0.999, k=32,
                         temperature=1.0, seed=0):
    """Verifier-guided restarts: greedy first; for still-invalid boards,
    re-solve from scratch with temperature sampling. High-confidence cells
    decode as usual (their sampled digit ~= argmax); the forced min-1
    reveals below tau -- exactly the under-determined branch points --
    sample alternatives in proportion to the model's own uncertainty. The
    exact checker accepts the first valid grid."""
    g = torch.Generator(device=problem.device).manual_seed(seed)
    keep = problem != 0
    x = solver.solve(problem.clone(), num_steps=81, conf_threshold=tau)
    for _ in range(k - 1):
        ok = judge.is_solved(x) & ((x == problem) | ~keep).all(dim=1)
        if ok.all():
            break
        retry = solver.solve(problem.clone(), num_steps=81, conf_threshold=tau,
                             temperature=temperature, generator=g)
        x = torch.where(ok.unsqueeze(1), x, retry)
    return x


@torch.no_grad()
def solve_smc(solver, problem, judge, tau=0.999, particles=32, seed=0,
              max_steps=200):
    """Sequential Monte Carlo over the reverse process ("particle decode"):
    each board runs `particles` temperature-1 adaptive decodes in lockstep --
    one constrained sampling process, not restarts. After every reveal step,
    particles whose committed cells already violate a row/col/box are dead
    (they can never reach a valid grid) and are resampled onto a surviving
    sibling of the same board, or back to the initial board if none survives.
    The first particle that completes checker-valid solves its board. Pruning
    acts mid-trajectory, so doomed branches die after ~20 committed cells
    instead of running to 81 like a full restart attempt."""
    device = problem.device
    model = solver.model
    g = torch.Generator(device=device).manual_seed(seed)
    N, L = problem.shape
    P = particles

    out = problem.clone()
    solved = torch.zeros(N, dtype=torch.bool, device=device)

    x = problem.repeat_interleave(P, dim=0)               # (N*P, L)
    init = x.clone()
    keep = x != 0
    n_blank = (~keep).sum(dim=1)
    gid = torch.arange(N, device=device).repeat_interleave(P)

    for _ in range(max_steps):
        if x.shape[0] == 0:
            break
        is_mask = x == 0
        t = (is_mask.sum(1).float() / n_blank.clamp(min=1)).clamp(0.0, 1.0)
        probs = F.softmax(model(x, t), dim=-1)
        pred = torch.multinomial(probs.view(-1, 9), 1,
                                 generator=g).view(x.shape) + 1
        conf = probs.max(-1).values.masked_fill(~is_mask, -1.0)
        k = (is_mask & (conf >= tau)).sum(1).clamp(min=1)
        rank = conf.argsort(1, descending=True).argsort(1)
        x = torch.where((rank < k.unsqueeze(1)) & is_mask, pred, x)

        # harvest: any complete checker-valid particle solves its board
        val = judge.is_solved(x)
        if val.any():
            out[gid[val]] = x[val]
            solved[gid[val]] = True

        # drop all particles of solved boards
        live = ~solved[gid]
        if not live.any():
            break
        x, keep, n_blank, gid, init = (x[live], keep[live], n_blank[live],
                                       gid[live], init[live])

        # prune: a violated unit can never become valid -> resample the dead
        dead = violated_unit_cells(x).any(dim=1)
        if dead.any():
            M = x.shape[0] // P
            alive = (~dead).view(M, P).float()
            has = alive.sum(dim=1) > 0
            w = alive + (~has).unsqueeze(1).float()       # dummy if all dead
            donor = torch.multinomial(w, P, replacement=True, generator=g)
            donor = (donor
                     + torch.arange(M, device=device).unsqueeze(1) * P).view(-1)
            x = torch.where(dead.unsqueeze(1), x[donor], x)
            reset = dead & (~has).repeat_interleave(P)    # no survivor: fresh
            x = torch.where(reset.unsqueeze(1), init, x)
    return out


@torch.no_grad()
def solve_backtrack(solver, problem, judge, tau=0.999, max_nodes=32,
                    p_floor=0.02, max_children=4):
    """Confidence-ordered backtracking ("solve fully, then correct depth by
    depth"). The greedy adaptive decode records every forced below-tau
    commitment -- the branch points -- with a snapshot of the board *before*
    the commitment and the digit distribution at that moment (commitment-time
    confidence is honest; post-hoc confidence on a committed cell is not, the
    model echoes it). On an invalid grid, revisit the lowest-confidence branch
    point: substitute the next-most-probable digit (candidates below p_floor
    are pruned, at most max_children per node) and re-decode the suffix
    deterministically; newly forced commitments push new branch points. The
    exact checker accepts the first valid grid. Unlike blind restarts, every
    attempt reuses the deterministic prefix and never repeats a tried branch."""
    device = problem.device
    model = solver.model
    keep = problem != 0
    n_blank = (~keep).sum(dim=1)
    B = problem.shape[0]
    stacks = [[] for _ in range(B)]          # per-board unexplored branch nodes
    expansions = torch.zeros(B, dtype=torch.long)

    def decode(idxs, boards):
        """Adaptive decode to completion; t stays normalised by the original
        problem's blank count so suffix re-decodes are conditioned faithfully.
        Forced below-tau reveals are recorded as branch nodes."""
        x = boards
        nb = n_blank[idxs]
        for _ in range(81):
            is_mask = x == 0
            if not is_mask.any():
                break
            t = (is_mask.sum(1).float() / nb.clamp(min=1)).clamp(0.0, 1.0)
            probs = F.softmax(model(x, t), dim=-1)
            conf, pred = probs.max(-1)
            pred = pred + 1
            conf = conf.masked_fill(~is_mask, -1.0)
            k = (is_mask & (conf >= tau)).sum(1).clamp(min=1)
            forced = (conf.max(1).values < tau) & is_mask.any(1)
            for j in forced.nonzero(as_tuple=True)[0].tolist():
                cell = conf[j].argmax().item()
                p = probs[j, cell]
                order = p.argsort(descending=True)
                cands = [d.item() + 1 for d in order[1:max_children]
                         if p[d] >= p_floor]
                if cands:
                    stacks[idxs[j]].append(
                        {"prefix": x[j].to("cpu", torch.uint8), "cell": cell,
                         "conf": conf[j, cell].item(), "cands": cands})
            rank = conf.argsort(1, descending=True).argsort(1)
            reveal = (rank < k.unsqueeze(1)) & is_mask
            x = torch.where(reveal, pred, x)
        return x

    out = decode(list(range(B)), problem.clone())
    ok = judge.is_solved(out) & ((out == problem) | ~keep).all(dim=1)

    while True:
        batch_idx, batch_boards = [], []
        for i in range(B):
            if ok[i] or expansions[i] >= max_nodes:
                continue
            live = [n for n in stacks[i] if n["cands"]]
            if not live:
                continue
            node = min(live, key=lambda n: n["conf"])   # least-confident first
            d = node["cands"].pop(0)                    # next-most-probable digit
            b = node["prefix"].to(device).long()
            b[node["cell"]] = d
            batch_idx.append(i)
            batch_boards.append(b)
            expansions[i] += 1
        if not batch_idx:
            break
        res = decode(batch_idx, torch.stack(batch_boards))
        sub = torch.tensor(batch_idx, device=device)
        good = judge.is_solved(res) & ((res == problem[sub]) | ~keep[sub]).all(dim=1)
        for pos, i in enumerate(batch_idx):
            if good[pos]:
                out[i] = res[pos]
                ok[i] = True
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="hub", help="'hub' or path to a .pt")
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--tau", type=float, default=0.999)
    p.add_argument("--rho", type=float, default=0.5)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--methods", default="all",
                   help="comma list: greedy,remask,probe-remask,"
                        "targeted-repair,restart-sample-k32,backtrack-32,"
                        "smc-32")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.ckpt == "hub":
        solver = load_solver(BASE_REPO, device=device)
    else:
        sd = torch.load(args.ckpt, map_location=device)
        hidden = sd["square_embed.weight"].shape[1]
        blocks = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
        heads = {128: 4, 256: 8}.get(hidden, 4)
        m = SudokuDiT(hidden_size=hidden, num_heads=heads, mlp_ratio=4.0,
                      num_blocks=blocks, grid_size=9).to(device)
        m.load_state_dict(sd)
        m.eval()
        solver = SudokuSolver(m, LinearScheduler())
    judge = SudokuJudge()

    path = hf_hub_download("sapientinc/sudoku-extreme", "test.csv",
                           repo_type="dataset")
    df = pd.read_csv(path, dtype=str).sample(n=args.n, random_state=args.seed)
    ratings = df["rating"].astype(int).to_numpy()
    tok = lambda s: [0 if c == "." else int(c) for c in s]
    X = torch.tensor([tok(q) for q in df["question"]], device=device)

    results = {}
    for name, fn in [("greedy", lambda b: solver.solve(b, num_steps=81,
                                                       conf_threshold=args.tau)),
                     ("remask", lambda b: solve_remask(solver, b, tau=args.tau,
                                                       rho=args.rho,
                                                       max_steps=args.max_steps)),
                     ("probe-remask", lambda b: solve_probe_remask(
                         solver, b, judge, tau=args.tau)),
                     ("targeted-repair", lambda b: solve_targeted_repair(
                         solver, b, judge, tau=args.tau)),
                     ("restart-sample-k32", lambda b: solve_restart_sample(
                         solver, b, judge, tau=args.tau, k=32)),
                     ("backtrack-32", lambda b: solve_backtrack(
                         solver, b, judge, tau=args.tau, max_nodes=32)),
                     ("smc-32", lambda b: solve_smc(
                         solver, b, judge, tau=args.tau, particles=32))]:
        if args.methods != "all" and name not in args.methods.split(","):
            continue
        valid = []
        for lo in range(0, len(X), args.batch_size):
            b = X[lo:lo + args.batch_size]
            out = fn(b.clone())
            keep = b != 0
            ok = ((out == b) | ~keep).all(dim=1) & judge.is_solved(out)
            valid.append(ok.cpu())
        v = torch.cat(valid).numpy()
        bands = {"rating<=2": v[ratings <= 2].mean(),
                 "rating3-9": v[(ratings > 2) & (ratings <= 9)].mean(),
                 "rating10+": v[ratings > 9].mean()}
        results[name] = {"overall": round(float(v.mean()), 4),
                         **{k: round(float(x), 4) for k, x in bands.items()}}
        print(name, results[name], flush=True)

    print(json.dumps({"ckpt": args.ckpt, "n": args.n, "rho": args.rho,
                      "tau": args.tau, **results}))


if __name__ == "__main__":
    main()
