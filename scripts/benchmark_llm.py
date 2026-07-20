"""Benchmark: SudokuDiT vs a general-purpose LLM (via a local Ollama server)
solving the same held-out puzzles by pure text reasoning (no code, no tools).

    uv run python scripts/benchmark_llm.py --model gemma4:26b --n 24

Protocol
--------
- Sample --n puzzles from the validation split, stratified over difficulty
  (equal thirds: <=39 blanks / 40-49 / 50+), deterministic in --seed.
- LLM: one chat turn per puzzle; the prompt forbids code and asks for the
  completed grid as 9 lines of 9 digits after the marker "FINAL:". Thinking
  models get their full reasoning budget (--num-predict) and only the final
  answer channel is graded -- never digits scraped from the reasoning trace.
- SudokuDiT: the released checkpoint with the adaptive decoder (tau=0.999)
  on the identical puzzles.
- Scoring (both): emitted a complete 81-cell grid; clues respected;
  valid_sudoku (SudokuJudge.is_solved); exact_match vs the reference.
  valid >= exact structurally; on non-unique puzzles valid is the fair one.

Results are appended per puzzle to --out (JSONL: puzzle, blanks, raw reply,
grid, metrics) so an interrupted run keeps its finished puzzles.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request

import torch

from nonet.hub import BASE_REPO, load_solver
from nonet.sudokuer import SudokuJudge

OLLAMA = "http://localhost:11434/api/chat"

PROMPT = """\
Solve this Sudoku puzzle. 0 marks an empty cell.

{grid}

Rules: each row, each column and each 3x3 box must contain the digits 1-9
exactly once. The given digits must not be changed.

Solve it by careful logical reasoning only. Do NOT write or simulate code.

When you are done, output the completed grid on the last lines of your
answer, in exactly this format: the marker FINAL: on its own line, then
9 lines of 9 digits with no spaces.
"""


def fmt_grid(cells: list[int]) -> str:
    return "\n".join("".join(str(v) for v in cells[r * 9:(r + 1) * 9])
                     for r in range(9))


def ask_ollama(model: str, puzzle: list[int], num_ctx: int, num_predict: int,
               timeout: int) -> dict:
    req = {
        "model": model,
        "messages": [{"role": "user",
                      "content": PROMPT.format(grid=fmt_grid(puzzle))}],
        "stream": False,
        "think": True,
        "options": {"num_ctx": num_ctx, "num_predict": num_predict,
                    "temperature": 0.0},
    }
    data = json.dumps(req).encode()
    t0 = time.time()
    with urllib.request.urlopen(
            urllib.request.Request(OLLAMA, data=data,
                                   headers={"Content-Type": "application/json"}),
            timeout=timeout) as r:
        out = json.load(r)
    msg = out.get("message", {})
    return {
        "content": msg.get("content", ""),
        "thinking": msg.get("thinking", "") or "",
        "done_reason": out.get("done_reason", ""),
        "eval_count": out.get("eval_count", 0),        # generated tokens
        "seconds": round(time.time() - t0, 1),
    }


def parse_grid(text: str) -> list[int] | None:
    """The model's FINAL grid: 9 digit-rows after the last FINAL: marker
    (fallback: the last 9 consecutive 9-digit lines anywhere)."""
    if "FINAL" in text:
        text = text[text.rfind("FINAL"):]
    rows = re.findall(r"(?<!\d)(\d{9})(?!\d)", text)
    if len(rows) < 9:
        return None
    return [int(c) for row in rows[:9] for c in row]


def score(grid: list[int] | None, puzzle: list[int], solution: list[int],
          judge: SudokuJudge) -> dict:
    if grid is None:
        return {"complete": False, "clues_ok": False, "valid": False,
                "exact": False}
    clues_ok = all(g == p for g, p in zip(grid, puzzle) if p != 0)
    t = torch.tensor(grid).unsqueeze(0)
    return {
        "complete": all(1 <= v <= 9 for v in grid),
        "clues_ok": clues_ok,
        "valid": bool(judge.is_solved(t)[0].item()) and clues_ok,
        "exact": grid == solution,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gemma4:26b")
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--num-ctx", type=int, default=16384)
    p.add_argument("--num-predict", type=int, default=14000)
    p.add_argument("--timeout", type=int, default=3600, help="s per puzzle")
    p.add_argument("--out", default="paper/results/llm_bench.jsonl")
    p.add_argument("--skip-llm", action="store_true",
                   help="only run/score SudokuDiT on the sample")
    args = p.parse_args()

    from datasets import load_dataset
    ds = load_dataset("Ritvik19/Sudoku-Dataset", split="validation")
    rng = random.Random(args.seed)

    # stratified sample: equal thirds easy (<=39) / mid (40-49) / hard (50+)
    bands = {"easy": [], "mid": [], "hard": []}
    idx = list(range(len(ds)))
    rng.shuffle(idx)
    per = args.n // 3
    for i in idx:
        b = ds[i]["puzzle"].count("0")
        band = "easy" if b <= 39 else "mid" if b <= 49 else "hard"
        if len(bands[band]) < per + (args.n - 3 * per if band == "hard" else 0):
            bands[band].append(i)
        if sum(len(v) for v in bands.values()) == args.n:
            break
    sample = [i for v in bands.values() for i in v]

    judge = SudokuJudge()
    solver = load_solver(BASE_REPO)
    device = next(solver.model.parameters()).device

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    done = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {r["idx"]: r for l in f if l.strip()
                    for r in [json.loads(l)]}

    agg = {"dit": [], "llm": []}
    with open(args.out, "a") as f:
        for k, i in enumerate(sample):
            row = ds[i]
            puzzle = [int(c) for c in row["puzzle"]]
            solution = [int(c) for c in row["solution"]]
            blanks = puzzle.count(0)

            x = torch.tensor(puzzle, device=device).unsqueeze(0)
            dit_grid = solver.solve(x, num_steps=81,
                                    conf_threshold=0.999)[0].tolist()
            dit = score(dit_grid, puzzle, solution, judge)
            agg["dit"].append(dit)

            if args.skip_llm or i in done:
                status = "cached" if i in done else "dit-only"
                if i in done:
                    agg["llm"].append(done[i]["llm"])
                print(f"[{k+1}/{args.n}] idx={i} blanks={blanks} "
                      f"dit_valid={dit['valid']} ({status})", flush=True)
                continue

            reply = ask_ollama(args.model, puzzle, args.num_ctx,
                               args.num_predict, args.timeout)
            grid = parse_grid(reply["content"])
            llm = score(grid, puzzle, solution, judge)
            agg["llm"].append(llm)
            rec = {"idx": i, "blanks": blanks, "model": args.model,
                   "puzzle": row["puzzle"], "llm": llm, "dit": dit,
                   "llm_grid": "".join(map(str, grid)) if grid else None,
                   **{f"llm_{k2}": v for k2, v in reply.items()}}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{k+1}/{args.n}] idx={i} blanks={blanks} "
                  f"dit_valid={dit['valid']} llm_valid={llm['valid']} "
                  f"complete={llm['complete']} tok={reply['eval_count']} "
                  f"{reply['seconds']}s {reply['done_reason']}", flush=True)

    for name, rows in agg.items():
        if not rows:
            continue
        n = len(rows)
        print(f"{name}: n={n} "
              f"valid={sum(r['valid'] for r in rows)}/{n} "
              f"exact={sum(r['exact'] for r in rows)}/{n} "
              f"complete={sum(r['complete'] for r in rows)}/{n}")


if __name__ == "__main__":
    main()
