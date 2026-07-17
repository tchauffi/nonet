"""Artifact: paper/results/llm_bench_analysis.json.

Every quantitative claim Section "Specialist vs. generalist" makes beyond the
raw win/loss counts, computed from the released per-puzzle records
(llm_bench_gemma4_31b.jsonl) plus a re-run of SudokuDiT on the identical
boards to record per-puzzle step counts (the JSONL scored the DiT but did not
log how many forward passes each solve took).

Run from the repo root: uv run python scripts/analyze_llm_bench.py
"""
from __future__ import annotations

import json
import re
import statistics

import torch
from datasets import load_dataset

from nonet.hub import load_solver

JSONL = "paper/results/llm_bench_gemma4_31b.jsonl"
OUT = "paper/results/llm_bench_analysis.json"
APPENDIX_IDX = 266  # the walked-through failure in the appendix

BANDS = [("easy(<=39)", lambda b: b <= 39),
         ("mid(40-49)", lambda b: 40 <= b <= 49),
         ("hard(50+)", lambda b: b >= 50)]


def band_of(blanks: int) -> str:
    return next(name for name, f in BANDS if f(blanks))


def violated_groups(grid: list[int]) -> int:
    """Number of the 27 row/col/box groups containing a duplicate digit."""
    groups = [[r * 9 + c for c in range(9)] for r in range(9)]
    groups += [[r * 9 + c for r in range(9)] for c in range(9)]
    groups += [[(br * 3 + r) * 9 + bc * 3 + c for r in range(3) for c in range(3)]
               for br in range(3) for bc in range(3)]
    bad = excess = 0
    for g in groups:
        vals = [grid[i] for i in g if 1 <= grid[i] <= 9]
        bad += len(vals) != len(set(vals))
        excess += len(vals) - len(set(vals))
    return bad, excess


def main():
    recs = [json.loads(l) for l in open(JSONL)]
    ds = load_dataset("Ritvik19/Sudoku-Dataset", split="validation")
    solutions = {r["idx"]: [int(c) for c in ds[r["idx"]]["solution"]]
                 for r in recs}

    # ---- per-band solve counts and thinking spend ------------------------
    bands = {}
    for name, f in BANDS:
        rs = [r for r in recs if f(r["blanks"])]
        bands[name] = {
            "n": len(rs),
            "llm_valid": sum(r["llm"]["valid"] for r in rs),
            "dit_valid": sum(r["dit"]["valid"] for r in rs),
            "mean_thinking_tokens": round(
                statistics.mean(r["llm_eval_count"] for r in rs), 1),
        }

    # ---- failure anatomy -------------------------------------------------
    fails = [r for r in recs if not r["llm"]["valid"]]
    truncated = [r for r in fails if r["llm_done_reason"] == "length"]
    complete_fails = [r for r in fails if r["llm"]["complete"]]
    frac_correct = []
    for r in complete_fails:
        sol = solutions[r["idx"]]
        grid = [int(c) for c in r["llm_grid"]]
        blanks = [i for i, p in enumerate(r["puzzle"]) if p == "0"]
        frac_correct.append(sum(grid[i] == sol[i] for i in blanks) / len(blanks))
    waits = [len(re.findall(r"\bwait\b", r["llm_thinking"], re.IGNORECASE))
             for r in complete_fails]

    # ---- censored budget curve -------------------------------------------
    solved_tokens = sorted(r["llm_eval_count"] for r in recs
                           if r["llm"]["valid"])
    curve = [{"budget": b, "solved": sum(t <= b for t in solved_tokens)}
             for b in [2000, 5000, 8000, 10000, 12000, 14000, 16000, 18000,
                       20000, 25000, 30000]]

    # ---- SudokuDiT on the identical boards, with step counts -------------
    solver = load_solver()
    dit = []
    for r in recs:
        x = torch.tensor([int(c) for c in r["puzzle"]]).unsqueeze(0)
        _, trace, _ = solver.solve(x, num_steps=81, conf_threshold=0.999,
                                   return_trace=True)
        steps = len(trace) - 1
        dit.append({"idx": r["idx"], "blanks": r["blanks"], "steps": steps,
                    "valid": r["dit"]["valid"]})

    # ---- appendix walkthrough numbers ------------------------------------
    a = next(r for r in recs if r["idx"] == APPENDIX_IDX)
    sol = solutions[APPENDIX_IDX]
    grid = [int(c) for c in a["llm_grid"]]
    blanks = [i for i, p in enumerate(a["puzzle"]) if p == "0"]
    vg, vex = violated_groups(grid)
    appendix = {
        "idx": APPENDIX_IDX,
        "blanks": a["blanks"],
        "givens": 81 - a["blanks"],
        "thinking_tokens": a["llm_eval_count"],
        "done_reason": a["llm_done_reason"],
        "clues_ok": a["llm"]["clues_ok"],
        "blanks_matching_solution": sum(grid[i] == sol[i] for i in blanks),
        "violated_groups": vg,
        "violated_duplicate_digits": vex,
    }

    out = {
        "n": len(recs),
        "llm_model": recs[0]["model"],
        "llm_valid_total": sum(r["llm"]["valid"] for r in recs),
        "dit_valid_total": sum(r["dit"]["valid"] for r in recs),
        "mean_thinking_tokens": round(
            statistics.mean(r["llm_eval_count"] for r in recs), 1),
        "bands": bands,
        "failures": {
            "total": len(fails),
            "truncated_no_grid": len(truncated),
            "complete_but_invalid": len(complete_fails),
            "clues_respected": sum(r["llm"]["clues_ok"] for r in complete_fails),
            "clues_overwritten": sum(not r["llm"]["clues_ok"]
                                     for r in complete_fails),
            "frac_blanks_correct_mean": round(statistics.mean(frac_correct), 3),
            "frac_blanks_correct_min": round(min(frac_correct), 3),
            "frac_blanks_correct_max": round(max(frac_correct), 3),
            "wait_count_mean": round(statistics.mean(waits), 1),
            "wait_count_median": statistics.median(waits),
        },
        "budget_curve": curve,
        "max_tokens_of_any_solve": solved_tokens[-1],
        "dit_steps_mean": round(statistics.mean(d["steps"] for d in dit), 2),
        "dit_per_puzzle": dit,
        "appendix_failure": appendix,
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "dit_per_puzzle"},
                     indent=1))


if __name__ == "__main__":
    main()
