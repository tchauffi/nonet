# Claim → artifact map

Every quantitative claim in `paper/main.tex`, the artifact that supports it,
and the script that regenerates the artifact. All scripts run from the repo
root with `uv run python <script>`.

## Main results (Table 1, abstract)

| Claim | Artifact | Script |
|---|---|---|
| valid 99.6%, exact 94.1%, 3.7 avg steps (natural mix, n=16k) | `main_eval.json` | `scripts/eval_main.py` |
| by-blanks breakdown (100/99.4/97.8/99.3%; 1.5/3.5/7.3/~50 steps) | `main_eval.json` | `scripts/eval_main.py` |
| step-0 ECE 0.008 (200 puzzles, 7.8k cells) | `main_eval.json` | `scripts/eval_main.py` |
| valid−exact gap = dataset non-uniqueness; 9/200 alternates all genuine (exhaustive count) | `nonunique_audit.json` | `scripts/eval_nonunique.py` |

## Adaptive decoding (Table 2)

| Claim | Artifact | Script |
|---|---|---|
| fixed-1/27/81 vs adaptive 0.99/0.999 on stratified 840 (hard = 60–64 blanks) | `decoding_ablation.json` | `scripts/eval_decoding.py` |
| hardest band 0% valid at 1 step → 98.3% at 81 | `decoding_ablation.json` (fixed-1) | inline in same protocol |
| adaptive ≈ fixed-81 at ~7× fewer steps | `decoding_ablation.json` | `scripts/eval_decoding.py` |

## Masking schedule (Table 3)

| Claim | Artifact | Script |
|---|---|---|
| linear > cosine-low/high @27/@81, matched decode (8k-step models): hard@81 95.8 vs 75.0 | `schedule_ablation.json` | `scripts/eval_schedule.py` (models: `nonet.trainer --schedule …`) |
| ~~mismatched decode hurts further~~ — REFUTED (cos-low + linear decode *helps* @27); claim removed from paper | `schedule_ablation.json` (`+linear-decode` entry) | `scripts/eval_schedule.py` |

## Calibration

| Claim | Artifact | Script |
|---|---|---|
| ECE 0.006–0.010 at every checkpoint 5k→50k; conf tracks acc within ~0.01 | `calibration.json` | `scripts/eval_calibration.py` |
| ls 0.1: under-confident (conf 0.831 / acc 0.907), ECE 0.076 (~10× base), solve rate 98.5 vs 98.9 | `calibration.json` (models `ls-0.1`, `stratified840_solve_rate`) | `scripts/eval_calibration.py` |
| ls 0.03: ECE triples (0.027), spread shrinks 0.163→0.148 | `calibration.json` (model `ls-0.03`) | `scripts/eval_calibration.py` |

## Training dynamics

| Claim | Artifact | Script |
|---|---|---|
| 1.28M: floor until ~1,400, >90% per-cell by ~3,300 | `training_dynamics.json` (from `runs/20260629-084338`) | `scripts/export_training_dynamics.py` |
| ~50M still on floor when stopped at 3.5k | `training_dynamics.json` (from `runs/20260629-074840`) | same |
| plateau grows with width: ~1.4k at 0.3M and 1.28M, 3.2k at 7.4M (old 1.2k/7.2k figures did not reproduce) | `training_dynamics.json` (runs `ablate/plateau-*`) | same |
| ~~NELBO prevents breakout in 8k~~ — REFUTED: it *delays* breakout (~1.9k vs ~1.55k by cell-acc); paper updated | `training_dynamics.json` (run `ablate/nelbo-8k`) | same |
| model drives one fixed batch to ≈0.03 loss in 3k steps (healthy on plateau) | `memorize_probe.json` | `scripts/probe_memorize.py` |
| released model trains in ~17 min on an RTX 5070 Ti | tensorboard wall times of `runs/20260629-084338` | `scripts/export_training_dynamics.py` run dirs |

## Conditional vs unconditional

| Claim | Artifact | Script |
|---|---|---|
| conditional vs unconditional is a wash — tie at ≤52 (99.6 vs 99.8) AND at 64-blank re-mask (98.7 vs 99.6); the old "conditional wins the tail (99.1 vs 90.7)" claim did not reproduce and was replaced | `conditional_ablation.json` | `scripts/eval_conditional.py` (model: `nonet.trainer --unconditional`) |
| both poor as unconditional generators (4.7% / 3.6% valid) | `conditional_ablation.json` (`generate_valid`) | same |

## Specialist vs generalist (Table 4, Figure 3, appendix)

| Claim | Artifact | Script |
|---|---|---|
| 22/48 vs 46/48; bands 16/6/0; tokens 9.2k/13.1k/16.7k (mean ~13k) | `llm_bench_analysis.json` (from `llm_bench_gemma4_31b.jsonl`) | `scripts/analyze_llm_bench.py` |
| 1 truncation; 25 complete-invalid; 20 clue-respecting / 5 overwriting | `llm_bench_analysis.json` | same |
| failures carry 57% of blanks correct (range 16–96%); ~30 "wait"s/trace | `llm_bench_analysis.json` | same |
| budget curve saturates at 22/48 by ~18k tokens (max solve = 17,503) | `llm_bench_analysis.json` (`budget_curve`) | same |
| SudokuDiT 8.7 forward passes on the same 48 boards | `llm_bench_analysis.json` (`dit_per_puzzle`) | same |
| appendix board: 15,899 tokens, natural stop, 31 clues respected, 21/50 blanks, 17 dup digits / 11 groups | `llm_bench_analysis.json` (`appendix_failure`) | same |
| per-puzzle prompts/replies/traces | `llm_bench_gemma4_31b.jsonl` | `scripts/benchmark_llm.py` |

## Sudoku-Extreme (Table 5)

| Claim | Artifact | Script |
|---|---|---|
| 20.2% overall; rating bands 89.5/50.2/9.5/1.9/1.3% | `sudoku_extreme_eval.json`, `sudoku_extreme_per_puzzle.csv.gz` | `scripts/eval_sudoku_extreme.py` |
| 99.9% ordinary-generator subset (median 34 givens, n≈10k); 52.7% 17-clue | `sudoku_extreme_per_puzzle.csv.gz` (by source/givens) | same |
| ~72% of test set from hardest-known collections | `sudoku_extreme_per_puzzle.csv.gz` (source column) | same |
| decline near-monotone in rating within givens (34/35 band pairs) | `sudoku_extreme_per_puzzle.csv.gz` | same |
| singles-only solver: 92% our validation vs 11% Extreme test | `singles_solver.json` | `scripts/eval_singles.py` |
| in-distribution 1.28M: ~20% @20k, 22.5% by 60k | `extreme_train_test.json`, `extreme_train_60k.json` | `scripts/train_extreme.py` |
| 7.4M in-distribution: 33.6% | `extreme_train_256.json` | same |
| HRM direct-prediction 16.9%, HRM 55.0%, TRM 87.4% | external (cited) | — |

## System

| Claim | Artifact | Script |
|---|---|---|
| checkpoint 5.1MB float32 | HF blob `tchauffi/sudoku-dit/model.safetensors` (5,133,084 B) | `scripts/push_to_hf.py` |
