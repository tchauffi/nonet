"""Artifact: paper/results/training_dynamics.json.

Exports the train-loss / masked-cell-accuracy curves behind the plateau
figure and the breakout-step claims from the tensorboard event files:
the released 1.28M run, the ~50M run stopped on the plateau, and (once the
ablation queue has produced them) the 0.3M and 7.4M plateau probes under
runs/ablate/plateau-*.

Breakout step = first logged step with train loss < 2.0 (the entropy floor
is ln 9 ~ 2.197). Also records the first step with masked-cell accuracy > 0.9.

Run from the repo root: uv run python scripts/export_training_dynamics.py
"""
from __future__ import annotations

import glob
import json
import os

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

OUT = "paper/results/training_dynamics.json"
RUNS = {
    "1.28M (released, 128/4/4)": "runs/20260629-084338",
    "~50M (512/8/12, stopped)": "runs/20260629-074840",
}
# ablation-queue runs relevant to the dynamics claims (plateau probes and the
# NELBO-weighted loss run); each dir holds one timestamped run
for d in sorted(glob.glob("runs/ablate/plateau-*")) + \
        sorted(glob.glob("runs/ablate/nelbo-*")):
    sub = sorted(glob.glob(d + "/*"))
    if sub:
        RUNS[os.path.basename(d)] = sub[-1]


def scalars(run: str, tag: str):
    ea = EventAccumulator(run)
    ea.Reload()
    if tag not in ea.Tags()["scalars"]:
        return None
    pts = ea.Scalars(tag)
    return [(p.step, round(p.value, 4)) for p in pts]


def main():
    out = {}
    for name, run in RUNS.items():
        loss = scalars(run, "train/loss")
        acc = scalars(run, "train/cell_acc")
        entry = {
            "run_dir": run,
            "last_step": loss[-1][0],
            "final_loss": loss[-1][1],
            "breakout_step_loss<2.0":
                next((s for s, v in loss if v < 2.0), None),
            "loss_curve": loss,
        }
        if acc:
            entry["step_cell_acc>0.9"] = next((s for s, v in acc if v > 0.9),
                                              None)
            entry["cell_acc_curve"] = acc
        out[name] = entry
        print(f"{name}: last_step={entry['last_step']} "
              f"final_loss={entry['final_loss']} "
              f"breakout={entry['breakout_step_loss<2.0']} "
              f"acc>0.9@{entry.get('step_cell_acc>0.9')}")
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
