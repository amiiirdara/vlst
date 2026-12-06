"""Build a Kaggle notebook that runs every RUN_PRESET of the benchmark in one session.

The sweep notebook is generated from ``code/modeling/rating/baseline_plus_tabpfn.ipynb``
rather than written by hand, so the protocol (folds, seeds, tuning, metrics, output
files) stays the benchmark's own. Each preset runs the benchmark's code cells in a fresh
namespace, exactly as a separate Kaggle version with that RUN_PRESET would, and writes
to the same ``modeling_results_<tag>`` folder.

At about 2.5 h per preset on a T4 (19 Nov run without the hosted arm), five presets can
overrun Kaggle's 12 h session. Presets therefore run in priority order, each folder is
complete as soon as its preset ends, no preset starts without enough time left, and a
later version resumes by skipping any preset whose results it finds in /kaggle/working
or in an attached input (the earlier version's output).

Rebuild after any change to the benchmark notebook:

    python code/modeling/tools/build_preset_sweep_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / "code/modeling/rating/baseline_plus_tabpfn.ipynb"
TARGET = REPO / "code/modeling/rating/baseline_plus_tabpfn_presets.ipynb"
PUSH_CELL = REPO / "code/modeling/tools/kaggle_push_outputs_cell.py"

# Benchmark cells run for every preset, by their first line (indices shift when cells
# are added). The probe is cheap and defines the columns the equalisation refit needs.
CELL_MARKERS = {
    "env": "import os",
    "fit": "import json",
    "probe": "# Probe: how much of the headline AP",
    "equalise": "# Sensitivity re-fit: flatten the precision signature",
    "persist": 'OOF_DIR = Path(RESULT_DIR) / "oof"',
    "curves": "y_true_oof = np.asarray(y)",
    "calibration": "from sklearn.calibration import calibration_curve",
    "confusion": "cms_at_f1 = {}",
    "tables": "from IPython.display import display",
    "sweep": "best_name, best_ap = max(",
}

DRIVER = '''import gc
import shutil
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

# Priority order: the permissive matrix and the two LV checks answer the main question;
# the index-anchored matrix, the artefact-only negative control and the R1 split follow.
# Presets already finished in an attached earlier version are skipped. Delete names to
# run fewer.
PRESET_ORDER = [
    "permissive", "r3_lveven", "r3_lvraw", "r1_meds_only",
    "r3_anchored", "artefact_only", "r1_egfr_only",
]
SESSION_HOURS = 12.0    # Kaggle GPU session limit
HOURS_PER_PRESET = 2.8  # 19 Nov run without the hosted arm took 2.5 h; margin added
RUN_EQUALISATION = True  # precision-equalisation refit, about 3 min per preset

SESSION_START = time.time()
WORKING = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
_ORIGINAL_SHOW = plt.show
plt.show = lambda *args, **kwargs: plt.close("all")  # figures are saved to disk by each cell


def _preset_tag(preset):
    """Run only the env cell (no data, no fits) to learn the preset's output folder."""
    ns = {"__name__": "__main__"}
    exec(compile(_env_source(preset).split("is_kaggle_env =")[0], f"<env {preset}>", "exec"), ns)
    return ns["KAGGLE_RESULT_SUBDIR"]


def _env_source(preset):
    marker = "RUN_PRESET = None"
    if CELLS["env"].count(marker) != 1:
        raise ValueError("env cell must contain exactly one 'RUN_PRESET = None'")
    return CELLS["env"].replace(marker, f"RUN_PRESET = {preset!r}")


def _finished(subdir):
    """Done here, or done in an attached earlier version (copied back into working)."""
    if (WORKING / subdir / "oof" / "oof_predictions.csv").is_file():
        return True
    for oof in Path("/kaggle/input").glob(f"**/{subdir}/oof/oof_predictions.csv"):
        shutil.copytree(oof.parents[1], WORKING / subdir, dirs_exist_ok=True)
        print(f"{subdir}: taken from {oof.parents[1]}")
        return True
    return False


timings = {}
for preset in PRESET_ORDER:
    subdir = _preset_tag(preset)
    if _finished(subdir):
        print(f"[{preset}] already done -> {subdir}")
        continue
    hours_left = SESSION_HOURS - (time.time() - SESSION_START) / 3600
    if hours_left < HOURS_PER_PRESET:
        print(f"[{preset}] not started: {hours_left:.1f} h left. Save this version, attach "
              "its output as input to a new version and run again to continue.")
        break
    print(f"\\n========== [{preset}] -> {subdir} ({hours_left:.1f} h left) ==========")
    started = time.time()
    # The pins live in the install cell, which runs once in the notebook's own globals.
    ns = {"__name__": "__main__", "TABPFN_PIN": TABPFN_PIN, "TABPFN_CLIENT_PIN": TABPFN_CLIENT_PIN}
    steps = [("env", _env_source(preset))] + [
        (name, CELLS[name]) for name in CELL_ORDER if name != "env"
        and (RUN_EQUALISATION or name != "equalise")
    ]
    for name, source in steps:
        exec(compile(source, f"<{preset}:{name}>", "exec"), ns)
        plt.close("all")
    timings[preset] = round((time.time() - started) / 3600, 2)
    print(f"[{preset}] finished in {timings[preset]} h")
    del ns
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass

plt.show = _ORIGINAL_SHOW

# One table across presets: pooled AP / ROC-AUC / Brier per arm, from each folder's own
# model_comparison.csv. Paired bootstrap differences against R1/R3 are computed offline
# from the oof folders, which share folds with those runs.
rows = []
for preset in PRESET_ORDER:
    subdir = _preset_tag(preset)
    table = WORKING / subdir / "tables" / "model_comparison.csv"
    if table.is_file():
        frame = pd.read_csv(table)
        frame.insert(0, "preset", preset)
        frame.insert(1, "hours", timings.get(preset))
        rows.append(frame)
if rows:
    summary = pd.concat(rows, ignore_index=True)
    summary_dir = WORKING / "preset_sweep_summary"
    summary_dir.mkdir(exist_ok=True)
    summary.to_csv(summary_dir / "preset_sweep_model_comparison.csv", index=False)
    pivot = summary.pivot_table(index="model", columns="preset", values="pr_auc")
    print(pivot.round(3).to_string())
'''


def _cell(kind: str, source: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def main() -> None:
    nb = json.loads(SOURCE.read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cells = {}
    for name, marker in CELL_MARKERS.items():
        hits = [s for s in code if s.startswith(marker)]
        if len(hits) != 1:
            raise ValueError(f"{name}: {len(hits)} code cells start with {marker!r}")
        cells[name] = hits[0]
    install = next(s for s in code if "pip install" in s)

    embedded = (
        "# Generated by code/modeling/tools/build_preset_sweep_notebook.py from\n"
        "# baseline_plus_tabpfn.ipynb. Edit the benchmark and rebuild; do not edit here.\n"
        f"CELL_ORDER = {list(CELL_MARKERS)!r}\n"
        f"CELLS = {json.dumps(cells, ensure_ascii=False, indent=1)}\n"
    )
    push = PUSH_CELL.read_text()
    out = {
        "cells": [
            _cell("markdown", "## Preset sweep\n\nRuns every `RUN_PRESET` of `baseline_plus_tabpfn.ipynb` "
                  "in one session (Dec 2026 checks of the R1/R3 controls). Hosted TabPFN is off in "
                  "every preset, so no tokens are spent. If the session ends early, save the version, "
                  "add its output as input to a new version and run again: finished presets are skipped."),
            _cell("code", install),
            _cell("code", embedded),
            _cell("code", DRIVER),
            _cell("markdown", "## Push outputs to GitHub (optional)\n\nSet `PUSH_TO_GITHUB = True` "
                  "once the `GITHUB_TOKEN` secret is attached."),
            _cell("code", "PUSH_TO_GITHUB = False\nif PUSH_TO_GITHUB:\n    exec(compile("
                  f"{push!r}, 'kaggle_push_outputs_cell', 'exec'))\n"),
        ],
        "metadata": nb.get("metadata", {}),
        "nbformat": 4,
        "nbformat_minor": nb.get("nbformat_minor", 5),
    }
    TARGET.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"Wrote {TARGET.relative_to(REPO)} ({len(cells)} benchmark cells per preset)")


if __name__ == "__main__":
    main()
