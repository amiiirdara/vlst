#!/usr/bin/env python3
"""Reviewer checks of the R3 analysis, from stored predictions; nothing is refitted.

1. Lead of local TabPFN v3.5 over the best conventional arm after precision equalisation,
   from the R3 rerun's ``oof_predictions_equalised.csv`` (same outer folds as R3).
2. Fixed-horizon label: VLST within 1,241 days, the shortest control follow-up, so every
   patient is observed for the whole window. AP per arm, TabPFN lead, and the frozen Wang
   score on the same label.

Kaggle outputs of baseline_plus_tabpfn_presets.ipynb (presets "r3" and "r3_landmark") go in
RUN_DIR. Parts whose files are missing are skipped. Same 2,000 stratified resamples (seed 42)
as rebuild_control_checks.py, drawn on each part's own label.

    .venv/bin/python code/modeling/tools/rebuild_reviewer_checks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "modeling" / "tools"))
from paper_paths import paper_figures  # noqa: E402
from rebuild_control_checks import CONVENTIONAL, wang_score  # noqa: E402

DUMP = ROOT / "code/modeling/rating/Kaggle_baseline_plus_tabpfn_results"
RUN_DIR = DUMP / "reviewer_checks"
R3_STORED = DUMP / "r3_residual/modeling_results_r3_residual_tuned"
R3_RERUN = RUN_DIR / "modeling_results_r3_residual_tuned"
LANDMARK = RUN_DIR / "modeling_results_r3_residual_landmark1241_tuned"
LANDMARK_DAYS = 1241
OUT = paper_figures("04_tabpfn_rating")
N_BOOT, SEED = 2000, 42
TABPFN = "tabpfn_v3_5_prob"


def resamples(y: np.ndarray) -> list[np.ndarray]:
    rng = np.random.default_rng(SEED)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return [np.concatenate([rng.choice(pos, pos.size, replace=True), rng.choice(neg, neg.size, replace=True)])
            for _ in range(N_BOOT)]


def summarise(y: np.ndarray, scores: dict[str, np.ndarray], part: str) -> list[dict]:
    """AP with interval per arm, and paired differences of TabPFN v3.5 from every other arm."""
    idx = resamples(y)
    boot = {k: np.array([average_precision_score(y[i], v[i]) for i in idx]) for k, v in scores.items()}
    rows = []
    for name, p in scores.items():
        lo, hi = np.percentile(boot[name], [2.5, 97.5])
        rows.append({"part": part, "row": name, "ap": average_precision_score(y, p), "low": lo, "high": hi,
                     "roc_auc": roc_auc_score(y, p)})
    if TABPFN in scores:
        for name in scores:
            if name == TABPFN:
                continue
            d = boot[TABPFN] - boot[name]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"part": part, "row": f"TabPFN v3.5 minus {name}",
                         "ap": average_precision_score(y, scores[TABPFN]) - average_precision_score(y, scores[name]),
                         "low": lo, "high": hi, "share_le0": float((d <= 0).mean())})
    return rows


def main() -> None:
    raw = pd.read_csv(ROOT / "data/raw/VLST.csv")
    tssi = raw["Time since stent implantation"].to_numpy()
    label = raw["Stent thrombosis"].to_numpy()
    wang = wang_score(raw)
    rows = []

    eq_file = R3_RERUN / "oof" / "oof_predictions_equalised.csv"
    if eq_file.is_file():
        eq = pd.read_csv(eq_file)
        stored = pd.read_csv(R3_STORED / "oof/oof_predictions.csv")
        rerun = pd.read_csv(R3_RERUN / "oof/oof_predictions.csv")
        assert (eq["y"].to_numpy() == label).all() and (rerun["fold"].to_numpy() == stored["fold"].to_numpy()).all()
        for col in [TABPFN, "xgboost_prob", "catboost_prob", "logistic_regression_prob", "random_forest_prob"]:
            assert np.allclose(rerun[col], stored[col]), f"R3 rerun differs from the stored R3 run in {col}"
        arms = [TABPFN, *[c for c in CONVENTIONAL if c in eq.columns]]
        rows += summarise(label, {c: eq[c].to_numpy() for c in arms}, "R3 precision-equalised")
    else:
        print(f"skipped equalised leads: {eq_file} not found")

    y_h = ((label == 1) & (tssi <= LANDMARK_DAYS)).astype(int)
    assert tssi[label == 0].min() >= LANDMARK_DAYS
    lm_file = LANDMARK / "oof" / "oof_predictions.csv"
    scores = {"wang_score": wang}
    if lm_file.is_file():
        lm = pd.read_csv(lm_file)
        assert (lm["y"].to_numpy() == y_h).all()
        scores = {c: lm[c].to_numpy() for c in [TABPFN, *CONVENTIONAL] if c in lm.columns} | scores
    else:
        print(f"landmark arms skipped: {lm_file} not found; Wang score only")
    rows += summarise(y_h, scores, f"Landmark {LANDMARK_DAYS} days ({int(y_h.sum())} events)")

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "paper_table_s_reviewer_checks.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
