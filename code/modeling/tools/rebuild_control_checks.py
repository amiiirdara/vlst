#!/usr/bin/env python3
"""Table 4 of paper/final: every benchmark run of the sequence of controls and its Dec 2026 checks.

Reads the stored out-of-fold predictions of each run (all runs share the outer folds), draws
the same 2,000 stratified bootstrap resamples as rebuild_part4_from_kaggle_dump.py (seed 42),
and writes, per run, AP with intervals for local TabPFN v3.5, XGBoost and logistic regression,
the lead of TabPFN v3.5 over the best conventional arm, AP after precision equalisation, and
the paired difference from the run's reference. The frozen Wang score is scored on the same
resamples. Nothing is refitted.

    .venv/bin/python code/modeling/tools/rebuild_control_checks.py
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

DUMP = ROOT / "code/modeling/rating/Kaggle_baseline_plus_tabpfn_results"
OUT = paper_figures("04_tabpfn_rating")
N_BOOT = 2000
SEED = 42

# label -> (run folder, predictors, reference run for the paired difference, group)
RUNS = {
    "Unrestricted": (ROOT / "data/result/modeling_results", 80, "R1", "sequence"),
    "Medication fields removed only": (DUMP / "custom_meds1_egfr0_r30/modeling_results_custom_meds1_egfr0_r30_tuned", 76, "R1", "R1 split"),
    "eGFR recalculated only": (DUMP / "custom_meds0_egfr1_r30/modeling_results_custom_meds0_egfr1_r30_tuned", 80, "R1", "R1 split"),
    "R1": (DUMP / "r1_postpci/modeling_results_r1_postpci_tuned", 76, "R3", "sequence"),
    "R3": (DUMP / "r3_residual/modeling_results_r3_residual_tuned", 75, None, "sequence"),
    "R3, CaI censored": (DUMP / "r3_caicensor/modeling_results_r3_caicensor_tuned", 76, "R3", "R3 variant"),
    "R3 + rounded WBC": (DUMP / "r3_residual_wbcround/modeling_results_r3_residual_wbcround_tuned", 76, "R3", "R3 variant"),
    "R3, LV in even millimetres": (DUMP / "r3_residual_lveven/modeling_results_r3_residual_lveven_tuned", 75, "R3", "R3 variant"),
    "R3, LV unrounded": (DUMP / "r3_residual_lvraw/modeling_results_r3_residual_lvraw_tuned", 75, "R3", "R3 variant"),
    "Least restrictive": (DUMP / "r3_caicensor_lveven_wbcround/modeling_results_r3_caicensor_lveven_wbcround_tuned", 77, "R3", "R3 variant"),
    "Index-anchored": (DUMP / "r3_residual_anchored/modeling_results_r3_residual_anchored_tuned", 59, "R3", "R3 variant"),
    "Recording format only": (DUMP / "artefact_only/modeling_results_artefact_only_tuned", 243, "R3", "negative control"),
}
CONVENTIONAL = {
    "xgboost_prob": "XGBoost",
    "lightgbm_prob": "LightGBM",
    "catboost_prob": "CatBoost",
    "logistic_regression_prob": "Logistic regression",
    "random_forest_prob": "Random forest",
}


def wang_score(raw: pd.DataFrame) -> np.ndarray:
    """Published integer points, frozen; absence of post-dilation carries the 4 points."""
    return (
        raw["Diabetes"] + raw["Initial diagnosis-AMI"] + raw["CKD90"] + raw["3-vessel disease"] + raw["PES"]
        + 3 * raw["Previous PCI"] + 4 * raw["No postdilation"] + 2 * raw["No.of stents per lesion"]
    ).to_numpy(dtype=float)


def main() -> None:
    oof = {}
    for run, (folder, *_rest) in RUNS.items():
        frame = pd.read_csv(folder / "oof/oof_predictions.csv")
        assert len(frame) == 5185 and int(frame["y"].sum()) == 92, run
        oof[run] = frame
    y = oof["R3"]["y"].to_numpy()
    for run, frame in oof.items():
        assert (frame["y"].to_numpy() == y).all() and (frame["fold"].to_numpy() == oof["R3"]["fold"].to_numpy()).all(), run
    raw = pd.read_csv(ROOT / "data/raw/VLST.csv")
    assert (raw["Stent thrombosis"].to_numpy() == y).all()
    wang = wang_score(raw)

    rng = np.random.default_rng(SEED)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    resamples = [np.concatenate([rng.choice(pos, pos.size, replace=True), rng.choice(neg, neg.size, replace=True)])
                 for _ in range(N_BOOT)]
    cache: dict[tuple[str, str], np.ndarray] = {}

    def boot(run: str, column: str) -> np.ndarray:
        if (run, column) not in cache:
            p = wang if run == "Wang" else oof[run][column].to_numpy()
            cache[run, column] = np.array([average_precision_score(y[i], p[i]) for i in resamples])
        return cache[run, column]

    def point(run: str, column: str) -> float:
        return float(average_precision_score(y, wang if run == "Wang" else oof[run][column]))

    def diff(run_a, col_a, run_b, col_b) -> dict:
        d = boot(run_a, col_a) - boot(run_b, col_b)
        return {"delta": point(run_a, col_a) - point(run_b, col_b), "low": float(np.percentile(d, 2.5)),
                "high": float(np.percentile(d, 97.5)), "share_le0": float((d <= 0).mean())}

    rows = []
    for run, (folder, n_pred, ref, group) in RUNS.items():
        frame = oof[run]
        row = {"run": run, "group": group, "predictors": n_pred, "reference": ref or ""}
        for column, name in (("tabpfn_v3_5_prob", "tabpfn"), ("xgboost_prob", "xgb"), ("logistic_regression_prob", "lr")):
            b = boot(run, column)
            row[f"{name}_ap"] = point(run, column)
            row[f"{name}_low"], row[f"{name}_high"] = np.percentile(b, [2.5, 97.5])
        row["tabpfn_roc_auc"] = roc_auc_score(y, frame["tabpfn_v3_5_prob"])
        best = max(CONVENTIONAL, key=lambda c: point(run, c))
        lead = diff(run, "tabpfn_v3_5_prob", run, best)
        row.update(best_conventional=CONVENTIONAL[best], best_conventional_ap=point(run, best),
                   lead=lead["delta"], lead_low=lead["low"], lead_high=lead["high"], lead_share_le0=lead["share_le0"])
        eq = pd.read_csv(folder / "tables/precision_equalised_sensitivity.csv").set_index("model")
        row["tabpfn_equalised"] = eq.loc["TabPFN v3.5", "ap_equalised"] if "TabPFN v3.5" in eq.index else np.nan
        row["xgb_equalised"] = eq.loc["XGBoost", "ap_equalised"] if "XGBoost" in eq.index else np.nan
        if ref:
            for column, name in (("tabpfn_v3_5_prob", "tabpfn"), ("xgboost_prob", "xgb")):
                d = diff(run, column, ref, column)
                row.update({f"{name}_vs_ref": d["delta"], f"{name}_vs_ref_low": d["low"],
                            f"{name}_vs_ref_high": d["high"], f"{name}_vs_ref_share_le0": d["share_le0"]})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "paper_table4_control_checks.csv", index=False)

    extra = {
        "R1 split: medication-only minus eGFR-only (TabPFN v3.5)": diff("Medication fields removed only", "tabpfn_v3_5_prob", "eGFR recalculated only", "tabpfn_v3_5_prob"),
        "LV unrounded minus LV even (TabPFN v3.5)": diff("R3, LV unrounded", "tabpfn_v3_5_prob", "R3, LV in even millimetres", "tabpfn_v3_5_prob"),
        "Least restrictive minus R1 (TabPFN v3.5)": diff("Least restrictive", "tabpfn_v3_5_prob", "R1", "tabpfn_v3_5_prob"),
        "Index-anchored TabPFN v3.5 minus Wang score": diff("Index-anchored", "tabpfn_v3_5_prob", "Wang", "score"),
        "Index-anchored logistic regression minus Wang score": diff("Index-anchored", "logistic_regression_prob", "Wang", "score"),
    }
    wang_b = boot("Wang", "score")
    extra_rows = [{"contrast": k, **v} for k, v in extra.items()]
    extra_rows.append({"contrast": "Wang score AP", "delta": point("Wang", "score"),
                       "low": float(np.percentile(wang_b, 2.5)), "high": float(np.percentile(wang_b, 97.5)), "share_le0": np.nan})
    pd.DataFrame(extra_rows).to_csv(OUT / "paper_table_s_control_check_contrasts.csv", index=False)

    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))
    print(pd.DataFrame(extra_rows).round(3).to_string(index=False))
    print(f"Wang score ROC-AUC {roc_auc_score(y, wang):.3f}")


if __name__ == "__main__":
    main()
