#!/usr/bin/env python3
"""Journal-style figures for paper/final/: no in-image titles, panel letters, one style.

Every number is read from stored outputs (raw file, R3 OOF predictions, the sequence-of-controls
table, attribution CSVs); nothing is refitted.

    .venv/bin/python code/modeling/tools/build_manuscript_figures.py
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "modeling" / "tools"))
from rebuild_part3_paper_figures import ml_list_counts  # noqa: E402

OUT = ROOT / "paper/final/figures"
RAW = ROOT / "data/raw/VLST.csv"
R3_OOF = ROOT / "code/modeling/rating/Kaggle_baseline_plus_tabpfn_results/r3_residual/modeling_results_r3_residual_tuned/oof/oof_predictions.csv"
P4 = ROOT / "paper_results/04_tabpfn_rating/paper_figures"
P5 = ROOT / "paper_results/05_tabpfn_interpretability/paper_figures"
PREVALENCE = 92 / 5185

ARMS = {
    "tabpfn_thinking_v3_5_micro_prob": ("TabPFN v3.5, hosted thinking", "#0072B5", "-"),
    "tabpfn_v3_5_prob": ("TabPFN v3.5, local", "#BC3C29", "-"),
    "xgboost_prob": ("XGBoost", "#20854E", "-"),
    "tabpfn_v3_prob": ("TabPFN v3, local", "#E18727", "--"),
    "lightgbm_prob": ("LightGBM", "#6F99AD", "-"),
    "catboost_prob": ("CatBoost", "#7876B1", "-"),
    "logistic_regression_prob": ("Logistic regression", "#555555", ":"),
    "random_forest_prob": ("Random forest", "#EE4C97", ":"),
}
FEATURE_NAMES = {
    "HbA1c": "HbA1c",
    "LDL": "LDL cholesterol",
    "Stent type-SES": "Stent brand",
    "No postdilation": "No post-dilation",
    "Previous PCI": "Previous PCI",
    "1.1:1Post dilation": "Post-dilation (1.1:1)",
    "LV": "LV (5-mm bins)",
    "TG": "Triglycerides",
    "TCL": "Total cholesterol",
    "No.of stents per lesion": "Stents per lesion",
    "HDL": "HDL cholesterol",
    "ZES": "Zotarolimus-eluting stent",
    "Fiberinogen": "Fibrinogen",
    "Total stent length": "Total stent length",
    "Fast-Glu": "Fasting glucose",
    "eGFR": "eGFR (recalculated)",
    "LVEF": "LVEF",
    "Age": "Age",
    "Platelet": "Platelet count",
    "HGB": "Haemoglobin",
    "Cre": "Creatinine",
    "NO.of vessels": "Diseased vessels",
    "Min-stent diameter": "Minimum stent diameter",
    "Stent release pressure": "Stent release pressure",
}


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "savefig.dpi": 400,
        }
    )


def panel(ax, letter: str, x: float = -0.12) -> None:
    ax.text(x, 1.04, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_raw() -> list[dict]:
    with open(RAW, encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def ckd_epi_2009(cre_umol: float, age: float, male: bool) -> float:
    ratio = cre_umol / 88.4 / (0.9 if male else 0.7)
    alpha = -0.411 if male else -0.329
    return 141 * min(ratio, 1) ** alpha * max(ratio, 1) ** -1.209 * 0.993**age * (1.0 if male else 1.018)


def fig1_design() -> None:
    """Study flow: file -> audit -> staged controls -> shared nested CV -> outputs."""
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F4F7FA", ec="#0072B5", bold=False, size=7.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.5", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight="bold" if bold else "normal", linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333"))

    box(18, 89, 64, 9, "Public derivation file of Wang et al.\n5,185 patients with ACS treated by PCI; 92 VLST events (1.77%)", bold=True)
    arrow(50, 89, 50, 84.5)
    box(4, 74, 92, 10, "Recording audit: row order, raw-text precision, terminal digits, repeated values,\nconsistency of derived fields (eGFR vs creatinine; DAPT vs drug fields),\nagreement with the published Table 1", fc="#FFF8E7", ec="#E18727")
    arrow(50, 74, 50, 69.5)

    stages = [
        ("Unrestricted\n80 predictors", "TSSI and WBC excluded;\n4 laboratory fields rounded;\nbrand codebook fitted\nwithin training folds"),
        ("R1\n76 predictors", "+ follow-up antiplatelet\nfields removed;\neGFR and CKD fields\nrecalculated (CKD-EPI 2009)"),
        ("R3 (main analysis)\n75 predictors", "+ CaI removed;\nLV in 5-mm bins"),
    ]
    xs = [3, 36, 69]
    for (head, body), x in zip(stages, xs):
        main = head.startswith("R3")
        box(x, 61, 28, 8, head, fc="#E8F1F8" if not main else "#D6E7F3", ec="#0072B5", bold=True)
        box(x, 42, 28, 16, body, fc="white", ec="#0072B5")
    for x0, x1 in ((31, 36), (64, 69)):
        arrow(x0 + 0.5, 65, x1 - 0.5, 65)
    ax.text(50, 39.0, "Sensitivity runs on R3: CaI censored at 0.1; WBC kept and rounded; identical replicate run;\nprecision equalisation within every run",
            ha="center", va="top", fontsize=7.0, style="italic", color="#333333")
    arrow(50, 33.0, 50, 29.5)
    box(1, 17, 98, 12, "Shared stratified nested cross-validation in every run (5 outer × 4 inner folds; seed 42)\n"
        "Inner folds: hyperparameter search (conventional models) and F1 threshold\n"
        "Arms: logistic regression, random forest, XGBoost, LightGBM, CatBoost; TabPFN v3 and v3.5 (local);\n"
        "TabPFN v3.5 with hosted thinking (average-precision target)", fc="#F4F7FA", ec="#20854E", size=7.0)
    arrow(50, 17, 50, 12.5)
    box(1, 1, 98, 11, "Pooled out-of-fold average precision (primary), ROC-AUC, Brier score, calibration; paired stratified bootstrap.\n"
        "Separately: frozen Wang integer score; exploratory logistic models (R2); attribution on a 70/30 split",
        fc="white", ec="#20854E", size=7.0)
    save(fig, "Figure1_study_design.png")


def fig2_audit(rows: list[dict]) -> None:
    y = np.array([int(float(r["Stent thrombosis"])) for r in rows])
    rec = np.array([float(r["eGFR"]) for r in rows])
    calc = np.array([ckd_epi_2009(float(r["Cre"]), float(r["Age"]), int(float(r["Men"])) == 1) for r in rows])
    wbc_int = np.array([float(r["WBC"]).is_integer() for r in rows])
    lv_even = np.array([int(float(r["LV"])) % 2 == 0 for r in rows])
    cai = np.array([r["CaI"].strip() for r in rows])
    cai_flag = np.array([abs(float(v) - 0.034) < 1e-9 for v in cai])
    lvef56 = np.array([float(r["LVEF"]) == 56 for r in rows])
    reproduced = np.abs(rec - calc) <= 1

    fig, (a, b) = plt.subplots(1, 2, figsize=(8.2, 3.9), gridspec_kw=dict(width_ratios=[1, 1.05], wspace=0.85))
    a.scatter(calc[y == 0], rec[y == 0], s=3, color="#8491B4", alpha=0.35, lw=0, label="No VLST (n = 5,093)")
    a.scatter(calc[y == 1], rec[y == 1], s=11, color="#BC3C29", lw=0, label="VLST (n = 92)")
    lim = 195
    a.plot([0, lim], [0, lim], color="#333333", lw=0.8, ls="--", label="Identity")
    a.set(xlim=(0, lim), ylim=(0, lim), xlabel="eGFR recalculated from creatinine,\nage and sex (mL/min/1.73 m²)", ylabel="Recorded eGFR (mL/min/1.73 m²)")
    a.legend(frameon=False, loc="lower right", markerscale=1.5, handletextpad=0.3)
    panel(a, "A")

    items = [
        ("Integer-valued WBC", wbc_int),
        ("LV with even terminal digit", lv_even),
        ("Recorded eGFR within ±1\nof recalculated value", reproduced),
        ("Recorded eGFR < 90", rec < 90),
        ("Recalculated eGFR < 90", calc < 90),
        ("CaI exactly 0.034", cai_flag),
        ("LVEF exactly 56%", lvef56),
    ]
    pos = np.arange(len(items))[::-1]
    ctrl = [100 * m[y == 0].mean() for _, m in items]
    case = [100 * m[y == 1].mean() for _, m in items]
    b.barh(pos + 0.19, ctrl, height=0.36, color="#8491B4", label="No VLST")
    b.barh(pos - 0.19, case, height=0.36, color="#BC3C29", label="VLST")
    for p, c0, c1 in zip(pos, ctrl, case):
        b.text(c0 + 1, p + 0.19, f"{c0:.1f}", va="center", fontsize=6.5, color="#333333")
        b.text(c1 + 1, p - 0.19, f"{c1:.1f}", va="center", fontsize=6.5, color="#333333")
    b.set_yticks(pos)
    b.set_yticklabels([t for t, _ in items])
    b.set_xlim(0, 85)
    b.set_xlabel("Patients with the property (%)")
    b.legend(frameon=False, loc="lower right")
    panel(b, "B", x=-0.75)
    save(fig, "Figure2_recording_audit.png")


def fig3_curves() -> None:
    oof = pd.read_csv(R3_OOF)
    y = oof["y"].to_numpy(int)
    assert len(y) == 5185 and y.sum() == 92
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 4.0), gridspec_kw=dict(wspace=0.28))
    for col, (name, color, ls) in ARMS.items():
        p = oof[col].to_numpy(float)
        prec, recall, _ = precision_recall_curve(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        a.step(recall, prec, where="post", color=color, ls=ls, lw=1.1, label=f"{name} ({average_precision_score(y, p):.3f})")
        b.plot(fpr, tpr, color=color, ls=ls, lw=1.1, label=f"{name} ({roc_auc_score(y, p):.3f})")
    a.axhline(PREVALENCE, color="0.45", lw=0.8, ls=(0, (1, 2)))
    a.text(0.01, PREVALENCE + 0.012, "prevalence 0.018", ha="left", fontsize=6.5, color="0.35")
    b.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls="--")
    a.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall (sensitivity)", ylabel="Precision")
    b.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="1 − specificity", ylabel="Sensitivity")
    a.legend(frameon=True, framealpha=0.92, edgecolor="none", fontsize=6.2, loc="upper right", title="Average precision", title_fontsize=6.5)
    b.legend(frameon=True, framealpha=0.92, edgecolor="none", fontsize=6.2, loc="lower right", title="ROC-AUC", title_fontsize=6.5)
    panel(a, "A")
    panel(b, "B")
    save(fig, "Figure3_R3_pr_roc.png")


def figS2_sequence_all_arms() -> None:
    lad = pd.read_csv(P4 / "paper_table3a_sequence_of_controls.csv")
    runs = ["Unrestricted", "R1", "R3 CaI censored", "R3", "R3 + rounded WBC"]
    run_labels = {
        "Unrestricted": "Unrestricted (80)",
        "R1": "R1 (76)",
        "R3 CaI censored": "R3, CaI censored (76)",
        "R3": "R3, main analysis (75)",
        "R3 + rounded WBC": "R3 + rounded WBC (76)",
    }
    colors = dict(zip(runs, ("#BC3C29", "#E18727", "#6F99AD", "#0072B5", "#20854E")))
    arms = [
        ("TabPFN thinking v3.5 (hosted)", "TabPFN v3.5, hosted thinking"),
        ("TabPFN v3.5 (local)", "TabPFN v3.5, local"),
        ("XGBoost", "XGBoost"),
        ("LightGBM", "LightGBM"),
        ("TabPFN v3 (local)", "TabPFN v3, local"),
        ("CatBoost", "CatBoost"),
        ("Logistic regression", "Logistic regression"),
        ("Random forest", "Random forest"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    width = 0.15
    for k, run in enumerate(runs):
        sub = lad[lad["run"] == run].set_index("arm")
        for i, (arm, _) in enumerate(arms):
            if arm not in sub.index:
                continue
            r = sub.loc[arm]
            yv = i + (k - 2) * width
            main = run == "R3"
            ax.errorbar(r.ap, yv, xerr=[[r.ap - r.ap_ci_low], [r.ap_ci_high - r.ap]], fmt="o", color=colors[run],
                        ms=4.5 if main else 3.2, lw=1.3 if main else 0.8, capsize=1.5,
                        label=run_labels[run] if i == 0 or (run == "R3 + rounded WBC" and arm == "TabPFN v3.5 (local)") else None)
    ax.axvline(PREVALENCE, color="0.45", lw=0.8, ls=(0, (1, 2)))
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([lab for _, lab in arms])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Pooled out-of-fold average precision (95% bootstrap interval)")
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(run_labels[r]) for r in runs]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, loc="lower right", title="Run (predictors)", title_fontsize=7.5)
    save(fig, "FigureS2_sequence_all_arms.png")


CHECK_ROWS = [
    ("Unrestricted", "Unrestricted (80)"),
    ("R1", "R1 (76)"),
    ("R3", "R3, main analysis (75)"),
    ("Medication fields removed only", "Medication fields removed only (76)"),
    ("eGFR recalculated only", "eGFR recalculated only (80)"),
    ("R3, CaI censored", "CaI censored at 0.1 (76)"),
    ("R3 + rounded WBC", "WBC kept, rounded (76)"),
    ("R3, LV in even millimetres", "LV in even millimetres (75)"),
    ("R3, LV unrounded", "LV unrounded (75)"),
    ("Least restrictive", "Least restrictive (77)"),
    ("Index-anchored", "Index-anchored (59)"),
    ("Recording format only", "Recording format only (243)"),
]
CHECK_GROUPS = [("Sequence of controls", 0), ("Components of R1", 3), ("Variants of R3", 5), ("Negative control", 11)]


def fig4_control_checks() -> None:
    table = pd.read_csv(P4 / "paper_table4_control_checks.csv").set_index("run")
    contrasts = pd.read_csv(P4 / "paper_table_s_control_check_contrasts.csv").set_index("contrast")
    wang_ap = contrasts.loc["Wang score AP", "delta"]
    arms = [("tabpfn", "TabPFN v3.5, local", "#BC3C29", "o"), ("xgb", "XGBoost", "#20854E", "s"),
            ("lr", "Logistic regression", "#555555", "^")]
    # One blank row before each group after the first, so the group labels have room.
    ypos, y = {}, 0.0
    starts = {start for _, start in CHECK_GROUPS}
    for i, (run, _) in enumerate(CHECK_ROWS):
        if i in starts and i:
            y += 0.9
        ypos[run] = y
        y += 1.0
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    for k, (key, label, color, marker) in enumerate(arms):
        for run, _ in CHECK_ROWS:
            r = table.loc[run]
            yv = ypos[run] + (k - 1) * 0.24
            main = run == "R3"
            ax.errorbar(r[f"{key}_ap"], yv, xerr=[[r[f"{key}_ap"] - r[f"{key}_low"]], [r[f"{key}_high"] - r[f"{key}_ap"]]],
                        fmt=marker, color=color, ms=4.8 if main else 3.6, lw=1.3 if main else 0.8, capsize=1.5,
                        mfc=color, label=label if run == "R3" else None)
    r3 = ypos["R3"]
    ax.axhspan(r3 - 0.45, r3 + 0.45, color="#0072B5", alpha=0.07, lw=0)
    ax.axvline(PREVALENCE, color="0.45", lw=0.8, ls=(0, (1, 2)))
    ax.axvline(wang_ap, color="#7876B1", lw=0.9, ls="--")
    ax.text(wang_ap + 0.008, -0.9, "Wang score", color="#7876B1", fontsize=7, va="center")
    for name, start in CHECK_GROUPS:
        ax.text(-0.005, ypos[CHECK_ROWS[start][0]] - 0.62, name, transform=ax.get_yaxis_transform(), ha="right",
                fontsize=7.5, fontstyle="italic", color="0.35")
    ax.set_yticks([ypos[run] for run, _ in CHECK_ROWS])
    ax.set_yticklabels([label for _, label in CHECK_ROWS])
    ax.set_ylim(y - 0.4, -1.4)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Pooled out-of-fold average precision (95% bootstrap interval)")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "Figure4_control_checks.png")


def fig5_calibration() -> None:
    oof = pd.read_csv(R3_OOF)
    y = oof["y"].to_numpy(int)
    show = ["tabpfn_thinking_v3_5_micro_prob", "tabpfn_v3_5_prob", "tabpfn_v3_prob", "xgboost_prob", "lightgbm_prob", "catboost_prob"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.8, 3.6), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.95))
    for col in show:
        name, color, ls = ARMS[col]
        p = oof[col].to_numpy(float)
        # ten groups of equal size, ordered by predicted risk
        order = np.argsort(p, kind="mergesort")
        groups = np.array_split(order, 10)
        a.plot([p[g].mean() for g in groups], [y[g].mean() for g in groups], marker="o", ms=2.8, lw=1.0, color=color, ls=ls, label=name)
    a.plot([0, 0.3], [0, 0.3], color="0.55", lw=0.8, ls="--")
    a.set(xlim=(0, 0.3), ylim=(0, 0.3), xlabel="Mean predicted probability (decile of risk)", ylabel="Observed proportion with VLST")
    a.legend(frameon=False, fontsize=6.3, loc="upper left")
    panel(a, "A")

    null = PREVALENCE * (1 - PREVALENCE)
    names, scaled, colors = [], [], []
    for col, (name, color, _) in ARMS.items():
        p = oof[col].to_numpy(float)
        names.append(name)
        scaled.append(1 - np.mean((p - y) ** 2) / null)
        colors.append(color)
    pos = np.arange(len(names))[::-1]
    clipped = [max(s, -1.2) for s in scaled]
    b.barh(pos, clipped, color=colors, height=0.6)
    for p_, s, c in zip(pos, scaled, clipped):
        inside = c < -0.5
        b.text(c + (0.03 if c >= 0 else (0.05 if inside else -0.03)), p_, f"{s:.2f}" + (" (axis cut)" if s < -1.2 else ""),
               va="center", ha="left" if (c >= 0 or inside) else "right", fontsize=6.5, color="white" if inside else "black")
    b.axvline(0, color="#333333", lw=0.8)
    b.set_yticks(pos)
    b.set_yticklabels(names)
    b.set_xlim(-1.45, 0.55)
    b.set_xlabel("Scaled Brier score (1 − Brier / null Brier)")
    panel(b, "B", x=-0.95)
    save(fig, "Figure5_calibration.png")


def fig6_attribution() -> None:
    shap = pd.read_csv(P5 / "interpretability_shap_mean_abs.csv").sort_values("shap_mean_abs", ascending=False).head(12)
    counts = ml_list_counts().sort_values(ascending=False).head(12)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.8), gridspec_kw=dict(wspace=0.85))
    pos = np.arange(len(shap))[::-1]
    a.barh(pos, shap["shap_mean_abs"], color="#0072B5", height=0.65)
    a.set_yticks(pos)
    a.set_yticklabels([FEATURE_NAMES.get(f, f) for f in shap["feature"]])
    a.set_xlabel("Mean |SHAP value| (logit scale)")
    panel(a, "A")
    pos = np.arange(len(counts))[::-1]
    b.barh(pos, counts.values, color="#20854E", height=0.65)
    b.set_yticks(pos)
    b.set_yticklabels([FEATURE_NAMES.get(f, f) for f in counts.index])
    b.set_xlim(0, 21)
    b.set_xlabel("Top-20 lists containing the feature (of 21)")
    panel(b, "B")
    save(fig, "Figure6_attribution.png")


def fig7_wang(rows: list[dict]) -> None:
    def score(r):
        f = lambda c: int(float(r[c]))  # noqa: E731
        return (f("Diabetes") + 3 * f("Previous PCI") + f("Initial diagnosis-AMI") + f("CKD90") + f("3-vessel disease")
                + 2 * f("No.of stents per lesion") + f("PES") + 4 * f("No postdilation"))

    s = np.array([score(r) for r in rows])
    y = np.array([int(float(r["Stent thrombosis"])) for r in rows])
    cats = [(s <= 7), (s >= 8) & (s <= 9), (s >= 10)]
    assert [int(c.sum()) for c in cats] == [3135, 1577, 473] and [int(y[c].sum()) for c in cats] == [16, 35, 41]
    assert math.isclose(roc_auc_score(y, s), 0.8013, abs_tol=5e-4)

    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    values = np.arange(s.min(), s.max() + 1)
    for lo, hi, shade in ((values.min() - 0.5, 7.5, "#F4F7FA"), (7.5, 9.5, "#FFF3E0"), (9.5, values.max() + 0.5, "#FDE8E6")):
        ax.axvspan(lo, hi, color=shade, zorder=0)
    rates = []
    for v in values:
        n = int((s == v).sum())
        e = int(y[s == v].sum())
        rate = 100 * e / n if n else 0
        rates.append(rate)
        ax.bar(v, min(rate, 33), width=0.7, color="#0072B5" if n >= 20 else "#9DB9D3", zorder=2)
        label = f"{e}/{n}" if rate <= 33 else f"{e}/{n} ({rate:.0f}%)"
        ax.text(v + (0.0 if rate <= 33 else -0.55), min(rate, 33) + 0.6 if rate <= 33 else 27, label, ha="center", fontsize=6.2, rotation=90, va="bottom")
    ax.axhline(100 * PREVALENCE, color="#BC3C29", lw=0.9, ls="--", zorder=3)
    for (lo, hi), lab, m in zip(((2, 7), (8, 9), (10, 16)), ("Low (≤7)", "Intermediate (8–9)", "High (≥10)"), cats):
        ax.text((lo + hi) / 2, 39.5, f"{lab}\n{100 * y[m].mean():.1f}% ({int(y[m].sum())}/{int(m.sum())})", ha="center", va="top", fontsize=7)
    ax.set_xticks(values)
    ax.set_ylim(0, 40)
    ax.set_xlim(values.min() - 0.5, values.max() + 0.5)
    ax.set_xlabel("Wang integer score (frozen published weights)")
    ax.set_ylabel("Observed VLST (%)")
    save(fig, "Figure7_wang_score.png")


def figS1_leakage() -> None:
    df = pd.read_csv(P4 / "paper_table_s_tssi_leakage.csv").sort_values("with_pr_auc")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    pos = np.arange(len(df))
    ax.barh(pos + 0.19, df["with_pr_auc"], height=0.36, color="#BC3C29", label="With leakage")
    ax.barh(pos - 0.19, df["without_pr_auc"], height=0.36, color="#0072B5", label="Without leakage")
    for p_, w, wo in zip(pos, df["with_pr_auc"], df["without_pr_auc"]):
        ax.text(w + 0.01, p_ + 0.19, f"{w:.3f}", va="center", fontsize=6.5)
        ax.text(wo + 0.01, p_ - 0.19, f"{wo:.3f}", va="center", fontsize=6.5)
    ax.axvline(PREVALENCE, color="0.45", lw=0.8, ls=(0, (1, 2)))
    ax.set_yticks(pos)
    ax.set_yticklabels(df["model"])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Average precision on the 30% hold-out")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.0))
    save(fig, "FigureS1_leakage_contrast.png")


def main() -> None:
    style()
    rows = load_raw()
    assert len(rows) == 5185
    fig1_design()
    fig2_audit(rows)
    fig3_curves()
    fig4_control_checks()
    fig5_calibration()
    fig6_attribution()
    fig7_wang(rows)
    figS1_leakage()
    figS2_sequence_all_arms()
    print(f"Wrote 9 figures to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
