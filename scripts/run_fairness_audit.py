"""DermFair-Mondrian Benchmark & Fairness Audit Suite.

Compares Marginal Split-Conformal Prediction against Mondrian (Subgroup-Conditional)
Conformal Prediction and Subgroup Temperature Scaling across Fitzpatrick (I-VI) and
Monk Skin Tone (MST 1-10) strata.

Usage:
    python scripts/run_fairness_audit.py
    python scripts/run_fairness_audit.py --data-dir /path/to/csvs --dataset ddi --alpha 0.10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dermfair.datasets import load_benchmark
from dermfair.metrics import (
    DecisionCurveResult,
    compute_clinical_metrics,
    compute_decision_curve_analysis,
    compute_ece_and_reliability,
    evaluate_conformal_sets,
)
from dermfair.mondrian import MarginalConformalPredictor, MondrianConformalPredictor
from dermfair.recalibration import (
    GlobalTemperatureScaler,
    SubgroupTemperatureScaler,
    logits_to_probs,
)
from dermfair.schemas import AUTHOR, DEFAULT_SEED, DISCLAIMER, PARENT_DOI, ConformalMethod


def plot_marginal_vs_mondrian_coverage(
    fst_marg: Dict[str, Dict[str, float]],
    fst_mond: Dict[str, Dict[str, float]],
    mst_marg: Dict[str, Dict[str, float]],
    mst_mond: Dict[str, Dict[str, float]],
    target_cov: float,
    out_path: Path,
) -> None:
    """Plot Panel A (Fitzpatrick I-VI) and Panel B (Monk Skin Tone bands) coverage."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Fitzpatrick I-VI
    fst_order = ["FST I", "FST II", "FST III", "FST IV", "FST V", "FST VI"]
    x = np.arange(len(fst_order))
    w = 0.36
    m_vals = [fst_marg[k]["coverage"] for k in fst_order]
    mond_vals = [fst_mond[k]["coverage"] for k in fst_order]

    ax = axes[0]
    b1 = ax.bar(x - w / 2, m_vals, w, label="Marginal Conformal", color="#dc2626", alpha=0.85, edgecolor="#0f172a")
    b2 = ax.bar(x + w / 2, mond_vals, w, label="Mondrian Conformal (FST)", color="#059669", alpha=0.90, edgecolor="#0f172a")
    ax.axhline(target_cov, color="#0f172a", linestyle="--", linewidth=1.3, label=f"Target Coverage ({target_cov:.0%})")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(fst_order, fontsize=9.5)
    ax.set_ylim(0.65, 1.06)
    ax.set_ylabel("Empirical Coverage", fontsize=10)
    ax.set_title("A. Empirical Coverage by Fitzpatrick Phototype (I–VI)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", fontsize=8.5)

    # Panel B: Monk Skin Tone Bands
    mst_order = ["MST 1-3", "MST 4-6", "MST 7-10"]
    x2 = np.arange(len(mst_order))
    m2_vals = [mst_marg[k]["coverage"] for k in mst_order]
    mond2_vals = [mst_mond[k]["coverage"] for k in mst_order]
    m2_sz = [mst_marg[k]["avg_set_size"] for k in mst_order]
    mond2_sz = [mst_mond[k]["avg_set_size"] for k in mst_order]

    ax2 = axes[1]
    b3 = ax2.bar(x2 - w / 2, m2_vals, w, label="Marginal Conformal", color="#dc2626", alpha=0.85, edgecolor="#0f172a")
    b4 = ax2.bar(x2 + w / 2, mond2_vals, w, label="Mondrian Conformal (MST)", color="#0284c7", alpha=0.90, edgecolor="#0f172a")
    ax2.axhline(target_cov, color="#0f172a", linestyle="--", linewidth=1.3, label=f"Target Coverage ({target_cov:.0%})")
    for i, bar in enumerate(b3):
        h = bar.get_height()
        ax2.annotate(f"{h:.2f}\n(sz {m2_sz[i]:.2f})", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    for i, bar in enumerate(b4):
        h = bar.get_height()
        ax2.annotate(f"{h:.2f}\n(sz {mond2_sz[i]:.2f})", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(mst_order, fontsize=10)
    ax2.set_ylim(0.65, 1.09)
    ax2.set_ylabel("Empirical Coverage", fontsize=10)
    ax2.set_title("B. Empirical Coverage & Avg Set Size by Monk Skin Tone", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=8.5)

    fig.suptitle(
        "DermFair-Mondrian: Marginal Under-Coverage vs Mondrian Subgroup Coverage Guarantee",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(0.5, 0.01, DISCLAIMER, ha="center", fontsize=8, color="#475569", style="italic")
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_subgroup_calibration_curves(
    y_test: np.ndarray,
    fst_binary: np.ndarray,
    p_uncal: np.ndarray,
    p_global: np.ndarray,
    p_sub: np.ndarray,
    out_path: Path,
) -> None:
    """Plot reliability curves for FST I-III vs FST IV-VI across 3 calibration methods."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    methods = [
        ("Uncalibrated", p_uncal, "#dc2626", "D"),
        ("Global Temp Scaling", p_global, "#d97706", "^"),
        ("Subgroup Temp Scaling (MST)", p_sub, "#059669", "o"),
    ]
    for ax, slice_name in zip(axes, ("FST I-III", "FST IV-VI")):
        mask = fst_binary == slice_name
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.7, label="Perfect Calibration")
        for label, probs, color, marker in methods:
            rel = compute_ece_and_reliability(y_test[mask], probs[mask], n_bins=10)
            valid = rel.bin_counts > 0
            ax.plot(
                rel.bin_confidences[valid],
                rel.bin_accuracies[valid],
                marker=marker,
                linewidth=2.2 if "Subgroup" in label else 1.7,
                color=color,
                label=f"{label} (ECE={rel.ece:.3f})",
            )
        ax.set_title(f"Reliability Curve — {slice_name} (n={int(np.sum(mask))})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Mean Predicted Confidence", fontsize=10)
        ax.set_ylabel("Empirical Accuracy", fontsize=10)
        ax.set_xlim(0.30, 1.02)
        ax.set_ylim(0.30, 1.02)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        "DermFair-Mondrian: Subgroup Post-Hoc Recalibration (FST I–III vs FST IV–VI)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(0.5, 0.01, DISCLAIMER, ha="center", fontsize=8, color="#475569", style="italic")
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_abstention_vs_risk_tradeoff(
    marg_pred: MarginalConformalPredictor,
    mond_pred: MondrianConformalPredictor,
    p_uncal: np.ndarray,
    p_sub: np.ndarray,
    y_test: np.ndarray,
    mst_band: np.ndarray,
    out_path: Path,
) -> None:
    """Plot abstention rate vs High-Risk miss rate across target coverages 0.80..0.97."""
    alphas = np.array([0.20, 0.16, 0.12, 0.10, 0.08, 0.05, 0.03])
    dark_mask = mst_band == "MST 7-10"

    marg_abstain, marg_miss, mond_abstain, mond_miss = [], [], [], []
    marg_wg_gap, mond_wg_gap = [], []

    for a in alphas:
        m_sets, _ = marg_pred.predict_batch(p_uncal, alpha_override=float(a))
        mo_sets, _ = mond_pred.predict_batch(p_sub, mst_band, alpha_override=float(a))

        m_all, m_sub = evaluate_conformal_sets(m_sets, y_test, mst_band, target_coverage=1.0 - float(a))
        mo_all, mo_sub = evaluate_conformal_sets(mo_sets, y_test, mst_band, target_coverage=1.0 - float(a))

        marg_abstain.append(m_sub["MST 7-10"]["abstention_rate"])
        marg_miss.append(m_sub["MST 7-10"]["high_risk_miss_rate"])
        mond_abstain.append(mo_sub["MST 7-10"]["abstention_rate"])
        mond_miss.append(mo_sub["MST 7-10"]["high_risk_miss_rate"])
        marg_wg_gap.append(m_all["worst_group_coverage_gap"])
        mond_wg_gap.append(mo_all["worst_group_coverage_gap"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.1), dpi=300)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    ax.plot(marg_abstain, marg_miss, "o-", color="#dc2626", linewidth=2.0, label="Marginal Conformal (MST 7-10)")
    ax.plot(mond_abstain, mond_miss, "s-", color="#059669", linewidth=2.2, label="Mondrian Conformal (MST 7-10)")
    for i, a in enumerate(alphas):
        if a in (0.16, 0.10, 0.05):
            ax.annotate(f"1-α={1-a:.2f}", (mond_abstain[i], mond_miss[i]), xytext=(6, 4), textcoords="offset points", fontsize=8, color="#065f46")
    ax.set_title(f"A. Abstention vs High-Risk Miss Rate (MST 7–10, n={int(np.sum(dark_mask))})", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("Safe Abstention Rate (Clinician Review Triggered)", fontsize=10)
    ax.set_ylabel("High-Risk Miss Rate (Lower Better)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.5)

    ax2 = axes[1]
    cov_targets = 1.0 - alphas
    ax2.plot(cov_targets, marg_wg_gap, "o-", color="#dc2626", linewidth=2.0, label="Marginal Worst-Group Coverage Gap")
    ax2.plot(cov_targets, mond_wg_gap, "s-", color="#0284c7", linewidth=2.2, label="Mondrian Worst-Group Coverage Gap")
    ax2.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.0, alpha=0.6)
    ax2.set_title("B. Worst-Group Coverage Gap Across Target Coverages", fontsize=10.8, fontweight="bold")
    ax2.set_xlabel("Target Coverage (1 - α)", fontsize=10)
    ax2.set_ylabel("Worst-Group Under-Coverage Gap (Lower Better)", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("DermFair-Mondrian: Selective Abstention & Worst-Group Safety Trade-Off", fontsize=12.5, fontweight="bold", y=0.98)
    fig.text(0.5, 0.01, DISCLAIMER, ha="center", fontsize=8, color="#475569", style="italic")
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_decision_curve(
    dca_all: DecisionCurveResult,
    dca_dark: DecisionCurveResult,
    out_path: Path,
) -> None:
    """Plot Decision Curve Analysis (DCA) net benefit overall and on FST IV-VI."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.1), dpi=300)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0], dca_all, "A. Overall Cohort Decision Curve Analysis"),
        (axes[1], dca_dark, "B. Darker-Skin Subgroup (FST IV–VI) Decision Curve Analysis"),
    ]
    for ax, dca, title in panels:
        ax.plot(dca.thresholds, dca.nb_refer_none, "k:", linewidth=1.3, label="Refer None")
        ax.plot(dca.thresholds, dca.nb_refer_all, "--", color="#64748b", linewidth=1.4, label="Refer All")
        ax.plot(dca.thresholds, dca.nb_prob_only, "-", color="#d97706", linewidth=1.8, label="Uncalibrated Prob Threshold")
        ax.plot(dca.thresholds, dca.nb_marginal_conformal, "-", color="#dc2626", linewidth=1.9, label="Marginal Conformal Triage")
        ax.plot(dca.thresholds, dca.nb_mondrian_conformal, "-", color="#059669", linewidth=2.4, label="Mondrian Conformal Triage")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Clinical Referral Threshold Probability (pt)", fontsize=10)
        ax.set_ylabel("Net Clinical Benefit", fontsize=10)
        ax.set_ylim(-0.04, max(0.24, float(np.max(dca.nb_mondrian_conformal)) + 0.04))
        ax.set_xlim(float(dca.thresholds[0]), float(dca.thresholds[-1]))
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8.3)

    fig.suptitle(
        "DermFair-Mondrian: Decision Curve Analysis (Net Clinical Benefit vs Threshold Probability)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(0.5, 0.01, DISCLAIMER, ha="center", fontsize=8, color="#475569", style="italic")
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="DermFair-Mondrian Fairness & Conformal Audit")
    parser.add_argument("--data-dir", type=Path, default=None, help="Optional directory containing external benchmark CSVs")
    parser.add_argument("--dataset", type=str, default="synthetic", choices=["synthetic", "ddi", "fitzpatrick17k", "scin"])
    parser.add_argument("--alpha", type=float, default=0.10, help="Miscoverage level alpha (default 0.10 -> 90% coverage)")
    args = parser.parse_args()

    print("=" * 84)
    print("DermFair-Mondrian Fairness & Conformal Audit Suite")
    print(f"Author: {AUTHOR}")
    print(f"Extends: DermCase AI v0.1.0 (Zenodo DOI: {PARENT_DOI})")
    print(f"DISCLAIMER: {DISCLAIMER}")
    print("=" * 84)

    results_dir = REPO_ROOT / "results"
    assets_dir = REPO_ROOT / "docs" / "assets"
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    bench = load_benchmark(data_dir=args.data_dir, dataset_name=args.dataset, seed=DEFAULT_SEED)
    cal, test = bench.calibration, bench.test
    target_cov = 1.0 - args.alpha
    print(f"\n[1/4] Loaded: {bench.source_name} (cal={cal.n_samples}, test={test.n_samples}, target_cov={target_cov:.0%})")

    # Fit post-hoc recalibrators on calibration split
    p_cal_uncal = logits_to_probs(cal.logits, 1.0)
    p_test_uncal = logits_to_probs(test.logits, 1.0)

    global_scaler = GlobalTemperatureScaler().fit(cal.logits, cal.labels)
    p_cal_global = global_scaler.predict_proba(cal.logits)
    p_test_global = global_scaler.predict_proba(test.logits)

    sub_scaler = SubgroupTemperatureScaler(shrinkage_n=20.0).fit(cal.logits, cal.labels, cal.mst_band)
    p_cal_sub = sub_scaler.predict_proba(cal.logits, cal.mst_band)
    p_test_sub = sub_scaler.predict_proba(test.logits, test.mst_band)

    # Fit Marginal vs Mondrian conformal predictors
    marg = MarginalConformalPredictor(alpha=args.alpha)
    marg.calibrate(p_cal_uncal, cal.labels)

    marg_global = MarginalConformalPredictor(alpha=args.alpha)
    marg_global.calibrate(p_cal_global, cal.labels)

    mond_fst_bin = MondrianConformalPredictor(ConformalMethod.MONDRIAN_FST_BINARY, alpha=args.alpha)
    mond_fst_bin.calibrate(p_cal_sub, cal.labels, cal.fst_binary)

    mond_fst_fine = MondrianConformalPredictor(ConformalMethod.MONDRIAN_FST_FINE, alpha=args.alpha)
    mond_fst_fine.calibrate(p_cal_sub, cal.labels, cal.fst_fine)

    mond_mst = MondrianConformalPredictor(ConformalMethod.MONDRIAN_MST, alpha=args.alpha)
    mond_mst.calibrate(p_cal_sub, cal.labels, cal.mst_band)

    print("[2/4] Evaluating Marginal vs Mondrian strategies on held-out test split...")
    sets_marg_uncal, lat_marg = marg.predict_batch(p_test_uncal)
    sets_marg_glob, lat_mglob = marg_global.predict_batch(p_test_global)
    sets_mond_fst_bin, lat_mfbin = mond_fst_bin.predict_batch(p_test_sub, test.fst_binary)
    sets_mond_fst_fine, lat_mffine = mond_fst_fine.predict_batch(p_test_sub, test.fst_fine)
    sets_mond_mst, lat_mmst = mond_mst.predict_batch(p_test_sub, test.mst_band)

    # Summary comparison across methods (evaluated on MST bands for worst-group audit)
    configs = [
        ("Marginal (Uncalibrated)", p_test_uncal, sets_marg_uncal, lat_marg, 1),
        ("Marginal (Global Temp)", p_test_global, sets_marg_glob, lat_mglob, global_scaler.parameter_count + 1),
        ("Mondrian (FST I-III / IV-VI)", p_test_sub, sets_mond_fst_bin, lat_mfbin, sub_scaler.parameter_count + 2),
        ("Mondrian (FST I-VI)", p_test_sub, sets_mond_fst_fine, lat_mffine, sub_scaler.parameter_count + 6),
        ("Mondrian (MST 1-3 / 4-6 / 7-10)", p_test_sub, sets_mond_mst, lat_mmst, sub_scaler.parameter_count + 3),
    ]

    summary_rows: List[Dict[str, object]] = []
    for name, probs, sets, lat_ms, n_params in configs:
        cm = compute_clinical_metrics(test.labels, probs)
        ov_mst, sub_mst = evaluate_conformal_sets(sets, test.labels, test.mst_band, target_coverage=target_cov)
        _, sub_fst = evaluate_conformal_sets(sets, test.labels, test.fst_binary, target_coverage=target_cov)
        summary_rows.append(
            {
                "Method": name,
                "High_Risk_AUROC": cm["high_risk_auroc"],
                "High_Risk_AUPRC": cm["high_risk_auprc"],
                "Sens_at_90_Spec": cm["sens_at_90_spec"],
                "Sens_at_95_Spec": cm["sens_at_95_spec"],
                "ECE": cm["ece"],
                "Brier_Score": cm["brier_score"],
                "Marginal_Coverage": ov_mst["marginal_coverage"],
                "FST_I_III_Coverage": sub_fst["FST I-III"]["coverage"],
                "FST_IV_VI_Coverage": sub_fst["FST IV-VI"]["coverage"],
                "MST_7_10_Coverage": sub_mst["MST 7-10"]["coverage"],
                "Worst_Group_Gap": ov_mst["worst_group_coverage_gap"],
                "Avg_Set_Size": ov_mst["avg_set_size"],
                "Abstention_Rate": ov_mst["abstention_rate"],
                "MST_7_10_HR_Miss": sub_mst["MST 7-10"]["high_risk_miss_rate"],
                "Latency_ms": round(lat_ms, 4),
                "Cal_Params": n_params,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(results_dir / "fairness_summary.csv", index=False)

    # Detailed subgroup breakdown CSV (FST I-III vs IV-VI and MST bands)
    _, fst_fine_marg = evaluate_conformal_sets(sets_marg_uncal, test.labels, test.fst_fine, target_coverage=target_cov)
    _, fst_fine_mond = evaluate_conformal_sets(sets_mond_fst_fine, test.labels, test.fst_fine, target_coverage=target_cov)
    _, mst_marg = evaluate_conformal_sets(sets_marg_uncal, test.labels, test.mst_band, target_coverage=target_cov)
    _, mst_mond = evaluate_conformal_sets(sets_mond_mst, test.labels, test.mst_band, target_coverage=target_cov)

    sub_rows = []
    for scale_label, d_marg, d_mond in [
        ("Fitzpatrick", fst_fine_marg, fst_fine_mond),
        ("Monk_Skin_Tone", mst_marg, mst_mond),
    ]:
        for grp in d_marg:
            sub_rows.append(
                {
                    "Scale": scale_label,
                    "Stratum": grp,
                    "N": int(d_marg[grp]["n"]),
                    "Marginal_Coverage": d_marg[grp]["coverage"],
                    "Mondrian_Coverage": d_mond[grp]["coverage"],
                    "Marginal_Set_Size": d_marg[grp]["avg_set_size"],
                    "Mondrian_Set_Size": d_mond[grp]["avg_set_size"],
                    "Marginal_HR_Miss": d_marg[grp]["high_risk_miss_rate"],
                    "Mondrian_HR_Miss": d_mond[grp]["high_risk_miss_rate"],
                }
            )
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(results_dir / "subgroup_breakdown.csv", index=False)

    # Decision Curve Analysis (overall and FST IV-VI)
    dca_all = compute_decision_curve_analysis(
        test.labels, p_test_uncal, p_test_sub, sets_marg_uncal, sets_mond_mst
    )
    dark_mask = test.fst_binary == "FST IV-VI"
    dca_dark = compute_decision_curve_analysis(
        test.labels[dark_mask],
        p_test_uncal[dark_mask],
        p_test_sub[dark_mask],
        [sets_marg_uncal[i] for i in range(len(test.labels)) if dark_mask[i]],
        [sets_mond_mst[i] for i in range(len(test.labels)) if dark_mask[i]],
    )

    print("[3/4] Generating 4 high-DPI (300 DPI) figures in docs/assets/...")
    plot_marginal_vs_mondrian_coverage(
        fst_fine_marg, fst_fine_mond, mst_marg, mst_mond, target_cov,
        assets_dir / "marginal_vs_mondrian_coverage.png",
    )
    plot_subgroup_calibration_curves(
        test.labels, test.fst_binary, p_test_uncal, p_test_global, p_test_sub,
        assets_dir / "subgroup_calibration_curves.png",
    )
    plot_abstention_vs_risk_tradeoff(
        marg, mond_mst, p_test_uncal, p_test_sub, test.labels, test.mst_band,
        assets_dir / "abstention_vs_risk_tradeoff.png",
    )
    plot_decision_curve(
        dca_all, dca_dark, assets_dir / "decision_curve_net_benefit.png"
    )

    print("\n[4/4] Fairness Audit Summary:")
    print(summary_df.to_string(index=False))
    print("\nSubgroup Breakdown (Marginal vs Mondrian):")
    print(sub_df.to_string(index=False))
    print(f"\nGlobal T={global_scaler.temperature:.3f} | Subgroup T={ {k: round(v, 3) for k, v in sub_scaler.group_temperatures.items()} }")


if __name__ == "__main__":
    main()
