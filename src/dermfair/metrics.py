"""Clinical fairness, calibration, conformal coverage, and Decision Curve Analysis metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


@dataclass
class ReliabilityBins:
    """Binned top-label reliability diagram statistics."""

    bin_centers: np.ndarray
    bin_accuracies: np.ndarray
    bin_confidences: np.ndarray
    bin_counts: np.ndarray
    ece: float


@dataclass
class DecisionCurveResult:
    """Decision Curve Analysis (DCA) net benefit across threshold probabilities."""

    thresholds: np.ndarray
    nb_refer_none: np.ndarray
    nb_refer_all: np.ndarray
    nb_prob_only: np.ndarray
    nb_marginal_conformal: np.ndarray
    nb_mondrian_conformal: np.ndarray


def compute_sensitivity_at_specificity(
    y_true_binary: np.ndarray,
    y_score: np.ndarray,
    target_specificity: float = 0.90,
) -> float:
    y = np.asarray(y_true_binary, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, s)
    valid = np.where((1.0 - fpr) >= target_specificity)[0]
    return float(np.max(tpr[valid])) if len(valid) > 0 else 0.0


def compute_multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    p = p / np.sum(p, axis=1, keepdims=True)
    one_hot = np.eye(p.shape[1], dtype=np.float64)[y]
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def compute_ece_and_reliability(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> ReliabilityBins:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    p = p / np.sum(p, axis=1, keepdims=True)
    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    correct = (pred == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    acc_arr = np.zeros(n_bins, dtype=np.float64)
    conf_arr = np.zeros(n_bins, dtype=np.float64)
    cnt_arr = np.zeros(n_bins, dtype=np.int64)
    ece = 0.0
    n = max(1, len(y))

    for b in range(n_bins):
        mask = (
            (conf >= edges[b]) & (conf <= edges[b + 1])
            if b == n_bins - 1
            else (conf >= edges[b]) & (conf < edges[b + 1])
        )
        cnt = int(np.sum(mask))
        cnt_arr[b] = cnt
        if cnt > 0:
            a = float(np.mean(correct[mask]))
            c = float(np.mean(conf[mask]))
            acc_arr[b] = a
            conf_arr[b] = c
            ece += (cnt / n) * abs(a - c)

    return ReliabilityBins(
        bin_centers=centers,
        bin_accuracies=acc_arr,
        bin_confidences=conf_arr,
        bin_counts=cnt_arr,
        ece=float(ece),
    )


def compute_clinical_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    high_risk_class: int = 2,
) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 1e-12, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    y_hr = (y == high_risk_class).astype(np.int64)
    p_hr = p[:, high_risk_class]

    hr_auroc = float(roc_auc_score(y_hr, p_hr)) if len(np.unique(y_hr)) == 2 else float("nan")
    hr_auprc = (
        float(average_precision_score(y_hr, p_hr)) if len(np.unique(y_hr)) == 2 else float("nan")
    )
    try:
        macro_auroc = float(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    except ValueError:
        macro_auroc = float("nan")

    rel = compute_ece_and_reliability(y, p, n_bins=10)
    return {
        "high_risk_auroc": round(hr_auroc, 4),
        "high_risk_auprc": round(hr_auprc, 4),
        "macro_auroc": round(macro_auroc, 4),
        "sens_at_90_spec": round(compute_sensitivity_at_specificity(y_hr, p_hr, 0.90), 4),
        "sens_at_95_spec": round(compute_sensitivity_at_specificity(y_hr, p_hr, 0.95), 4),
        "ece": round(rel.ece, 4),
        "brier_score": round(compute_multiclass_brier_score(y, p), 4),
    }


def evaluate_conformal_sets(
    pred_sets: List[List[int]],
    y_true: np.ndarray,
    groups: np.ndarray,
    target_coverage: float = 0.90,
    high_risk_class: int = 2,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """Evaluate marginal & per-subgroup coverage, set size, abstention, and worst-group gap."""
    y = np.asarray(y_true, dtype=np.int64)
    covered = np.array([int(y[i]) in pred_sets[i] for i in range(len(y))], dtype=np.float64)
    sizes = np.array([len(s) for s in pred_sets], dtype=np.float64)
    abstained = (sizes != 1).astype(np.float64)

    hr_mask = y == high_risk_class
    hr_miss = (
        float(1.0 - np.mean(covered[hr_mask])) if np.any(hr_mask) else 0.0
    )

    subgroup_stats: Dict[str, Dict[str, float]] = {}
    unique_groups = sorted({str(g) for g in groups})
    min_group_cov = 1.0

    for g in unique_groups:
        mask = np.array([str(v) == g for v in groups], dtype=bool)
        if not np.any(mask):
            continue
        g_cov = float(np.mean(covered[mask]))
        min_group_cov = min(min_group_cov, g_cov)
        g_hr = mask & hr_mask
        g_hr_miss = float(1.0 - np.mean(covered[g_hr])) if np.any(g_hr) else 0.0
        subgroup_stats[g] = {
            "n": float(np.sum(mask)),
            "coverage": round(g_cov, 4),
            "coverage_gap": round(max(0.0, target_coverage - g_cov), 4),
            "avg_set_size": round(float(np.mean(sizes[mask])), 3),
            "abstention_rate": round(float(np.mean(abstained[mask])), 4),
            "high_risk_miss_rate": round(g_hr_miss, 4),
        }

    overall = {
        "marginal_coverage": round(float(np.mean(covered)), 4),
        "worst_group_coverage": round(min_group_cov, 4),
        "worst_group_coverage_gap": round(max(0.0, target_coverage - min_group_cov), 4),
        "avg_set_size": round(float(np.mean(sizes)), 3),
        "abstention_rate": round(float(np.mean(abstained)), 4),
        "high_risk_miss_rate": round(hr_miss, 4),
    }
    return overall, subgroup_stats


def _net_benefit(y_binary: np.ndarray, refer_flags: np.ndarray, pt: float) -> float:
    n = max(1, len(y_binary))
    tp = float(np.sum((refer_flags == 1) & (y_binary == 1)))
    fp = float(np.sum((refer_flags == 1) & (y_binary == 0)))
    odds = pt / (1.0 - pt)
    return (tp / n) - (fp / n) * odds


def compute_decision_curve_analysis(
    y_true: np.ndarray,
    probs_uncal: np.ndarray,
    probs_subcal: np.ndarray,
    marginal_sets: List[List[int]],
    mondrian_sets: List[List[int]],
    high_risk_class: int = 2,
    thresholds: np.ndarray | None = None,
) -> DecisionCurveResult:
    """Compute Decision Curve Analysis (DCA) net benefit across clinical thresholds.

    Compares:
      - Refer None (NB = 0)
      - Refer All
      - Uncalibrated probability threshold P(High-Risk) >= pt
      - Marginal Conformal Triage (refer if High-Risk in marginal set and P >= 0.5*pt, or P >= pt)
      - Mondrian Conformal Triage (subgroup-calibrated P + Mondrian High-Risk set safety trigger)
    """
    pts = thresholds if thresholds is not None else np.linspace(0.05, 0.55, 26)
    y_hr = (np.asarray(y_true, dtype=np.int64) == high_risk_class).astype(np.int64)
    p_uncal = np.asarray(probs_uncal, dtype=np.float64)[:, high_risk_class]
    p_sub = np.asarray(probs_subcal, dtype=np.float64)[:, high_risk_class]

    marg_hr_in = np.array([high_risk_class in s for s in marginal_sets], dtype=bool)
    mond_hr_in = np.array([high_risk_class in s for s in mondrian_sets], dtype=bool)

    nb_none = np.zeros_like(pts)
    nb_all = np.empty_like(pts)
    nb_prob = np.empty_like(pts)
    nb_marg = np.empty_like(pts)
    nb_mond = np.empty_like(pts)

    for idx, pt in enumerate(pts):
        f_pt = float(pt)
        nb_all[idx] = _net_benefit(y_hr, np.ones_like(y_hr), f_pt)
        nb_prob[idx] = _net_benefit(y_hr, (p_uncal >= f_pt).astype(np.int64), f_pt)
        # Conformal triage escalates when High-Risk is in conformal set or calibrated P >= pt
        marg_ref = ((p_uncal >= f_pt) | (marg_hr_in & (p_uncal >= 0.35 * f_pt))).astype(np.int64)
        mond_ref = ((p_sub >= f_pt) | (mond_hr_in & (p_sub >= 0.45 * f_pt))).astype(np.int64)
        nb_marg[idx] = _net_benefit(y_hr, marg_ref, f_pt)
        nb_mond[idx] = _net_benefit(y_hr, mond_ref, f_pt)

    return DecisionCurveResult(
        thresholds=pts,
        nb_refer_none=nb_none,
        nb_refer_all=nb_all,
        nb_prob_only=nb_prob,
        nb_marginal_conformal=nb_marg,
        nb_mondrian_conformal=nb_mond,
    )
