"""Marginal vs Mondrian (Subgroup-Conditional) Split-Conformal Prediction.

Standard (marginal) split-conformal prediction guarantees P(Y in C(X)) >= 1 - alpha
on average across the population, which can mask severe under-coverage on darker
skin phototypes (Fitzpatrick V-VI / Monk Skin Tone 7-10).

Mondrian conformal prediction calibrates a finite-sample quantile q_hat[g] within
each skin-tone stratum g, guaranteeing P(Y in C(X) | G = g) >= 1 - alpha for every
stratum and automatically triggering safe abstention ('Clinician Review Required')
where subgroup uncertainty is higher.
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np

from dermfair.schemas import ConformalMethod, ConformalOutput, TriageClass


def lac_nonconformity_scores(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compute LAC nonconformity score s_i = 1 - p(y_i | x_i)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    return 1.0 - p[np.arange(len(y)), y]


def finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute exact split-conformal quantile at level ceil((n + 1)(1 - alpha)) / n."""
    n = len(scores)
    if n == 0:
        return 1.0
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(scores, level, method="higher"))


class MarginalConformalPredictor:
    """Unstratified (marginal) split-conformal LAC classifier."""

    def __init__(self, alpha: float = 0.10) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = alpha
        self._cal_scores: np.ndarray = np.array([], dtype=np.float64)
        self.q_hat: float = 1.0
        self._calibrated: bool = False

    def calibrate(self, cal_probs: np.ndarray, cal_labels: np.ndarray) -> float:
        self._cal_scores = lac_nonconformity_scores(cal_probs, cal_labels)
        self.q_hat = finite_sample_quantile(self._cal_scores, self.alpha)
        self._calibrated = True
        return self.q_hat

    def quantile(self, alpha: float | None = None) -> float:
        if not self._calibrated:
            raise RuntimeError("MarginalConformalPredictor must be calibrated first.")
        a = self.alpha if alpha is None else alpha
        return finite_sample_quantile(self._cal_scores, a)

    def predict_single(
        self,
        probs: np.ndarray,
        stratum: str = "Global",
        alpha_override: float | None = None,
    ) -> ConformalOutput:
        a = self.alpha if alpha_override is None else alpha_override
        q = self.quantile(a)
        return _build_conformal_output(
            probs=probs,
            q_hat=q,
            alpha=a,
            method=ConformalMethod.MARGINAL,
            stratum=stratum,
        )

    def predict_batch(
        self,
        probs: np.ndarray,
        alpha_override: float | None = None,
    ) -> Tuple[List[List[int]], float]:
        """Return (list of class-index prediction sets, mean_latency_ms)."""
        t0 = time.perf_counter()
        a = self.alpha if alpha_override is None else alpha_override
        q = self.quantile(a)
        sets = _batch_sets_from_thresholds(probs, np.full(len(probs), q, dtype=np.float64))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return sets, elapsed_ms / max(1, len(probs))


class MondrianConformalPredictor:
    """Subgroup-conditional Mondrian split-conformal LAC classifier."""

    def __init__(
        self,
        method: ConformalMethod = ConformalMethod.MONDRIAN_MST,
        alpha: float = 0.10,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.method = method
        self.alpha = alpha
        self._global_scores: np.ndarray = np.array([], dtype=np.float64)
        self._group_scores: Dict[str, np.ndarray] = {}
        self.group_quantiles: Dict[str, float] = {}
        self._calibrated: bool = False

    def calibrate(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        cal_groups: np.ndarray,
    ) -> Dict[str, float]:
        all_scores = lac_nonconformity_scores(cal_probs, cal_labels)
        self._global_scores = all_scores
        self._group_scores = {}
        self.group_quantiles = {}

        unique_groups = sorted({str(g) for g in cal_groups})
        for g in unique_groups:
            mask = np.array([str(v) == g for v in cal_groups], dtype=bool)
            g_scores = all_scores[mask]
            self._group_scores[g] = g_scores
            self.group_quantiles[g] = finite_sample_quantile(g_scores, self.alpha)

        self._calibrated = True
        return dict(self.group_quantiles)

    def quantile_for_group(self, group: str, alpha: float | None = None) -> float:
        if not self._calibrated:
            raise RuntimeError("MondrianConformalPredictor must be calibrated first.")
        a = self.alpha if alpha is None else alpha
        scores = self._group_scores.get(str(group), self._global_scores)
        return finite_sample_quantile(scores, a)

    def predict_single(
        self,
        probs: np.ndarray,
        group: str,
        alpha_override: float | None = None,
    ) -> ConformalOutput:
        a = self.alpha if alpha_override is None else alpha_override
        q = self.quantile_for_group(group, a)
        return _build_conformal_output(
            probs=probs,
            q_hat=q,
            alpha=a,
            method=self.method,
            stratum=str(group),
        )

    def predict_batch(
        self,
        probs: np.ndarray,
        groups: np.ndarray,
        alpha_override: float | None = None,
    ) -> Tuple[List[List[int]], float]:
        t0 = time.perf_counter()
        a = self.alpha if alpha_override is None else alpha_override
        q_arr = np.array(
            [self.quantile_for_group(str(g), a) for g in groups], dtype=np.float64
        )
        sets = _batch_sets_from_thresholds(probs, q_arr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return sets, elapsed_ms / max(1, len(probs))


def _batch_sets_from_thresholds(
    probs: np.ndarray, q_thresholds: np.ndarray
) -> List[List[int]]:
    p = np.asarray(probs, dtype=np.float64)
    p = p / np.sum(p, axis=1, keepdims=True)
    sets: List[List[int]] = []
    for i in range(len(p)):
        q = float(q_thresholds[i])
        included = [c for c in range(p.shape[1]) if (1.0 - float(p[i, c])) <= q]
        if not included:
            included = [int(np.argmax(p[i]))]
        sets.append(included)
    return sets


def _build_conformal_output(
    probs: np.ndarray,
    q_hat: float,
    alpha: float,
    method: ConformalMethod,
    stratum: str,
) -> ConformalOutput:
    p = np.asarray(probs, dtype=np.float64)
    p = p / np.sum(p)
    classes = TriageClass.ordered()
    included = [c for c in range(len(classes)) if (1.0 - float(p[c])) <= q_hat]
    if not included:
        included = [int(np.argmax(p))]

    pred_set = [classes[idx].value for idx in included]
    abstain = len(pred_set) != 1
    reason = (
        f"Clinician Review Required ({method.value}, stratum '{stratum}'): "
        f"prediction set {{{', '.join(pred_set)}}} at {1.0 - alpha:.0%} coverage."
        if abstain
        else f"Singleton set {{{pred_set[0]}}} ({method.value}, stratum '{stratum}') "
        f"at {1.0 - alpha:.0%} coverage."
    )
    return ConformalOutput(
        method=method,
        stratum=stratum,
        alpha=round(alpha, 4),
        target_coverage=round(1.0 - alpha, 4),
        q_hat=round(q_hat, 4),
        prediction_set=pred_set,
        set_size=len(pred_set),
        abstention_required=abstain,
        abstention_reason=reason,
        probs={cls.value: round(float(p[cls.index]), 4) for cls in classes},
    )
