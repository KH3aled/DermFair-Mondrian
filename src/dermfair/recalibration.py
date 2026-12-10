"""Post-hoc probability recalibration: Uncalibrated, Global Temp, and Subgroup Temp Scaling."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax


def logits_to_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Apply scalar temperature scaling and softmax to raw logits (N, C)."""
    return softmax(np.asarray(logits, dtype=np.float64) / float(temperature), axis=1)


def _fit_single_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.int64)
    z = np.asarray(logits, dtype=np.float64)

    def nll(temp: float) -> float:
        p = np.clip(softmax(z / temp, axis=1), 1e-12, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(y)), y])))

    res = minimize_scalar(nll, bounds=(0.35, 5.0), method="bounded")
    return float(res.x) if res.success else 1.0


class GlobalTemperatureScaler:
    """Single global temperature scaler fitted by NLL minimization."""

    def __init__(self) -> None:
        self.temperature: float = 1.0
        self._fitted: bool = False

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "GlobalTemperatureScaler":
        self.temperature = _fit_single_temperature(logits, labels)
        self._fitted = True
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("GlobalTemperatureScaler must be fitted before prediction.")
        return logits_to_probs(logits, self.temperature)

    @property
    def parameter_count(self) -> int:
        return 1


class SubgroupTemperatureScaler:
    """Per-subgroup temperature scaling with empirical-Bayes shrinkage toward global T."""

    def __init__(self, shrinkage_n: float = 20.0) -> None:
        self.shrinkage_n = shrinkage_n
        self.global_temperature: float = 1.0
        self.group_temperatures: Dict[str, float] = {}
        self._fitted: bool = False

    def fit(
        self,
        logits: np.ndarray,
        labels: np.ndarray,
        groups: np.ndarray,
    ) -> "SubgroupTemperatureScaler":
        self.global_temperature = _fit_single_temperature(logits, labels)
        self.group_temperatures = {}

        unique_groups = sorted({str(g) for g in groups})
        for g in unique_groups:
            mask = np.array([str(v) == g for v in groups], dtype=bool)
            n_g = int(np.sum(mask))
            if n_g < 10:
                self.group_temperatures[g] = self.global_temperature
            else:
                t_raw = _fit_single_temperature(logits[mask], labels[mask])
                # Empirical-Bayes shrinkage stabilizes small strata
                w = n_g / (n_g + self.shrinkage_n)
                self.group_temperatures[g] = float(w * t_raw + (1.0 - w) * self.global_temperature)
        self._fitted = True
        return self

    def predict_proba(self, logits: np.ndarray, groups: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("SubgroupTemperatureScaler must be fitted before prediction.")
        z = np.asarray(logits, dtype=np.float64)
        out = np.empty_like(z, dtype=np.float64)
        for i in range(len(z)):
            g = str(groups[i])
            t = self.group_temperatures.get(g, self.global_temperature)
            out[i] = softmax(z[i] / t)
        return out

    @property
    def parameter_count(self) -> int:
        return 1 + len(self.group_temperatures)
