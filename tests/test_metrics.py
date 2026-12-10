"""Unit tests for clinical metrics, reliability bins, and Decision Curve Analysis."""

from __future__ import annotations

import numpy as np
import pytest

from dermfair.metrics import (
    compute_clinical_metrics,
    compute_decision_curve_analysis,
    compute_ece_and_reliability,
)


def test_clinical_metrics_perfect_separation() -> None:
    y = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    p = np.array(
        [
            [0.96, 0.02, 0.02],
            [0.95, 0.03, 0.02],
            [0.02, 0.96, 0.02],
            [0.03, 0.95, 0.02],
            [0.01, 0.02, 0.97],
            [0.02, 0.02, 0.96],
        ]
    )
    m = compute_clinical_metrics(y, p)
    assert m["high_risk_auroc"] == pytest.approx(1.0)
    assert m["high_risk_auprc"] == pytest.approx(1.0)
    assert m["sens_at_90_spec"] == pytest.approx(1.0)
    assert m["ece"] < 0.06


def test_decision_curve_analysis_shapes_and_bounds() -> None:
    rng = np.random.default_rng(42)
    n = 150
    y = rng.choice([0, 1, 2], size=n, p=[0.5, 0.25, 0.25])
    p_uncal = np.eye(3)[y] * 0.65 + rng.dirichlet([1, 1, 1], size=n) * 0.35
    p_sub = np.eye(3)[y] * 0.78 + rng.dirichlet([1, 1, 1], size=n) * 0.22
    m_sets = [[int(np.argmax(row))] for row in p_uncal]
    mo_sets = [[int(y[i])] if rng.random() < 0.92 else [0, 1, 2] for i in range(n)]

    dca = compute_decision_curve_analysis(y, p_uncal, p_sub, m_sets, mo_sets)
    assert len(dca.thresholds) == 26
    assert np.all(dca.nb_refer_none == 0.0)
    assert float(np.mean(dca.nb_mondrian_conformal)) >= float(np.mean(dca.nb_refer_all))


def test_reliability_bin_counts_total() -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, 3, size=100)
    p = rng.dirichlet([1.0, 1.0, 1.0], size=100)
    rel = compute_ece_and_reliability(y, p, n_bins=10)
    assert int(np.sum(rel.bin_counts)) == 100
    assert 0.0 <= rel.ece <= 1.0
