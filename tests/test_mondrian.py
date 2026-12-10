"""Unit tests for Marginal vs Mondrian conformal prediction and subgroup recalibration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dermfair.datasets import generate_synthetic_fairness_benchmark
from dermfair.metrics import compute_ece_and_reliability, evaluate_conformal_sets
from dermfair.mondrian import MarginalConformalPredictor, MondrianConformalPredictor
from dermfair.recalibration import (
    GlobalTemperatureScaler,
    SubgroupTemperatureScaler,
    logits_to_probs,
)
from dermfair.schemas import ConformalMethod, MonkSkinTone, VignetteCase

VIGNETTES_PATH = Path(__file__).resolve().parent / "clinical_vignettes.json"


def test_mondrian_eliminates_dark_skin_undercoverage() -> None:
    """Mondrian conformal prediction must reduce worst-group coverage gap vs Marginal."""
    bench = generate_synthetic_fairness_benchmark(n_samples=1200, seed=42)
    cal, test = bench.calibration, bench.test

    p_cal_uncal = logits_to_probs(cal.logits, 1.0)
    p_test_uncal = logits_to_probs(test.logits, 1.0)

    sub_scaler = SubgroupTemperatureScaler().fit(cal.logits, cal.labels, cal.mst_band)
    p_cal_sub = sub_scaler.predict_proba(cal.logits, cal.mst_band)
    p_test_sub = sub_scaler.predict_proba(test.logits, test.mst_band)

    marg = MarginalConformalPredictor(alpha=0.10)
    marg.calibrate(p_cal_uncal, cal.labels)
    marg_sets, _ = marg.predict_batch(p_test_uncal)

    mond = MondrianConformalPredictor(ConformalMethod.MONDRIAN_MST, alpha=0.10)
    mond.calibrate(p_cal_sub, cal.labels, cal.mst_band)
    mond_sets, _ = mond.predict_batch(p_test_sub, test.mst_band)

    marg_ov, marg_sub = evaluate_conformal_sets(marg_sets, test.labels, test.mst_band, target_coverage=0.90)
    mond_ov, mond_sub = evaluate_conformal_sets(mond_sets, test.labels, test.mst_band, target_coverage=0.90)

    # Mondrian must improve MST 7-10 coverage and reduce worst-group gap
    assert mond_sub["MST 7-10"]["coverage"] > marg_sub["MST 7-10"]["coverage"]
    assert mond_ov["worst_group_coverage_gap"] <= marg_ov["worst_group_coverage_gap"]
    assert mond_sub["MST 7-10"]["coverage"] >= 0.86


def test_subgroup_temperature_reduces_fst_iv_vi_ece() -> None:
    """Per-subgroup temperature scaling must improve FST IV-VI calibration vs uncalibrated."""
    bench = generate_synthetic_fairness_benchmark(n_samples=1200, seed=42)
    cal, test = bench.calibration, bench.test
    dark = test.fst_binary == "FST IV-VI"

    p_uncal = logits_to_probs(test.logits, 1.0)
    glob = GlobalTemperatureScaler().fit(cal.logits, cal.labels)
    sub = SubgroupTemperatureScaler().fit(cal.logits, cal.labels, cal.mst_band)

    p_glob = glob.predict_proba(test.logits)
    p_sub = sub.predict_proba(test.logits, test.mst_band)

    ece_uncal = compute_ece_and_reliability(test.labels[dark], p_uncal[dark]).ece
    ece_sub = compute_ece_and_reliability(test.labels[dark], p_sub[dark]).ece

    assert ece_sub < ece_uncal
    assert sub.group_temperatures["MST 7-10"] > sub.group_temperatures["MST 1-3"]
    assert glob.parameter_count == 1
    assert sub.parameter_count >= 4


def test_clinician_authored_vignettes_safety_behavior() -> None:
    """Clinician-authored dark-skin high-risk vignettes trigger safe abstention under Mondrian."""
    raw = json.loads(VIGNETTES_PATH.read_text(encoding="utf-8"))
    vignettes = [VignetteCase(**item) for item in raw]
    assert len(vignettes) >= 6

    bench = generate_synthetic_fairness_benchmark(n_samples=1200, seed=42)
    cal = bench.calibration
    sub_scaler = SubgroupTemperatureScaler().fit(cal.logits, cal.labels, cal.mst_band)
    p_cal_sub = sub_scaler.predict_proba(cal.logits, cal.mst_band)

    mond = MondrianConformalPredictor(ConformalMethod.MONDRIAN_MST, alpha=0.10)
    mond.calibrate(p_cal_sub, cal.labels, cal.mst_band)

    # VIG-01: Subungual acral lentiginous melanoma in FST VI / MST 9 must include High-Risk & abstain
    v1 = next(v for v in vignettes if v.vignette_id == "VIG-01")
    band1 = MonkSkinTone(v1.monk_skin_tone).band
    p1 = sub_scaler.predict_proba(np.array([v1.raw_logits]), np.array([band1]))[0]
    out1 = mond.predict_single(p1, group=band1)
    assert "High-Risk" in out1.prediction_set
    assert out1.abstention_required is True

    # VIG-05: Confident benign seborrhoeic keratosis mimic in FST II stays singleton Benign
    v5 = next(v for v in vignettes if v.vignette_id == "VIG-05")
    band5 = MonkSkinTone(v5.monk_skin_tone).band
    p5 = sub_scaler.predict_proba(np.array([v5.raw_logits]), np.array([band5]))[0]
    out5 = mond.predict_single(p5, group=band5)
    assert out5.prediction_set == ["Benign"]
    assert out5.abstention_required is False


def test_invalid_alpha_raises() -> None:
    with pytest.raises(ValueError):
        MarginalConformalPredictor(alpha=0.0)
    with pytest.raises(ValueError):
        MondrianConformalPredictor(alpha=1.0)
