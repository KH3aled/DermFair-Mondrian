"""Unit tests for synthetic multi-phototype benchmark and public dataset schema loaders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dermfair.datasets import (
    generate_synthetic_fairness_benchmark,
    load_benchmark,
    load_ddi_csv,
    load_fitzpatrick17k_csv,
    load_scin_csv,
)


def test_synthetic_benchmark_seed_42_reproducibility() -> None:
    b1 = generate_synthetic_fairness_benchmark(n_samples=300, seed=42)
    b2 = generate_synthetic_fairness_benchmark(n_samples=300, seed=42)
    assert np.array_equal(b1.test.logits, b2.test.logits)
    assert np.array_equal(b1.test.labels, b2.test.labels)
    assert np.array_equal(b1.test.fitzpatrick, b2.test.fitzpatrick)
    assert np.array_equal(b1.test.monk_skin_tone, b2.test.monk_skin_tone)


def test_synthetic_covers_all_fst_and_mst_strata() -> None:
    b = generate_synthetic_fairness_benchmark(n_samples=1200, seed=42)
    assert set(b.test.fitzpatrick.tolist()) == {1, 2, 3, 4, 5, 6}
    assert set(b.test.mst_band.tolist()) == {"MST 1-3", "MST 4-6", "MST 7-10"}
    assert set(b.test.fst_binary.tolist()) == {"FST I-III", "FST IV-VI"}


def test_external_csv_loaders_work_and_validate_missing(tmp_path: Path) -> None:
    # Missing files raise clear FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_ddi_csv(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_fitzpatrick17k_csv(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_scin_csv(tmp_path)

    # Valid standardized CSV loads cleanly via unified load_benchmark
    df = pd.DataFrame(
        {
            "case_id": [f"EXT-{i}" for i in range(40)],
            "label": [i % 3 for i in range(40)],
            "fitzpatrick": [(i % 6) + 1 for i in range(40)],
            "monk_skin_tone": [(i % 10) + 1 for i in range(40)],
            "logit_benign": np.linspace(1.0, -1.0, 40),
            "logit_atypical": np.zeros(40),
            "logit_high_risk": np.linspace(-1.0, 1.0, 40),
        }
    )
    df.to_csv(tmp_path / "ddi_predictions.csv", index=False)
    loaded = load_benchmark(data_dir=tmp_path, dataset_name="ddi", seed=42)
    assert loaded.source_name == "DDI External Benchmark"
    assert loaded.calibration.n_samples == 20
    assert loaded.test.n_samples == 20
