"""Multi-phototype dataset generators and public benchmark schema loaders.

Provides:
  1. Deterministic offline synthetic multi-phototype benchmark (seed=42, n=1200)
     spanning Fitzpatrick I-VI and Monk Skin Tone (MST 1-10), explicitly modeling
     darker-skin training under-representation and overconfident miscalibration.
  2. Clean `--data-dir` schema loaders for public skin-tone-annotated dermatology
     datasets: Diverse Dermatology Images (DDI), Fitzpatrick17k, and Google SCIN.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from dermfair.schemas import DEFAULT_SEED, FitzpatrickType, MonkSkinTone


@dataclass
class MultiPhototypeSplit:
    """Dataset split containing logits, true labels, and skin-tone strata."""

    case_ids: np.ndarray
    logits: np.ndarray  # shape (N, 3) raw model logits
    labels: np.ndarray  # shape (N,) int in {0, 1, 2}
    fitzpatrick: np.ndarray  # shape (N,) int in 1..6
    monk_skin_tone: np.ndarray  # shape (N,) int in 1..10
    is_acral: np.ndarray  # shape (N,) bool

    @property
    def n_samples(self) -> int:
        return int(len(self.labels))

    @property
    def fst_binary(self) -> np.ndarray:
        return np.array(
            [FitzpatrickType(int(v)).binary_slice for v in self.fitzpatrick],
            dtype=object,
        )

    @property
    def fst_fine(self) -> np.ndarray:
        return np.array([f"FST {FitzpatrickType(int(v)).name}" for v in self.fitzpatrick], dtype=object)

    @property
    def mst_band(self) -> np.ndarray:
        return np.array(
            [MonkSkinTone(int(v)).band for v in self.monk_skin_tone],
            dtype=object,
        )


@dataclass
class MultiPhototypeBenchmark:
    """Calibration + test splits for reproducible conformal & fairness auditing."""

    source_name: str
    calibration: MultiPhototypeSplit
    test: MultiPhototypeSplit


# Clinically grounded mapping from Fitzpatrick I-VI to Monk Skin Tone 1-10 ranges
_FST_TO_MST_PROBS: Dict[int, Tuple[List[int], List[float]]] = {
    1: ([1, 2], [0.65, 0.35]),
    2: ([2, 3], [0.55, 0.45]),
    3: ([3, 4, 5], [0.25, 0.50, 0.25]),
    4: ([5, 6, 7], [0.25, 0.50, 0.25]),
    5: ([7, 8, 9], [0.30, 0.45, 0.25]),
    6: ([8, 9, 10], [0.20, 0.40, 0.40]),
}


def generate_synthetic_fairness_benchmark(
    n_samples: int = 1200,
    cal_fraction: float = 0.50,
    seed: int = DEFAULT_SEED,
) -> MultiPhototypeBenchmark:
    """Generate a reproducible multi-phototype benchmark modeling dark-skin calibration shift.

    Models a realistic dermatology vision classifier trained predominantly on
    light-skin datasets (e.g., ISIC-heavy training):
      - FST I-III (MST 1-5): well-calibrated, lower logit variance.
      - FST IV (MST 5-7): mild overconfidence & moderate variance.
      - FST V-VI (MST 7-10): pronounced overconfidence (effective temperature < 1),
        higher logit noise, and higher acral lentiginous presentation rate — causing
        unstratified marginal conformal prediction to under-cover dark skin while
        appearing >= 90% accurate on average.
    """
    rng = np.random.default_rng(seed)

    # Phototype distribution reflecting enriched auditing cohort (~62% FST I-III, ~38% FST IV-VI)
    fst_weights = np.array([0.14, 0.26, 0.22, 0.14, 0.13, 0.11], dtype=np.float64)
    fst_weights /= fst_weights.sum()
    fst_arr = rng.choice([1, 2, 3, 4, 5, 6], size=n_samples, p=fst_weights).astype(np.int64)

    mst_arr = np.empty(n_samples, dtype=np.int64)
    labels = np.empty(n_samples, dtype=np.int64)
    is_acral = np.zeros(n_samples, dtype=bool)
    logits = np.zeros((n_samples, 3), dtype=np.float64)

    # Class prototypes in logit space
    class_centers = np.array(
        [
            [2.4, -0.4, -1.9],   # Benign
            [-0.4, 2.0, -0.5],   # Atypical
            [-1.8, -0.3, 2.5],   # High-Risk
        ],
        dtype=np.float64,
    )

    for i in range(n_samples):
        f = int(fst_arr[i])
        mst_choices, mst_p = _FST_TO_MST_PROBS[f]
        m = int(rng.choice(mst_choices, p=mst_p))
        mst_arr[i] = m

        # Ground-truth triage class
        if f <= 3:
            y = int(rng.choice([0, 1, 2], p=[0.50, 0.27, 0.23]))
            acral = bool(rng.random() < (0.06 if y < 2 else 0.10))
        else:
            y = int(rng.choice([0, 1, 2], p=[0.52, 0.26, 0.22]))
            acral = bool(rng.random() < (0.14 if y < 2 else 0.34))
        labels[i] = y
        is_acral[i] = acral

        # Simulate realistic domain/calibration shift by Monk Skin Tone & acral site
        if m <= 3:
            noise_sd = 0.85
            overconf_scale = 1.00
            shift_bias = np.array([0.0, 0.0, 0.0])
        elif m <= 6:
            noise_sd = 1.05
            overconf_scale = 1.25
            shift_bias = np.array([0.12, -0.05, -0.10])
        else:  # MST 7-10 (FST V-VI): under-represented in training -> overconfident + noisier
            noise_sd = 1.52 + (0.22 if acral else 0.0)
            overconf_scale = 2.20
            # Slight false-reassurance bias on under-represented dark/acral lesions
            shift_bias = np.array([0.28, -0.05, -0.30]) if acral else np.array([0.18, 0.0, -0.20])

        raw = (class_centers[y] + shift_bias + rng.normal(0.0, noise_sd, size=3)) * overconf_scale
        logits[i] = raw

    case_ids = np.array([f"FAIR-{idx + 1:04d}" for idx in range(n_samples)], dtype=object)

    # Deterministic shuffled split into calibration and test
    perm = rng.permutation(n_samples)
    n_cal = int(n_samples * cal_fraction)
    cal_idx = perm[:n_cal]
    test_idx = perm[n_cal:]

    def _slice(indices: np.ndarray) -> MultiPhototypeSplit:
        return MultiPhototypeSplit(
            case_ids=case_ids[indices],
            logits=logits[indices],
            labels=labels[indices],
            fitzpatrick=fst_arr[indices],
            monk_skin_tone=mst_arr[indices],
            is_acral=is_acral[indices],
        )

    return MultiPhototypeBenchmark(
        source_name="Synthetic Multi-Phototype Benchmark (seed=42)",
        calibration=_slice(cal_idx),
        test=_slice(test_idx),
    )


def _split_dataframe_to_benchmark(
    df: pd.DataFrame,
    source_name: str,
    seed: int = DEFAULT_SEED,
    cal_fraction: float = 0.50,
) -> MultiPhototypeBenchmark:
    """Convert standardized DataFrame with logits/labels/phototypes into a benchmark."""
    required = {
        "case_id",
        "label",
        "fitzpatrick",
        "monk_skin_tone",
        "logit_benign",
        "logit_atypical",
        "logit_high_risk",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{source_name} CSV missing required columns: {sorted(missing)}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    n_cal = int(len(df) * cal_fraction)

    def _build(indices: np.ndarray) -> MultiPhototypeSplit:
        sub = df.iloc[indices]
        return MultiPhototypeSplit(
            case_ids=sub["case_id"].astype(str).to_numpy(dtype=object),
            logits=sub[["logit_benign", "logit_atypical", "logit_high_risk"]].to_numpy(dtype=np.float64),
            labels=sub["label"].to_numpy(dtype=np.int64),
            fitzpatrick=sub["fitzpatrick"].to_numpy(dtype=np.int64),
            monk_skin_tone=sub["monk_skin_tone"].to_numpy(dtype=np.int64),
            is_acral=(
                sub["is_acral"].to_numpy(dtype=bool)
                if "is_acral" in sub.columns
                else np.zeros(len(sub), dtype=bool)
            ),
        )

    return MultiPhototypeBenchmark(
        source_name=source_name,
        calibration=_build(perm[:n_cal]),
        test=_build(perm[n_cal:]),
    )


def load_ddi_csv(data_dir: Path, seed: int = DEFAULT_SEED) -> MultiPhototypeBenchmark:
    """Load Diverse Dermatology Images (DDI) exported predictions CSV (`ddi_predictions.csv`).

    Expected columns: case_id, label (0/1/2), fitzpatrick (1..6), monk_skin_tone (1..10),
    logit_benign, logit_atypical, logit_high_risk, [optional: is_acral].
    """
    csv_path = data_dir / "ddi_predictions.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"DDI predictions file not found at {csv_path}. "
            "Export model logits using the standardized schema or omit --data-dir for offline synthetic benchmark."
        )
    return _split_dataframe_to_benchmark(pd.read_csv(csv_path), "DDI External Benchmark", seed=seed)


def load_fitzpatrick17k_csv(data_dir: Path, seed: int = DEFAULT_SEED) -> MultiPhototypeBenchmark:
    """Load Fitzpatrick17k exported predictions CSV (`fitzpatrick17k_predictions.csv`)."""
    csv_path = data_dir / "fitzpatrick17k_predictions.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Fitzpatrick17k predictions file not found at {csv_path}. "
            "Export model logits using the standardized schema or omit --data-dir for offline synthetic benchmark."
        )
    return _split_dataframe_to_benchmark(
        pd.read_csv(csv_path), "Fitzpatrick17k External Benchmark", seed=seed
    )


def load_scin_csv(data_dir: Path, seed: int = DEFAULT_SEED) -> MultiPhototypeBenchmark:
    """Load Google SCIN (Monk Skin Tone annotated) predictions CSV (`scin_predictions.csv`)."""
    csv_path = data_dir / "scin_predictions.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Google SCIN predictions file not found at {csv_path}. "
            "Export model logits using the standardized schema or omit --data-dir for offline synthetic benchmark."
        )
    return _split_dataframe_to_benchmark(
        pd.read_csv(csv_path), "Google SCIN (MST) External Benchmark", seed=seed
    )


def load_benchmark(
    data_dir: Optional[Path] = None,
    dataset_name: str = "synthetic",
    seed: int = DEFAULT_SEED,
) -> MultiPhototypeBenchmark:
    """Unified benchmark loader: defaults to offline synthetic (seed=42) when data_dir is None."""
    if data_dir is None or dataset_name == "synthetic":
        return generate_synthetic_fairness_benchmark(n_samples=1200, seed=seed)

    loaders = {
        "ddi": load_ddi_csv,
        "fitzpatrick17k": load_fitzpatrick17k_csv,
        "scin": load_scin_csv,
    }
    key = dataset_name.lower()
    if key not in loaders:
        raise ValueError(f"Unsupported dataset '{dataset_name}'. Choose from: synthetic, {', '.join(loaders)}")
    return loaders[key](data_dir, seed=seed)
