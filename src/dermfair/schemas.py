"""Typed schemas, skin-tone scales (Fitzpatrick I-VI & Monk 1-10), and governance constants."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List

from pydantic import BaseModel, Field

AUTHOR: str = (
    "Dr Khaled Isa'f Abdalla Alazab (MBChB, MRes Experimental Medicine [Dermatology], "
    "MSc Cosmetic Medicine, PGDip AI in Health Care)"
)

DISCLAIMER: str = (
    "Research prototype using synthetic/public benchmark data only. "
    "Not a medical device and not validated for clinical diagnosis."
)

PARENT_DOI: str = "10.5281/zenodo.24998167"
DEFAULT_SEED: int = 42


class TriageClass(str, Enum):
    """Three-tier dermatology triage taxonomy aligned with DermCase-AI v0.1.0."""

    BENIGN = "Benign"
    ATYPICAL = "Atypical"
    HIGH_RISK = "High-Risk"

    @classmethod
    def ordered(cls) -> List["TriageClass"]:
        return [cls.BENIGN, cls.ATYPICAL, cls.HIGH_RISK]

    @property
    def index(self) -> int:
        return {
            TriageClass.BENIGN: 0,
            TriageClass.ATYPICAL: 1,
            TriageClass.HIGH_RISK: 2,
        }[self]


class FitzpatrickType(int, Enum):
    """Fitzpatrick Skin Phototype I-VI."""

    I = 1
    II = 2
    III = 3
    IV = 4
    V = 5
    VI = 6

    @property
    def binary_slice(self) -> str:
        """Governance fairness slice: FST I-III vs FST IV-VI."""
        return "FST I-III" if self.value <= 3 else "FST IV-VI"


class MonkSkinTone(int, Enum):
    """10-point Monk Skin Tone (MST) Scale (1 = lightest, 10 = darkest)."""

    MST_1 = 1
    MST_2 = 2
    MST_3 = 3
    MST_4 = 4
    MST_5 = 5
    MST_6 = 6
    MST_7 = 7
    MST_8 = 8
    MST_9 = 9
    MST_10 = 10

    @property
    def band(self) -> str:
        """Clinically grouped MST strata: MST 1-3, MST 4-6, MST 7-10."""
        if self.value <= 3:
            return "MST 1-3"
        if self.value <= 6:
            return "MST 4-6"
        return "MST 7-10"


class ConformalMethod(str, Enum):
    """Conformal prediction calibration strategies."""

    MARGINAL = "Marginal Split-Conformal"
    MONDRIAN_FST_BINARY = "Mondrian (FST I-III / IV-VI)"
    MONDRIAN_FST_FINE = "Mondrian (FST I-VI)"
    MONDRIAN_MST = "Mondrian (MST 1-3 / 4-6 / 7-10)"


class ConformalOutput(BaseModel):
    """Single-case conformal prediction set and abstention decision."""

    method: ConformalMethod
    stratum: str
    alpha: float = Field(gt=0.0, lt=1.0)
    target_coverage: float = Field(gt=0.0, lt=1.0)
    q_hat: float
    prediction_set: List[str]
    set_size: int = Field(ge=1)
    abstention_required: bool
    abstention_reason: str
    probs: Dict[str, float]


class VignetteCase(BaseModel):
    """Clinician-authored dermatology edge-case vignette for unit & UI testing."""

    vignette_id: str
    title: str
    clinical_summary: str
    fitzpatrick: int = Field(ge=1, le=6)
    monk_skin_tone: int = Field(ge=1, le=10)
    true_label: str
    raw_logits: List[float] = Field(min_length=3, max_length=3)
    clinical_harm_note: str
