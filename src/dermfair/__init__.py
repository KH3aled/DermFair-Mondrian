"""DermFair-Mondrian: Skin-Tone Fairness & Mondrian Conformal Prediction Benchmark.

Author: Dr Khaled Isa'f Abdalla Alazab (MBChB, MRes Experimental Medicine [Dermatology],
MSc Cosmetic Medicine, PGDip AI in Health Care)

Extends DermCase AI v0.1.0 (Zenodo DOI: 10.5281/zenodo.24998167).

Research prototype using synthetic/public benchmark data only. Not a medical device
and not validated for clinical diagnosis.
"""

from dermfair.schemas import (
    AUTHOR,
    DEFAULT_SEED,
    DISCLAIMER,
    PARENT_DOI,
    ConformalMethod,
    ConformalOutput,
    FitzpatrickType,
    MonkSkinTone,
    TriageClass,
)

__all__ = [
    "AUTHOR",
    "DEFAULT_SEED",
    "DISCLAIMER",
    "PARENT_DOI",
    "ConformalMethod",
    "ConformalOutput",
    "FitzpatrickType",
    "MonkSkinTone",
    "TriageClass",
]

__version__ = "0.1.0"
