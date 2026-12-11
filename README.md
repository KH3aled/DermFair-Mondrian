# DermFair-Mondrian: Skin-Tone Fairness & Mondrian Conformal Prediction Benchmark

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Try%20in%20Browser-0f766e?style=for-the-badge&logo=googlechrome&logoColor=white)](https://kh3aled.github.io/DermFair-Mondrian/)
[![Hugging Face Space](https://img.shields.io/badge/🤗%20Hugging%20Face-Space-ffd21e?style=for-the-badge)](https://huggingface.co/spaces/KH3al3d3/DermFair-Mondrian)

[![CI](https://github.com/KH3aled/DermFair-Mondrian/actions/workflows/ci.yml/badge.svg)](https://github.com/KH3aled/DermFair-Mondrian/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25095624.svg)](https://doi.org/10.5281/zenodo.25095624)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Gradio 5](https://img.shields.io/badge/UI-Gradio%205-F97316)](https://www.gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-059669.svg)](LICENSE)
[![Seed 42](https://img.shields.io/badge/Reproducible-seed%3D42-0284c7)](scripts/run_fairness_audit.py)
[![Extends DermCase-AI](https://img.shields.io/badge/Extends-DermCase--AI%20v0.1.0-0f766e)](https://doi.org/10.5281/zenodo.24998167)

**Live Interactive Demo (No Install):** https://kh3aled.github.io/DermFair-Mondrian/  
**Hugging Face Space Mirror:** https://huggingface.co/spaces/KH3al3d3/DermFair-Mondrian  
**Author:** Dr Khaled Isa'f Abdalla Alazab (MBChB, MRes Experimental Medicine [Dermatology], MSc Cosmetic Medicine, PGDip AI in Health Care)  
**Extends:** *DermCase AI — Educational Dermatology Case Prototype, v0.1.0* (Zenodo DOI: [10.5281/zenodo.24998167](https://doi.org/10.5281/zenodo.24998167))  
**Clinical Governance & Limitations:** See the full [Clinical AI Model Card](docs/MODEL_CARD.md).

> Research prototype using synthetic/public benchmark data only. Not a medical device and not validated for clinical diagnosis.

---

## Scientific & Clinical Motivation

Standard split-conformal prediction only guarantees **marginal coverage** ($\mathbb{P}(Y \in C(X)) \ge 1 - \alpha$ *on average* across a mixed cohort). When a dermatology vision model is trained predominantly on light-skin cohorts, unstratified conformal thresholds can appear well-calibrated globally (`94.8%` overall coverage) while silently under-covering darker skin phototypes (**Fitzpatrick V–VI / Monk Skin Tone 7–10**), risking delayed diagnosis of acral lentiginous melanoma and pigmented basal cell carcinoma.

**`DermFair-Mondrian`** directly addresses the dark-skin calibration and marginal-coverage caveats documented in `DermCase-AI v0.1.0` (`10.5281/zenodo.24998167`) by benchmarking:
1. **Per-Subgroup Temperature Scaling** (with empirical-Bayes shrinkage) vs Uncalibrated and Global Temperature Scaling.
2. **Mondrian (Subgroup-Conditional) Conformal Prediction** stratified across **Fitzpatrick I–VI** and **Monk Skin Tone (MST 1–10)** vs unstratified Marginal Split-Conformal Prediction.
3. **Decision Curve Analysis (DCA)** quantifying net clinical benefit across referral threshold probabilities (`0.05..0.55`) overall and specifically in **FST IV–VI**.

### Authorship & Scope Honesty
Strictly a reproducible research benchmark and algorithmic fairness evaluation suite (not a medical device or clinical diagnostic tool). Clinical direction, fairness criteria, edge-case clinical vignettes (`tests/clinical_vignettes.json`), and clinical harm definitions were authored by **Dr Khaled Isa'f Abdalla Alazab**; software engineering and statistical benchmarking were implemented via Google Antigravity under `AGENTS.md`.

---

## Benchmark Results (Held-Out Test Split, `n=600`, `seed=42`, `1 - α = 0.90`)

| Method | High-Risk AUROC | High-Risk AUPRC | Sens @ 90% Spec | Sens @ 95% Spec | ECE | Brier | Marginal Cov | FST I–III Cov | FST IV–VI Cov | MST 7–10 Cov | Worst-Group Gap | Avg Set Size | Abstention Rate | MST 7–10 HR Miss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Marginal (Uncalibrated)** | 0.9725 | 0.9413 | 0.9444 | 0.9365 | 0.0660 | 0.1209 | 93.7% | 98.6% | 85.7% | **82.3%** | **0.0771** | 1.000 | 0.0% | 30.3% |
| **Marginal (Global Temp)** | 0.9724 | 0.9413 | 0.9444 | 0.9286 | 0.0432 | 0.1138 | 93.7% | 98.6% | 85.7% | **82.3%** | **0.0771** | 1.000 | 0.0% | 30.3% |
| **Mondrian (FST I–III / IV–VI)** | 0.9936 | 0.9816 | 0.9762 | 0.9762 | 0.0169 | 0.0868 | 94.8% | 98.6% | 88.7% | 85.7% | 0.0429 | 1.023 | 2.3% | 30.3% |
| **Mondrian (MST 1–3 / 4–6 / 7–10)** | **0.9936** | **0.9816** | **0.9762** | **0.9762** | **0.0169** | **0.0868** | **96.0%** | **98.6%** | **91.8%** | **90.3%** | **0.0000** | **1.048** | **4.5%** | **21.2%** |
| **Mondrian (FST I–VI)** | **0.9936** | **0.9816** | **0.9762** | **0.9762** | **0.0169** | **0.0868** | **96.8%** | **98.6%** | **93.9%** | **93.1%** | **0.0000** | **1.077** | **7.0%** | **24.2%** |

- **Eliminates Worst-Group Under-Coverage:** Mondrian (`MST 1–3 / 4–6 / 7–10`) reduces the worst-group coverage gap from **`0.0771` -> `0.0000`**, lifting `MST 7–10` coverage from **`82.3%` -> `90.3%`** (+8.0 pp) and `FST V` coverage from **`79.2%` -> `95.8%`** (under `Mondrian FST I–VI`).
- **74% ECE Reduction via Subgroup Temperature Scaling:** Learned per-stratum temperatures (`MST 1–3`: `T=0.382`, `MST 4–6`: `T=0.401`, `MST 7–10`: `T=1.835`) cut overall ECE from **`0.0660` -> `0.0169`** and reduce `MST 7–10` High-Risk miss rate from **`30.3%` -> `21.2%`** with only **`4.5%`** clinician abstention.

---

## Benchmark Figures

### 1. Marginal Under-Coverage vs Mondrian Subgroup Guarantee (FST I–VI & MST 1–10)
![Marginal vs Mondrian Coverage](docs/assets/marginal_vs_mondrian_coverage.png)

### 2. Subgroup Post-Hoc Recalibration Reliability Curves (FST I–III vs FST IV–VI)
![Subgroup Calibration Curves](docs/assets/subgroup_calibration_curves.png)

### 3. Selective Abstention vs High-Risk Miss Rate & Worst-Group Gap
![Abstention vs Risk Trade-off](docs/assets/abstention_vs_risk_tradeoff.png)

### 4. Decision Curve Analysis (Net Clinical Benefit Across Threshold Probabilities)
![Decision Curve Analysis Net Benefit](docs/assets/decision_curve_net_benefit.png)

---

## Interactive Dashboard & Zero-Install Static Demo

### Gradio 5 Explorer (`app.py`)
![Gradio 5 Explorer UI](docs/assets/ui_gradio_explorer.png)

### Zero-Install Static Web Demo (`docs/index.html`)
![Static Interactive Web Demo](docs/assets/ui_static_demo.png)

---

## Public Dataset Hooks (`--data-dir`)

Default execution runs 100% offline on the reproducible synthetic multi-phototype benchmark (`seed=42`). To evaluate real exported classifier logits on public skin-tone-annotated dermatology datasets (**DDI**, **Fitzpatrick17k**, or **Google SCIN** with Monk Skin Tone labels), pass `--data-dir`:

```bash
python scripts/run_fairness_audit.py --data-dir /path/to/exported_csvs --dataset ddi --alpha 0.10
python scripts/run_fairness_audit.py --data-dir /path/to/exported_csvs --dataset fitzpatrick17k --alpha 0.10
python scripts/run_fairness_audit.py --data-dir /path/to/exported_csvs --dataset scin --alpha 0.10
```

Expected CSV columns: `case_id`, `label` (`0=Benign`, `1=Atypical`, `2=High-Risk`), `fitzpatrick` (`1..6`), `monk_skin_tone` (`1..10`), `logit_benign`, `logit_atypical`, `logit_high_risk` (optional: `is_acral`).

---

## Quickstart

```bash
# 1. Install dependencies (Python 3.11+)
pip install -r requirements.txt

# 2. Run full unit, vignette, and governance tests
make test          # or: pytest -q

# 3. Reproduce the fairness audit CSVs and 4 high-DPI figures (seed=42)
make benchmark     # or: python scripts/run_fairness_audit.py

# 4. Launch the Gradio 5 interactive explorer
make demo          # or: python app.py
```

---

## Citation

**DOI:** [10.5281/zenodo.25095624](https://doi.org/10.5281/zenodo.25095624) *(Concept DOI for all versions: [10.5281/zenodo.25095623](https://doi.org/10.5281/zenodo.25095623))*

```bibtex
@software{alazab2026dermfair,
  author       = {Alazab, Khaled Isa'f Abdalla},
  title        = {{DermFair-Mondrian: Group-Conditional Conformal Calibration \& Skin-Tone Fairness Benchmark}},
  year         = {2026},
  version      = {0.1.0},
  doi          = {10.5281/zenodo.25095624},
  url          = {https://github.com/KH3aled/DermFair-Mondrian},
  license      = {MIT}
}
```

---

## Disclaimer

> Research prototype using synthetic/public benchmark data only. Not a medical device and not validated for clinical diagnosis.
