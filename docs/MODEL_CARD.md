# Clinical AI Model Card — DermFair-Mondrian (`v0.1.0`)

**Author:** Dr Khaled Isa'f Abdalla Alazab (MBChB, MRes Experimental Medicine [Dermatology], MSc Cosmetic Medicine, PGDip AI in Health Care)  
**Extends:** *DermCase AI — Educational Dermatology Case Prototype, v0.1.0* (`DOI: 10.5281/zenodo.24998167`)  
**Reporting Alignment:** Mitchell et al. (2019) Model Cards; TRIPOD+AI & DECIDE-AI fairness and uncertainty reporting principles.

> Research prototype using synthetic/public benchmark data only. Not a medical device and not validated for clinical diagnosis.

---

## 1. Purpose, Authorship & Scope

- **Research Question:** When a dermatology classifier exhibits darker-skin overconfidence and higher variance (typical of models trained predominantly on light-skin cohorts), does **Mondrian (subgroup-conditional) conformal prediction** combined with **subgroup temperature scaling** eliminate dark-skin under-coverage across **Fitzpatrick (I–VI)** and **Monk Skin Tone (MST 1–10)** scales?
- **Authorship Transparency:** Clinical problem framing, fairness criteria, edge-case vignettes (`tests/clinical_vignettes.json`), and clinical harm definitions (e.g., delayed diagnosis of subungual acral lentiginous melanoma or pigmented BCC in MST 7–10) were authored by Dr Khaled Isa'f Abdalla Alazab; statistical benchmarking and software engineering were implemented via Google Antigravity under workspace `AGENTS.md`.
- **Out-of-Scope Uses:** Strictly a benchmark and fairness audit tool. Not a medical device, not validated for clinical diagnosis, and must not be used for patient management.

---

## 2. Quantitative Audit Summary (`n=600` Test Split, `seed=42`, `1 - α = 0.90`)

| Method | High-Risk AUROC | Sens @ 90% Spec | ECE | Brier | Marginal Cov | FST I–III Cov | FST IV–VI Cov | MST 7–10 Cov | Worst-Group Gap | Avg Set Size | MST 7–10 HR Miss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Marginal (Uncalibrated) | 0.9725 | 0.9444 | 0.0660 | 0.1209 | 93.7% | 98.6% | 85.7% | **82.3%** | **0.0771** | 1.000 | 30.3% |
| Marginal (Global Temp) | 0.9724 | 0.9444 | 0.0432 | 0.1138 | 93.7% | 98.6% | 85.7% | **82.3%** | **0.0771** | 1.000 | 30.3% |
| **Mondrian (MST 1–3 / 4–6 / 7–10)** | **0.9936** | **0.9762** | **0.0169** | **0.0868** | **96.0%** | **98.6%** | **91.8%** | **90.3%** | **0.0000** | **1.048** | **21.2%** |
| **Mondrian (FST I–VI)** | **0.9936** | **0.9762** | **0.0169** | **0.0868** | **96.8%** | **98.6%** | **93.9%** | **93.1%** | **0.0000** | **1.077** | **24.2%** |

- **Key Finding 1 (Marginal Illusion):** Unstratified marginal conformal prediction achieves `93.7%` overall coverage while silently under-covering `FST V` (`79.2%`), `FST VI` (`82.0%`), and `MST 7–10` (`82.3%`).
- **Key Finding 2 (Mondrian Remedy):** Stratifying conformal quantiles by Monk Skin Tone (`MST 1–3 / 4–6 / 7–10`) or Fitzpatrick (`FST I–VI`) reduces the worst-group coverage gap from `0.0771` to **`0.0000`** while adding only `+0.048` to `+0.077` average prediction set size.
- **Key Finding 3 (Subgroup Recalibration):** Per-subgroup temperature scaling learns `T = 0.382` (`MST 1–3`), `T = 0.401` (`MST 4–6`), and `T = 1.835` (`MST 7–10`), cutting overall ECE by **74%** (`0.0660 -> 0.0169`).

---

## 3. Limitations & External Validation Hooks

1. **Synthetic Data-Generating Process:** Offline results use a reproducible synthetic multi-phototype logit benchmark (`seed=42`); absolute AUROC/ECE numbers do not represent real-world clinical accuracy.
2. **Small-Stratum Finite-Sample Variance:** Very fine stratification (e.g., individual `MST 1..10` or `FST VI` with `n < 50`) increases conformal quantile variance. Empirical-Bayes temperature shrinkage and clinically grouped bands (`MST 1–3 / 4–6 / 7–10`) mitigate this trade-off.
3. **Public Dataset Readiness (`--data-dir`):** Built-in schema loaders support **DDI**, **Fitzpatrick17k**, and **Google SCIN (MST 1–10)** exported logit CSVs for immediate external validation without code changes.
