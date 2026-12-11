# LinkedIn Agent Brief & Ready-to-Publish Portfolio Pack

**Author:** Dr Khaled Isa'f Abdalla Alazab (MBChB, MRes Experimental Medicine [Dermatology], MSc Cosmetic Medicine, PGDip AI in Health Care)

> Research prototypes using synthetic/public benchmark data only. Not medical devices and not validated for clinical diagnosis.

---

## 1. Exact Prompt to Give Your LinkedIn Agent (Copy-Paste)

```text
Update my LinkedIn profile and prepare two scheduled posts (5–7 days apart) showcasing my two open-source Clinical AI research prototypes. Follow these strict rules:
1. NEVER claim these are medical devices, clinically validated, or deployed on real patients. Always include the exact disclaimer: "Research prototype using synthetic/public benchmark data only. Not a medical device and not validated for clinical diagnosis."
2. Be transparent about authorship: I provided the clinical direction, dermatology domain framing, edge-case vignettes, and clinical harm definitions; software engineering and statistical benchmarking were implemented with AI-assisted coding workflows and verified with automated pytest CI.
3. Add both repositories + live demos to my LinkedIn "Featured" section and "Projects" section using the exact copy and URLs below.
4. Do NOT mention unreleased/future 2027 projects as completed — only mention upcoming external validation (DDI, Fitzpatrick17k, Google SCIN) as next research steps.
5. Wait for my final review before clicking Publish on each post.
```

---

## 2. LinkedIn Profile — "Projects" & "Featured" Entries

### Project 1: DermCase AI — Educational Dermatology Case Prototype, v0.1.0
- **Live Demo:** https://kh3aled.github.io/DermCase-AI/
- **Hugging Face Space:** https://huggingface.co/spaces/KH3al3d3/DermCase-AI
- **GitHub:** https://github.com/KH3aled/DermCase-AI
- **Zenodo DOI:** https://doi.org/10.5281/zenodo.24998167 (`10.5281/zenodo.24998167`)
- **Description (for LinkedIn Projects):**
  > Open-source 3-stage sequential dermatology triage research prototype modeling NHS primary care constraints: Stage 1 EVOI modality selection & 2WW red-flag gate, Stage 2 entropy-gated MobileNetV3-Small -> ConvNeXt-Tiny vision routing, and Stage 3 split-conformal safe abstention. Achieved 38.7% pathway cost reduction, 73.6% FLOPs saved, 0.983 High-Risk AUROC, and 91.1% empirical conformal coverage on a reproducible synthetic benchmark (seed=42, n=270), with a TRIPOD+AI/DECIDE-AI Model Card and automated CI. Research prototype using synthetic/public benchmark data only. Not a medical device and not validated for clinical diagnosis.

### Project 2: DermFair-Mondrian — Skin-Tone Fairness & Mondrian Conformal Benchmark, v0.1.0
- **Live Demo:** https://kh3aled.github.io/DermFair-Mondrian/
- **Hugging Face Space:** https://huggingface.co/spaces/KH3al3d3/DermFair-Mondrian
- **GitHub:** https://github.com/KH3aled/DermFair-Mondrian
- **Zenodo DOI:** https://doi.org/10.5281/zenodo.25095624 (`10.5281/zenodo.25095624`)
- **Description (for LinkedIn Projects):**
  > Reproducible algorithmic fairness and uncertainty quantification benchmark extending DermCase AI v0.1.0 (DOI: 10.5281/zenodo.24998167). Compares marginal split-conformal prediction against subgroup-conditional Mondrian conformal prediction and per-subgroup temperature scaling across Fitzpatrick (I–VI) and Monk Skin Tone (MST 1–10) strata, with Decision Curve Analysis (DCA) and --data-dir hooks for DDI, Fitzpatrick17k, and Google SCIN. Eliminated worst-group under-coverage (gap 0.0771 -> 0.0000; MST 7–10 coverage 82.3% -> 90.3%) and cut ECE by 74% (0.0660 -> 0.0169) on the offline benchmark (seed=42, n=600). Research prototype using synthetic/public benchmark data only. Not a medical device and not validated for clinical diagnosis.

---

## 3. LinkedIn Post #1 (Publish First — Week 1)
Use the ready-to-paste post in `DermCase-AI/docs/linkedin_launch_post.md` with these 3 carousel images in order:
1. `DermCase-AI/docs/assets/pareto_cost_sensitivity.png`
2. `DermCase-AI/docs/assets/ui_case3_acral_fst5.png`
3. `DermCase-AI/docs/assets/fitzpatrick_subgroup_audit.png`

---

## 4. LinkedIn Post #2 (Publish 5–7 Days Later — Shows Connected Research Arc!)

### Attachments (Upload as Carousel in This Exact Order)
1. `DermFair-Mondrian/docs/assets/marginal_vs_mondrian_coverage.png`
2. `DermFair-Mondrian/docs/assets/subgroup_calibration_curves.png`
3. `DermFair-Mondrian/docs/assets/decision_curve_net_benefit.png`

### Copy-Paste Post Text
Live Interactive Demo (No Install): https://kh3aled.github.io/DermFair-Mondrian/
Hugging Face Space: https://huggingface.co/spaces/KH3al3d3/DermFair-Mondrian
GitHub Repository & Model Card: https://github.com/KH3aled/DermFair-Mondrian
Builds on DermCase AI v0.1.0 (Zenodo DOI): https://doi.org/10.5281/zenodo.24998167

90% average conformal coverage can still hide dangerous under-coverage in darker skin tones — here is how Mondrian conformal prediction fixes it (DermFair-Mondrian v0.1.0).

When I audited DermCase AI v0.1.0 last week, our Clinical AI Model Card flagged a critical real-world risk: standard (marginal) split-conformal prediction only guarantees coverage ON AVERAGE across a population. If a model is overconfident on under-represented darker skin phototypes, marginal thresholds can pass a 90% overall audit while silently failing Fitzpatrick V–VI / Monk Skin Tone (MST) 7–10 patients — risking delayed detection of acral lentiginous melanoma or pigmented BCC.

So I built Project #2 as a direct scientific follow-up: DermFair-Mondrian, a reproducible (seed=42) fairness and uncertainty benchmark comparing Marginal vs. Subgroup-Conditional Mondrian Conformal Prediction across Fitzpatrick I–VI and Monk Skin Tone (MST 1–10) scales, plus Decision Curve Analysis (DCA).

Key benchmark findings (offline multi-phototype stress test, n=600, target coverage 90%):
- Marginal Illusion: Unstratified conformal achieved 93.7% overall coverage while dropping to 82.3% on MST 7–10 and 79.2% on FST V (worst-group gap: 0.0771; MST 7–10 High-Risk miss rate: 30.3%).
- Mondrian Remedy: Stratifying conformal quantiles by Monk Skin Tone (MST 1–3 / 4–6 / 7–10) eliminated the worst-group gap (0.0771 -> 0.0000), lifting MST 7–10 coverage to 90.3% and cutting MST 7–10 High-Risk miss rate to 21.2% at only 4.5% clinician abstention.
- Subgroup Recalibration: Per-stratum temperature scaling cut overall ECE by 74% (0.0660 -> 0.0169) and improved net clinical benefit on Decision Curve Analysis in FST IV–VI.
- External Validation Ready: Includes --data-dir schema loaders for DDI, Fitzpatrick17k, and Google SCIN (MST 1–10) plus 6 clinician-authored edge-case vignettes wired into automated pytest CI.

Authorship note: I provided the clinical direction, dermatology edge-case vignettes, and clinical harm definitions; the benchmark software was implemented with AI-assisted engineering workflows and verified via automated CI.

Research prototype using synthetic/public benchmark data only. Not a medical device and not validated for clinical diagnosis.

Next up (2027, after submitting my MSc dissertation): external validation on public real-world cohorts and sequential systemic-therapy monitoring (cost-sensitive lab acquisition). Open to Clinical AI / Dermatology PhD discussions and collaborations!

#ClinicalAI #Dermatology #ConformalPrediction #FairnessInAI #MonkSkinTone #Fitzpatrick #DecisionCurveAnalysis #MedicalAI #PhD #OpenScience
