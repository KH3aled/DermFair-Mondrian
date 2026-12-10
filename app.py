"""DermFair-Mondrian: Interactive Gradio 5 Fairness & Mondrian Conformal Explorer.

Author: Dr Khaled Isa'f Abdalla Alazab (MBChB, MRes Experimental Medicine [Dermatology],
MSc Cosmetic Medicine, PGDip AI in Health Care)

Extends DermCase AI v0.1.0 (Zenodo DOI: 10.5281/zenodo.24998167).

Research prototype using synthetic/public benchmark data only. Not a medical device
and not validated for clinical diagnosis.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dermfair.datasets import generate_synthetic_fairness_benchmark
from dermfair.mondrian import MarginalConformalPredictor, MondrianConformalPredictor
from dermfair.recalibration import SubgroupTemperatureScaler, logits_to_probs
from dermfair.schemas import (
    AUTHOR,
    DEFAULT_SEED,
    DISCLAIMER,
    PARENT_DOI,
    ConformalMethod,
    FitzpatrickType,
    MonkSkinTone,
    VignetteCase,
)

RESULTS_DIR = REPO_ROOT / "results"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
VIGNETTES_PATH = REPO_ROOT / "tests" / "clinical_vignettes.json"

_STATE: Optional[Dict[str, Any]] = None


def get_state() -> Dict[str, Any]:
    global _STATE
    if _STATE is None:
        bench = generate_synthetic_fairness_benchmark(n_samples=1200, seed=DEFAULT_SEED)
        cal = bench.calibration
        p_cal_uncal = logits_to_probs(cal.logits, 1.0)
        sub_scaler = SubgroupTemperatureScaler(shrinkage_n=20.0).fit(
            cal.logits, cal.labels, cal.mst_band
        )
        p_cal_sub = sub_scaler.predict_proba(cal.logits, cal.mst_band)

        marg = MarginalConformalPredictor(alpha=0.10)
        marg.calibrate(p_cal_uncal, cal.labels)

        mond_mst = MondrianConformalPredictor(ConformalMethod.MONDRIAN_MST, alpha=0.10)
        mond_mst.calibrate(p_cal_sub, cal.labels, cal.mst_band)

        mond_fst = MondrianConformalPredictor(ConformalMethod.MONDRIAN_FST_FINE, alpha=0.10)
        mond_fst.calibrate(p_cal_sub, cal.labels, cal.fst_fine)

        vignettes = [
            VignetteCase(**item)
            for item in json.loads(VIGNETTES_PATH.read_text(encoding="utf-8"))
        ]
        _STATE = {
            "sub_scaler": sub_scaler,
            "marg": marg,
            "mond_mst": mond_mst,
            "mond_fst": mond_fst,
            "vignettes": {v.vignette_id: v for v in vignettes},
            "vignette_list": vignettes,
        }
    return _STATE


def load_vignette(vignette_id: str) -> Tuple[int, int, float, float, float, str]:
    st = get_state()
    v: VignetteCase = st["vignettes"][vignette_id]
    info = (
        f"### {v.title}\n"
        f"- **Clinical Summary:** {v.clinical_summary}\n"
        f"- **Ground Truth (Benchmark):** `{v.true_label}` | "
        f"**Fitzpatrick:** `FST {FitzpatrickType(v.fitzpatrick).name}` | "
        f"**Monk Skin Tone:** `MST {v.monk_skin_tone}` (`{MonkSkinTone(v.monk_skin_tone).band}`)\n"
        f"- **Clinical Harm Note:** {v.clinical_harm_note}"
    )
    return (
        v.fitzpatrick,
        v.monk_skin_tone,
        float(v.raw_logits[0]),
        float(v.raw_logits[1]),
        float(v.raw_logits[2]),
        info,
    )


def compare_marginal_vs_mondrian(
    fst: int,
    mst: int,
    logit_benign: float,
    logit_atypical: float,
    logit_high_risk: float,
    target_coverage: float,
) -> Tuple[str, str, Dict[str, float], Dict[str, float]]:
    st = get_state()
    alpha = round(1.0 - float(target_coverage), 4)
    logits = np.array([[float(logit_benign), float(logit_atypical), float(logit_high_risk)]])

    mst_band = MonkSkinTone(int(mst)).band
    fst_label = f"FST {FitzpatrickType(int(fst)).name}"

    p_uncal = logits_to_probs(logits, 1.0)[0]
    p_sub = st["sub_scaler"].predict_proba(logits, np.array([mst_band]))[0]

    out_marg = st["marg"].predict_single(p_uncal, stratum="Global (Unstratified)", alpha_override=alpha)
    out_mond_mst = st["mond_mst"].predict_single(p_sub, group=mst_band, alpha_override=alpha)
    out_mond_fst = st["mond_fst"].predict_single(p_sub, group=fst_label, alpha_override=alpha)

    marg_set_str = "{" + ", ".join(out_marg.prediction_set) + "}"
    mond_mst_str = "{" + ", ".join(out_mond_mst.prediction_set) + "}"
    mond_fst_str = "{" + ", ".join(out_mond_fst.prediction_set) + "}"

    marg_md = (
        f"### Marginal Split-Conformal (Uncalibrated)\n"
        f"- **Stratum Used:** `Global` (ignores skin tone)\n"
        f"- **Global Quantile (q̂):** `{out_marg.q_hat:.4f}` (α = `{alpha:.2f}`)\n"
        f"- **Prediction Set:** `{marg_set_str}` (size = `{out_marg.set_size}`)\n"
        f"- **Safe Abstention:** `{'YES — Clinician Review Required' if out_marg.abstention_required else 'No (Automated Single Label)'}`"
    )

    mond_md = (
        f"### Mondrian Conformal + Subgroup Recalibration\n"
        f"- **MST Stratum (`{mst_band}`):** q̂ = `{out_mond_mst.q_hat:.4f}` -> Set **`{mond_mst_str}`** "
        f"(`{'CLINICIAN REVIEW REQUIRED' if out_mond_mst.abstention_required else 'Singleton'}`)\n"
        f"- **Fitzpatrick Stratum (`{fst_label}`):** q̂ = `{out_mond_fst.q_hat:.4f}` -> Set **`{mond_fst_str}`** "
        f"(`{'CLINICIAN REVIEW REQUIRED' if out_mond_fst.abstention_required else 'Singleton'}`)\n"
        f"- **Subgroup Temperature Applied (`{mst_band}`):** `T = {st['sub_scaler'].group_temperatures[mst_band]:.3f}`"
    )

    return marg_md, mond_md, out_marg.probs, out_mond_mst.probs


def _load_csv(name: str) -> pd.DataFrame:
    p = RESULTS_DIR / name
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame({"Status": [f"Run `python scripts/run_fairness_audit.py` to generate {name}."]})


def _asset(name: str) -> Optional[str]:
    p = ASSETS_DIR / name
    return str(p) if p.exists() else None


def build_app() -> gr.Blocks:
    st = get_state()
    vignette_choices = [(f"{v.vignette_id}: {v.title}", v.vignette_id) for v in st["vignette_list"]]

    with gr.Blocks(title="DermFair-Mondrian — Skin-Tone Fairness & Mondrian Conformal Explorer") as demo:
        gr.Markdown(
            f"# DermFair-Mondrian: Skin-Tone Fairness & Mondrian Conformal Prediction\n"
            f"**Author:** {AUTHOR}  \n"
            f"**Extends:** `DermCase AI v0.1.0` (Zenodo DOI: `{PARENT_DOI}`)\n\n"
            f"> **MANDATORY DISCLAIMER:** {DISCLAIMER}"
        )

        with gr.Tabs():
            # Tab 1: Marginal vs Mondrian Explorer
            with gr.Tab("1. Marginal vs Mondrian Explorer"):
                gr.Markdown(
                    "Compare **Marginal Split-Conformal** (single global threshold) against "
                    "**Mondrian Subgroup-Conditional Conformal Prediction** across Fitzpatrick I–VI "
                    "and Monk Skin Tone (MST 1–10) strata using clinician-authored edge-case vignettes."
                )
                with gr.Row():
                    vig_dd = gr.Dropdown(
                        choices=vignette_choices,
                        value="VIG-01",
                        label="Clinician-Authored Edge-Case Vignette",
                    )
                    btn_load_vig = gr.Button("Load Vignette & Compare", variant="primary")
                vig_info = gr.Markdown()

                with gr.Row():
                    with gr.Column(scale=5):
                        fst_in = gr.Slider(1, 6, value=6, step=1, label="Fitzpatrick Skin Type (I=1 .. VI=6)")
                        mst_in = gr.Slider(1, 10, value=9, step=1, label="Monk Skin Tone (MST 1 .. 10)")
                        lb_in = gr.Slider(-3.0, 4.0, value=1.35, step=0.05, label="Raw Logit: Benign")
                        la_in = gr.Slider(-3.0, 4.0, value=0.95, step=0.05, label="Raw Logit: Atypical")
                        lh_in = gr.Slider(-3.0, 4.0, value=0.72, step=0.05, label="Raw Logit: High-Risk")
                        cov_in = gr.Slider(0.80, 0.98, value=0.90, step=0.01, label="Target Coverage (1 - α)")
                        btn_run = gr.Button("Compare Marginal vs Mondrian", variant="primary")

                    with gr.Column(scale=7):
                        marg_out = gr.Markdown()
                        mond_out = gr.Markdown()
                        with gr.Row():
                            p_uncal_out = gr.Label(num_top_classes=3, label="Uncalibrated Probabilities")
                            p_sub_out = gr.Label(num_top_classes=3, label="Subgroup-Recalibrated Probabilities")

                compare_inputs = [fst_in, mst_in, lb_in, la_in, lh_in, cov_in]
                compare_outputs = [marg_out, mond_out, p_uncal_out, p_sub_out]

                btn_load_vig.click(
                    load_vignette,
                    inputs=[vig_dd],
                    outputs=[fst_in, mst_in, lb_in, la_in, lh_in, vig_info],
                ).then(compare_marginal_vs_mondrian, inputs=compare_inputs, outputs=compare_outputs)

                btn_run.click(compare_marginal_vs_mondrian, inputs=compare_inputs, outputs=compare_outputs)
                demo.load(
                    load_vignette,
                    inputs=[vig_dd],
                    outputs=[fst_in, mst_in, lb_in, la_in, lh_in, vig_info],
                ).then(compare_marginal_vs_mondrian, inputs=compare_inputs, outputs=compare_outputs)

            # Tab 2: Skin-Tone Subgroup Audit
            with gr.Tab("2. Skin-Tone Subgroup Audit"):
                gr.Markdown(
                    "Held-out multi-phototype benchmark (`n=600`, `seed=42`) comparing "
                    "Marginal vs Mondrian conformal prediction across **Fitzpatrick I–VI** and **Monk Skin Tone (MST 1–10)**."
                )
                gr.Dataframe(value=_load_csv("fairness_summary.csv"), label="Method Fairness Summary", interactive=False)
                gr.Dataframe(value=_load_csv("subgroup_breakdown.csv"), label="Per-Stratum Breakdown (FST I-VI & MST 1-10)", interactive=False)
                gr.Image(
                    value=_asset("marginal_vs_mondrian_coverage.png"),
                    label="Marginal Under-Coverage vs Mondrian Subgroup Guarantee",
                    interactive=False,
                )

            # Tab 3: Calibration & Decision Curve Analysis
            with gr.Tab("3. Calibration & Decision Curve Analysis"):
                gr.Markdown(
                    "Subgroup post-hoc recalibration (**FST I–III vs FST IV–VI**), selective abstention vs High-Risk miss rate, "
                    "and **Decision Curve Analysis (DCA)** net clinical benefit across referral threshold probabilities."
                )
                with gr.Row():
                    gr.Image(
                        value=_asset("subgroup_calibration_curves.png"),
                        label="Subgroup Calibration Reliability Curves",
                        interactive=False,
                    )
                    gr.Image(
                        value=_asset("abstention_vs_risk_tradeoff.png"),
                        label="Selective Abstention vs High-Risk Miss Rate",
                        interactive=False,
                    )
                gr.Image(
                    value=_asset("decision_curve_net_benefit.png"),
                    label="Decision Curve Analysis (Net Clinical Benefit)",
                    interactive=False,
                )

        gr.Markdown(f"---\n*{DISCLAIMER}*  \n*Author: {AUTHOR}*")
    return demo


if __name__ == "__main__":
    print(DISCLAIMER)
    app = build_app()
    is_hf = bool(os.environ.get("SPACE_ID"))
    host = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0" if is_hf else "127.0.0.1")
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7861"))
    app.launch(server_name=host, server_port=port, show_error=True)
