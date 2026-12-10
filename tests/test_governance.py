"""Governance, disclaimer, author attribution, and documentation integrity tests."""

from __future__ import annotations

import re
from pathlib import Path

from dermfair.schemas import AUTHOR, DISCLAIMER, PARENT_DOI

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_mandatory_disclaimer_in_docs_and_entrypoints() -> None:
    for rel in ("README.md", "docs/MODEL_CARD.md", "docs/index.html"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert DISCLAIMER in text, f"Missing verbatim disclaimer in {rel}"

    for rel in ("app.py", "scripts/run_fairness_audit.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "DISCLAIMER" in text, f"Missing DISCLAIMER constant usage in {rel}"


def test_academic_files_and_parent_doi_links() -> None:
    for rel in ("LICENSE", "CITATION.cff", ".github/workflows/ci.yml", "docs/MODEL_CARD.md", "Makefile"):
        assert (REPO_ROOT / rel).exists(), f"Missing file: {rel}"

    assert AUTHOR in (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert PARENT_DOI in (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert PARENT_DOI in (REPO_ROOT / "README.md").read_text(encoding="utf-8")


def test_readme_embedded_images_all_exist() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    imgs = re.findall(r"!\[[^\]]*\]\((docs/assets/[^)]+)\)", readme)
    assert len(imgs) >= 4, f"Expected >= 4 embedded figures in README.md, found {len(imgs)}"
    for rel in imgs:
        p = REPO_ROOT / rel
        assert p.exists() and p.stat().st_size > 0, f"Broken image link in README: {rel}"


def test_gradio_app_builds_and_runs_vignettes() -> None:
    """Verify app.py builds cleanly and executes Marginal vs Mondrian comparisons."""
    import importlib.util

    app_path = REPO_ROOT / "app.py"
    spec = importlib.util.spec_from_file_location("dermfair_app", app_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    fst, mst, lb, la, lh, info = mod.load_vignette("VIG-01")
    assert fst == 6 and mst == 9
    assert "Subungual Acral Lentiginous Melanoma" in info

    marg_md, mond_md, p_uncal, p_sub = mod.compare_marginal_vs_mondrian(fst, mst, lb, la, lh, 0.90)
    assert "Marginal Split-Conformal" in marg_md
    assert "Mondrian Conformal" in mond_md
    assert abs(sum(p_uncal.values()) - 1.0) < 0.02
    assert abs(sum(p_sub.values()) - 1.0) < 0.02

    demo = mod.build_app()
    assert demo is not None
