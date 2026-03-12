"""Static docs site must not overclaim capabilities."""

from pathlib import Path

from pipeline.utils import get_project_root


def test_index_html_no_overclaims():
    html = (get_project_root() / "docs" / "index.html").read_text()
    forbidden = [
        "Seven free signal",
        "subscriber adds ahead of official",
    ]
    for phrase in forbidden:
        assert phrase not in html, f"overclaim still present: {phrase!r}"


def test_index_html_has_ablation_baseline_column():
    html = (get_project_root() / "docs" / "index.html").read_text()
    assert 'id="tbl-baseline-mape"' in html
    assert "baseline often beats alt-only" in html.lower() or "Baseline (lags" in html


def test_features_module_docstring_no_unimplemented_claims():
    from pipeline import features

    doc = features.__doc__ or ""
    forbidden = ["search-to-stream", "implied_views", "cross_correlation"]
    for phrase in forbidden:
        assert phrase.lower() not in doc.lower(), f"unimplemented claim in features doc: {phrase!r}"
