"""README and docs integrity checks."""

from pathlib import Path

from pipeline.utils import get_project_root


def test_readme_links_to_portfolio_writeup():
    readme = (get_project_root() / "README.md").read_text()
    assert "arcsh.github.io/post.html?slug=netflix-alt-data" in readme
    assert "netflix-alt-data" in readme


def test_readme_no_docs_site_claims():
    readme = (get_project_root() / "README.md").read_text()
    assert "docs/index.html" not in readme
    assert "pages.yml" not in readme


def test_features_module_docstring_no_unimplemented_claims():
    from pipeline import features

    doc = features.__doc__ or ""
    forbidden = ["search-to-stream", "implied_views", "cross_correlation"]
    for phrase in forbidden:
        assert phrase.lower() not in doc.lower(), f"unimplemented claim in features doc: {phrase!r}"
