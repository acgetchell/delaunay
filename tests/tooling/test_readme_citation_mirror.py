"""Tests for README and CITATION.cff documentation coupling."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
CITATION = ROOT / "CITATION.cff"


def normalize_prose(text: str) -> str:
    """Normalize prose for README/CITATION mirror comparison."""
    text = re.sub(r"\[([^\]]+)\]\[[^\]]+\]", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]", r"\1", text)
    return " ".join(text.split())


def read_readme_introduction_first_paragraph() -> str:
    """Read the first paragraph under the README introduction heading."""
    readme_text = README.read_text(encoding="utf-8")
    match = re.search(
        r"^## .*Introduction\n\n(?P<paragraph>.+?)(?:\n\n)",
        readme_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert match is not None, "README.md must contain an Introduction paragraph"
    return normalize_prose(match.group("paragraph"))


def read_citation_abstract() -> str:
    """Compare the full scalar, including any additional paragraphs."""
    abstract = yaml.safe_load(CITATION.read_text(encoding="utf-8"))["abstract"]
    assert isinstance(abstract, str)
    return normalize_prose(abstract)


def test_citation_abstract_mirrors_readme_introduction_first_paragraph() -> None:
    """CITATION.cff abstract should mirror README.md's Introduction paragraph."""
    assert read_citation_abstract() == read_readme_introduction_first_paragraph()
