"""Tests for the simple skills dictionary."""

from scripts.skills import extract_skills


def test_finds_known_skills():
    """Known skills should be returned in canonical form."""
    assert {"Python", "SQL", "Pandas"}.issubset(extract_skills("Python, SQL and Pandas"))


def test_skill_matching_ignores_case():
    """Skill matching should work regardless of letter case."""
    assert "Python" in extract_skills("PYTHON")


def test_java_does_not_match_inside_javascript():
    """Java must require a whole token and not match JavaScript."""
    assert "Java" not in extract_skills("javascript")
