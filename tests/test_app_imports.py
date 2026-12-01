"""Guard against sibling imports that break Streamlit script execution."""

import re
from pathlib import Path


def test_app_files_do_not_import_app_as_a_package():
    """Keep app modules importable when app.py runs as a Streamlit script."""
    app_dir = Path(__file__).resolve().parents[1] / "app"
    forbidden_import = re.compile(r"(?m)^\s*(?:from\s+app\.|import\s+app\.)")

    offenders = [
        path.relative_to(app_dir).as_posix()
        for path in app_dir.rglob("*.py")
        if forbidden_import.search(path.read_text(encoding="utf-8"))
    ]

    assert not offenders, f"Use sibling imports in app/: {offenders}"
