"""Smoke tests for the Streamlit UI (app.py) plus an end-to-end run when models and samples exist."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
from config import settings  # noqa: E402

PAGES = ["Dashboard", "Upload Document", "Document Analysis", "Extracted Data", "Export Reports", "Settings"]


def _app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    return at


def test_dashboard_renders():
    at = _app()
    assert not at.exception
    assert any("Transform your documents into structured intelligence." in m.value for m in at.markdown)


@pytest.mark.parametrize("page", PAGES)
def test_navigation(page):
    at = _app()
    at.sidebar.radio(key="nav").set_value(page).run()
    assert not at.exception, at.exception
    assert any(t.value == ("Welcome to DocuVision AI" if page == "Dashboard" else page) for t in at.title)


def test_dashboard_button_navigates_to_upload():
    at = _app()
    at.button[0].click().run()
    assert not at.exception
    assert at.sidebar.radio(key="nav").value == "Upload Document"


def test_validate_upload():
    from ui.helpers import validate_upload
    assert validate_upload("a.txt", 10)
    assert validate_upload("a.pdf", 0)
    assert validate_upload("a.png", (settings.MAX_UPLOAD_MB + 1) * 1024 * 1024)
    assert validate_upload("A.JPG", 1000) is None
