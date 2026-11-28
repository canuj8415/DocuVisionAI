"""End-to-end UI test with the real pipeline. Lives in its own file (named so pytest runs it FIRST) because the child
process loads PyTorch + PaddleOCR and needs memory that the other app tests' parent process would already be holding."""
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


def _sample():
    for d in (settings.DATA / "synthetic" / "test", settings.DATA / "test"):
        for f in sorted(d.rglob("*")) if d.exists() else []:
            if f.suffix.lower() in settings.ALLOWED_EXT:
                return f
    return None


def _clean_child_env():
    """The parent test process imports modules.ocr_engine, which sets OMP_NUM_THREADS / FLAGS_* for PaddleOCR. Inherited
    by a child that imports PyTorch FIRST, these cause a native access violation (MKL/OpenMP clash), so strip them."""
    env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS" and not k.startswith(("FLAGS_", "PADDLE_PDX"))}
    env["DOCUVISION_E2E"] = "1"
    return env


@pytest.mark.skipif(not (ROOT / "modules" / "pipeline.py").exists()
                    or _sample() is None, reason="pipeline or sample documents missing")
def test_end_to_end():
    """Runs the real pipeline in a child pytest so a native crash (PaddleOCR/oneDNN access violation, exit 0xC0000005)
    fails this test only. That native crash is intermittent on this machine (it never reproduces when the same child is
    started from a light parent), so a native-crash exit is retried ONCE; any ordinary test failure is not retried."""
    env = _clean_child_env()
    env["PYTHONFAULTHANDLER"] = "1"
    cmd = [sys.executable, "-m", "pytest", __file__, "-q", "-k", "e2e_inner", "-p", "no:cacheprovider"]
    for attempt in (1, 2):
        proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
        if proc.returncode != 3221225477 or attempt == 2:  # 0xC0000005 = Windows access violation
            break
    out = proc.stdout + proc.stderr
    k = out.find("Windows fatal exception")
    errs = [ln for ln in out.splitlines() if ("Error" in ln or "Exception" in ln or "assert" in ln) and "Warning" not in ln]
    detail = out[k:k + 1500] if k >= 0 else ("\n").join(errs[-25:])
    assert proc.returncode == 0, f"exit {proc.returncode} (attempt {attempt})\n{detail}"


@pytest.mark.skipif(os.environ.get("DOCUVISION_E2E") != "1", reason="run via test_end_to_end")
def test_e2e_inner():
    """Runs the exact helper the UI uses, then the page renderers with the real result in session state."""
    from modules.pipeline import DocumentPipeline
    from ui import helpers

    sample = _sample()
    pipe = DocumentPipeline(device="auto")
    res = helpers.process_bytes(pipe, sample.read_bytes(), sample.name)
    assert res["category"] in settings.CATEGORIES
    assert not helpers._TMP_ROOT.exists() or not list(helpers._TMP_ROOT.iterdir()), "temp file not deleted"
    other = next(c for c in settings.CATEGORIES if c != res["category"])
    res2 = helpers.process_bytes(pipe, sample.read_bytes(), sample.name, category_override=other)
    assert res2["category"] == other and set(res2["fields"]) == set(settings.FIELDS[other])

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.session_state["result"] = res
    at.session_state["fields"] = dict(res["fields"])
    at.session_state["line_items"] = list(res["items"])
    at.session_state["file_bytes"], at.session_state["file_name"] = sample.read_bytes(), sample.name
    at.run()
    for page in PAGES[2:]:
        at.sidebar.radio(key="nav").set_value(page).run()
        assert not at.exception, (page, at.exception)
