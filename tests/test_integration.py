"""Integration tests: the full pipeline (all models + OCR + extraction) on held-out synthetic
documents, multi-page PDFs and corrupted/unsupported files. Checks the interface contract.
Slow (~1 min). Run: venv\\Scripts\\python -m pytest tests/test_integration.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import settings as S  # noqa: E402

EDGE = ROOT / "data" / "synthetic" / "edge_cases"
TEST = ROOT / "data" / "synthetic" / "test"
needs_models = pytest.mark.skipif(not all(Path(p).exists() for p in (S.CLS_CKPT, S.DET_CKPT, S.SEG_CKPT, S.RO_CKPT)),
                                  reason="trained checkpoints missing")


@pytest.fixture(scope="module")
def pipe():
    from modules.pipeline import DocumentPipeline
    return DocumentPipeline()


@needs_models
def test_contract_on_synthetic_invoice(pipe):
    gt = [d for d in json.loads((TEST / "ground_truth.json").read_text()) if d["category"] == "Invoice"][0]
    progress = []
    r = pipe.process(TEST / gt["file"], progress=lambda f, m: progress.append(f))
    for k in ("filename", "num_pages", "category", "predicted_category", "category_confidence", "category_probs",
              "fields", "field_sources", "items", "pages", "runtime", "memory", "warnings"):
        assert k in r, k
    assert progress[-1] == 1.0 and progress == sorted(progress)
    assert set(r["fields"]) == set(S.FIELDS[r["category"]])
    assert abs(sum(r["category_probs"].values()) - 1) < 1e-3
    p = r["pages"][0]
    h, w = p["analysis"].shape[:2]
    assert p["seg_mask"].shape == (h, w) and p["layout_vis"].shape == p["analysis"].shape
    assert len(p["ocr"]) > 5 and sorted(o["order"] for o in p["ocr"]) == list(range(len(p["ocr"])))
    assert all(set(b) == {"bbox", "label", "score"} for b in p["layout"])
    assert not any("model not loaded" in w for w in r["warnings"]), r["warnings"]


@needs_models
def test_values_are_copied_from_ocr_text(pipe):
    """No fabricated values: every extracted field value must appear in the OCR text."""
    gt = [d for d in json.loads((TEST / "ground_truth.json").read_text()) if d["category"] == "Application Form"][0]
    r = pipe.process(TEST / gt["file"])
    text = " ".join(o["text"] for p in r["pages"] for o in p["ocr"])
    for f, v in r["fields"].items():
        if v != S.NOT_FOUND:
            assert v in text, (f, v)


@needs_models
def test_category_override(pipe):
    f = sorted(TEST.glob("*.png"))[0]
    r = pipe.process(f, category_override="Receipt")
    assert r["category"] == "Receipt" and set(r["fields"]) == set(S.FIELDS["Receipt"])


@needs_models
def test_multipage_pdf(pipe):
    r = pipe.process(EDGE / "multipage.pdf")
    assert r["num_pages"] == 3 and len(r["pages"]) == 3
    assert {o["page"] for p in r["pages"] for o in p["ocr"]} == {0, 1, 2}  # page association preserved


@pytest.mark.parametrize("name", ["sample.txt", "sample.docx", "corrupted.pdf", "empty.png"])
def test_bad_files_give_friendly_errors(pipe, name):
    from modules.pipeline import DocumentError
    with pytest.raises(DocumentError):
        pipe.process(EDGE / name)


@needs_models
def test_rotated_document_is_deskewed(pipe):
    r = pipe.process(EDGE / "rotated_receipt.png")
    assert abs(r["pages"][0]["skew_angle"]) >= 3
    assert np.isfinite(r["runtime"]["total"])
