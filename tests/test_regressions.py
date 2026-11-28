"""Regression tests for bugs found by the project review (each test fails on the old code).
Run: venv\\Scripts\\python -m pytest tests/test_regressions.py -q
"""
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import NOT_FOUND  # noqa: E402


def lines(texts):
    return [{"text": t, "bbox": [10, 30 * i, 400, 30 * i + 20], "conf": 0.99, "page": 0} for i, t in enumerate(texts)]


# ------------------------------------------------------------------ extraction regexes
@pytest.mark.parametrize("text,expected", [
    ("Total 12.5", []),                       # was "12" - a value OCR never read
    ("USB 3.0 Cable 12.99", ["12.99"]),       # was ["3", "12.99"]
    ("Total 1,180.00 (18%)", ["1,180.00"]),   # was [..., "18"]
    ("TOTAL E47.20", ["47.20"]),              # "£" misread as a letter; was "20"
    ("Total 48 801,10", ["48 801,10"]),       # space thousands separator; was "801,10"
    ("Rs.317.03", ["317.03"]),
    ("Date 12/03/2025", []),                  # dates are not amounts
])
def test_money_regex(text, expected):
    from modules.extraction.extractor import MONEY_RE
    assert [m.group(0).strip() for m in MONEY_RE.finditer(text)] == expected


@pytest.mark.parametrize("text,is_excluded", [
    ("Headphones 49.99", False), ("Activated Charcoal 5.00", False), ("Cashew Nuts 3.00", False),
    ("Sub-total 10.00", True), ("VAT 1.00", True), ("Thanks!", True), ("Card 5.00", True)])
def test_not_item_word_boundaries(text, is_excluded):
    from modules.extraction.extractor import NOT_ITEM
    assert bool(NOT_ITEM.search(text)) == is_excluded


def test_labels_need_word_boundaries_and_balance_due_is_not_the_total():
    from modules.extraction.extractor import FieldExtractor
    ex = FieldExtractor(use_ner=False)
    r = ex.extract(lines(["QUICK MART", "Hotel Grand 2345 6789", "Total 500.00", "Paid 500.00", "Balance Due 0.00"]), "Receipt")
    assert r["fields"]["Total Amount"] == "500.00"
    f = ex.extract(lines(["Names Listed Below", "Full Name: Riya Sharma"]), "Application Form")["fields"]
    assert f["Name"] == "Riya Sharma" and f["Phone Number"] == NOT_FOUND


def test_item_row_with_leading_row_number_and_inch_marks():
    from modules.extraction.extractor import FieldExtractor
    items = FieldExtractor(use_ner=False)._items([{"text": '1. 12" Marble Lapis Inlay Chess 2,00 each 444,60 889,20 10% 978,12', "page": 0}])
    assert items == [{"description": '12" Marble Lapis Inlay Chess', "quantity": "2,00", "price": "978,12"}]


def test_partially_filled_invoice_keeps_found_fields_and_marks_missing():
    from modules.extraction.extractor import FieldExtractor
    f = FieldExtractor(use_ner=False).extract(lines(["Invoice No: INV-77"]), "Invoice")["fields"]
    assert f["Invoice Number"] == "INV-77"
    assert all(v == NOT_FOUND for k, v in f.items() if k != "Invoice Number")


def test_value_far_below_label_is_not_taken():
    from modules.extraction.extractor import FieldExtractor
    rows = [{"text": "Customer:", "bbox": [10, 10, 120, 30], "conf": 1, "page": 0},
            {"text": "Footer text far away", "bbox": [10, 900, 300, 920], "conf": 1, "page": 0}]
    assert FieldExtractor(use_ner=False).extract(rows, "Invoice")["fields"]["Customer Name"] == NOT_FOUND


# ------------------------------------------------------------------ loading / pipeline guards
def test_transparent_png_is_composited_on_white(tmp_path):
    from modules.preprocessing.preprocess import load_document
    rgba = np.zeros((50, 60, 4), np.uint8)
    rgba[10:20, 10:50] = (0, 0, 0, 255)  # opaque black "text", everything else fully transparent
    p = tmp_path / "t.png"; cv2.imwrite(str(p), rgba)
    page = load_document(p)[0]
    assert page.shape == (50, 60, 3) and page[0, 0].tolist() == [255, 255, 255] and page[15, 20].tolist() == [0, 0, 0]


def test_unknown_category_override_is_a_friendly_error():
    from modules.pipeline import DocumentError, DocumentPipeline
    with pytest.raises(DocumentError):
        DocumentPipeline(device="cpu").process(ROOT / "data" / "synthetic" / "test" / "form_01.png", category_override="Passport")


def test_reading_order_predictor_falls_back_on_corrupt_checkpoint(tmp_path):
    from modules.reading_order.model import ReadingOrderPredictor
    bad = tmp_path / "bad.pt"; bad.write_bytes(b"not a checkpoint")
    p = ReadingOrderPredictor(bad)
    assert p.model is None and p.load_error and "heuristic" in p.method
    assert list(p.predict(np.array([[0, 50, 10, 60], [0, 0, 10, 10]]), 100, 100)) == [1, 0]


# ------------------------------------------------------------------ export
def test_excel_formula_injection_is_neutralised():
    import openpyxl
    from modules.export.exporter import to_excel_bytes
    rec = {"filename": "a.png", "category": "Invoice", "num_pages": 1, "generated_at": "now", "items": [],
           "fields": {"Customer Name": '=HYPERLINK("http://x")', "Total Amount": "-12.50"}}
    vals = [c.value for row in openpyxl.load_workbook(io.BytesIO(to_excel_bytes(rec)))["Summary"].iter_rows() for c in row]
    assert '\'=HYPERLINK("http://x")' in vals and "-12.50" in vals


def test_real_unicode_survives_export():
    import fitz
    import openpyxl
    from modules.export.exporter import to_excel_bytes, to_pdf_bytes
    name = "Zoë Müller – 東京 & <Co>"
    rec = {"filename": "u.png", "category": "Invoice", "num_pages": 1, "generated_at": "now", "items": [],
           "fields": {"Customer Name": name}}
    vals = [c.value for row in openpyxl.load_workbook(io.BytesIO(to_excel_bytes(rec)))["Summary"].iter_rows() for c in row]
    assert name in vals
    text = "".join(p.get_text() for p in fitz.open(stream=to_pdf_bytes(rec), filetype="pdf"))
    assert "Zoë Müller" in text and "<Co>" in text  # CJK glyphs are not in Arial (documented limitation)


# ------------------------------------------------------------------ fundamentals: closed-form optimiser steps
def test_momentum_and_nesterov_closed_form():
    from modules.neural_fundamentals.optimizers import Momentum, Nesterov
    grad = lambda p: (0.5 * float(p["w"][0] ** 2), {"w": p["w"].copy()})  # f = 1/2 w^2, f' = w
    for opt, expected in [(Momentum(0.1, 0.9), [0.9, 0.72]), (Nesterov(0.1, 0.9), [0.9, 0.729])]:
        params = {"w": np.array([1.0])}
        got = []
        for _ in range(2):
            opt.step(params, grad); got.append(float(params["w"][0]))
        assert np.allclose(got, expected), (type(opt).__name__, got)


# ------------------------------------------------------------------ evaluation rules
def test_customer_name_matching_rule():
    sys.path.insert(0, str(ROOT / "experiments"))
    from eval_end_to_end import is_complete_name
    g = "Castro PLC Unit 9678 Box 9664 DPO AP 69387"
    assert is_complete_name("Castro PLC", g)
    assert not is_complete_name("Castro", g) and not is_complete_name("Castro PLC Unit", g)
