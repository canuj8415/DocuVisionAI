import io

import pymupdf as fitz
from openpyxl import load_workbook

from config.settings import NOT_FOUND
from modules.export.exporter import to_excel_bytes, to_pdf_bytes

RECORD = {"filename": "invoice_01.png", "category": "Invoice", "num_pages": 1,
          "generated_at": "2026-11-22 10:00:00",
          "fields": {"Invoice Number": "INV-2025-0042", "Customer Name": "Mira Testwood",
                     "Date": "12 Mar 2025", "Total Amount": "$1,234.56"},
          "items": [{"description": "Consulting services " * 8, "quantity": "2", "price": "$600.00"}]}


def _cells(data):
    wb = load_workbook(io.BytesIO(data))
    return wb, {str(c.value) for ws in wb for row in ws.iter_rows() for c in row if c.value is not None}


def test_excel_contains_category_and_fields():
    wb, cells = _cells(to_excel_bytes(RECORD))
    assert wb.sheetnames == ["Summary", "Items"]
    assert "Invoice" in cells
    assert set(RECORD["fields"].values()) <= cells
    assert "$600.00" in cells


def test_pdf_opens_and_has_category():
    data = to_pdf_bytes(RECORD)
    assert data.startswith(b"%PDF")
    text = "".join(p.get_text() for p in fitz.open(stream=data, filetype="pdf"))
    assert "Invoice" in text and "INV-2025-0042" in text


def test_empty_items_and_missing_fields():
    rec = {"filename": "r.png", "category": "Receipt", "fields": {"Shop Name": ""}, "items": [], "num_pages": 1}
    wb, cells = _cells(to_excel_bytes(rec))
    assert wb.sheetnames == ["Summary"] and NOT_FOUND in cells
    text = fitz.open(stream=to_pdf_bytes(rec), filetype="pdf")[0].get_text()
    assert NOT_FOUND in text and "Receipt" in text


def test_unicode():
    rec = dict(RECORD, fields={**RECORD["fields"], "Customer Name": "Zoë Müller – 東京 & <Co>"})
    _, cells = _cells(to_excel_bytes(rec))
    assert "Zoë Müller – 東京 & <Co>" in cells
    text = fitz.open(stream=to_pdf_bytes(rec), filetype="pdf")[0].get_text()
    assert "Zoë Müller" in text and "&" in text
