"""Module-level tests for preprocessing, model definitions, reading order and extraction.
Run: venv\\Scripts\\python -m pytest tests -q
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import FIELDS, NOT_FOUND  # noqa: E402
from modules.preprocessing.preprocess import (DocumentLoadError, estimate_skew, load_document,  # noqa: E402
                                              preprocess_page, rotate)


def text_page(h=800, w=600):
    img = np.full((h, w, 3), 255, np.uint8)
    for k, y in enumerate(range(60, h - 60, 40)):
        cv2.putText(img, f"Line {k} of a test document page", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return img


# ------------------------------------------------------------------ upload / PDF / preprocessing
def test_load_png_and_pdf(tmp_path):
    import fitz
    img = text_page()
    p = tmp_path / "a.png"; cv2.imwrite(str(p), img)
    assert load_document(p)[0].shape == img.shape
    pdf = tmp_path / "m.pdf"
    doc = fitz.open()
    for _ in range(3):
        page = doc.new_page(); page.insert_text((72, 72), "Invoice No: 123")
    doc.save(pdf); doc.close()
    pages = load_document(pdf)
    assert len(pages) == 3 and pages[0].ndim == 3


@pytest.mark.parametrize("name,content", [("x.txt", b"hello"), ("x.docx", b"PK..."), ("empty.png", b""),
                                          ("bad.pdf", b"%PDF-1.4 truncated"), ("bad.jpg", b"notanimage")])
def test_bad_inputs_raise_friendly_error(tmp_path, name, content):
    p = tmp_path / name; p.write_bytes(content)
    with pytest.raises(DocumentLoadError):
        load_document(p)


def test_preprocess_outputs_and_deskew():
    img = text_page()
    rot = rotate(img, 6.0)
    ang = estimate_skew(cv2.cvtColor(rot, cv2.COLOR_RGB2GRAY))
    assert abs(ang + 6.0) <= 1.0  # rotate(+6) must be undone by -6 (sign matters)
    out = preprocess_page(rot)
    assert out["gray"].ndim == 2 and out["binary"].dtype == np.uint8
    assert set(np.unique(out["binary"])) <= {0, 255}
    from modules.preprocessing.preprocess import to_gray
    assert abs(estimate_skew(to_gray(out["rgb"]))) <= 0.5  # the page really ends up straight


# ------------------------------------------------------------------ model definitions (shape tests)
def test_unet_shapes_and_dice():
    from modules.layout.unet import UNet, dice_loss
    m = UNet(1, 5, 8)
    y = m(torch.rand(2, 1, 64, 64))
    assert y.shape == (2, 5, 64, 64)
    t = torch.randint(0, 5, (2, 64, 64))
    assert 0 <= dice_loss(y, t, 5).item() <= 1


def test_vae_forward_loss_and_marking():
    from modules.vae.vae import ConvVAE, mark_synthetic, vae_loss
    m = ConvVAE(8)
    x = torch.rand(3, 1, 64, 64)
    r, mu, lv = m(x)
    assert r.shape == x.shape and mu.shape == (3, 8)
    loss, bce, kl = vae_loss(r, x, mu, lv)
    assert loss.item() > 0 and kl.item() >= 0
    marked = mark_synthetic((x[0, 0].numpy() * 255).astype(np.uint8))
    assert marked.shape == (64, 64, 3) and (marked[0, -1] == [220, 38, 38]).all()  # red banner


def test_classifier_builders():
    from modules.classification.classifier import build_classifier
    for arch in ("simplecnn", "resnet18", "googlenet"):
        m = build_classifier(arch, pretrained=False).eval()
        assert m(torch.rand(1, 3, 224, 224)).shape == (1, 3)


# ------------------------------------------------------------------ reading order
def test_reading_order_metrics_and_baseline():
    from modules.reading_order.model import (ReadingOrderTransformer, box_features, pairwise_rank_loss,
                                             sequence_metrics, xy_sort_baseline)
    boxes = np.array([[10, 10, 100, 30], [120, 12, 200, 30], [10, 50, 100, 70]], np.float32)
    assert list(xy_sort_baseline(boxes)) == [0, 1, 2]
    assert sequence_metrics(np.array([0, 1, 2]), 3) == {"exact": 1.0, "position_acc": 1.0, "kendall_tau": 1.0}
    assert sequence_metrics(np.array([2, 1, 0]), 3)["kendall_tau"] == -1.0
    f = torch.from_numpy(box_features(boxes, 300, 300))[None]
    m = ReadingOrderTransformer(32, 2, 1)
    s = m(f, torch.zeros(1, 3, dtype=torch.bool))
    loss = pairwise_rank_loss(s, torch.tensor([[0., 1., 2.]]), torch.zeros(1, 3, dtype=torch.bool))
    loss.backward()
    assert s.shape == (1, 3) and loss.item() > 0


def test_reading_order_permutation_equivariance():
    from modules.reading_order.model import ReadingOrderTransformer, box_features
    torch.manual_seed(0)
    m = ReadingOrderTransformer(32, 2, 2, dropout=0.0).eval()
    b = np.random.default_rng(0).uniform(0, 500, (6, 4)).astype(np.float32)
    b[:, 2:] = b[:, :2] + 40
    perm = np.random.default_rng(1).permutation(6)
    s1 = m(torch.from_numpy(box_features(b, 600, 600))[None])[0].detach().numpy()
    s2 = m(torch.from_numpy(box_features(b[perm], 600, 600))[None])[0].detach().numpy()
    assert np.allclose(s1[perm], s2, atol=1e-5)  # no positional leak: order comes from geometry only


def test_synthetic_layout_generator():
    from modules.reading_order.synthetic_layouts import generate_page
    b, w, h = generate_page(np.random.default_rng(0))
    assert b.ndim == 2 and b.shape[1] == 4 and len(b) >= 2
    assert (b[:, 2] >= b[:, 0]).all() and (b[:, 3] >= b[:, 1]).all()


# ------------------------------------------------------------------ extraction (rules + regex; NER disabled for speed)
def lines(texts):
    return [{"text": t, "bbox": [10, 30 * i, 400, 30 * i + 20], "conf": 0.99, "page": 0} for i, t in enumerate(texts)]


def test_form_extraction():
    from modules.extraction.extractor import FieldExtractor
    ex = FieldExtractor(use_ner=False)
    r = ex.extract(lines(["APPLICATION FORM", "Full Name: Riya Sharma", "Email: riya.s@example.com",
                          "Phone: +91 98765 43210", "Address: 12 Lake Road, Dehradun"]), "Application Form")
    assert r["fields"] == {"Name": "Riya Sharma", "Email": "riya.s@example.com",
                           "Phone Number": "+91 98765 43210", "Address": "12 Lake Road, Dehradun"}


def test_invoice_extraction_and_items():
    from modules.extraction.extractor import FieldExtractor
    ex = FieldExtractor(use_ner=False)
    r = ex.extract(lines(["ACME SUPPLIES", "Invoice No: INV-2041", "Date: 12/03/2025", "Bill To: Northwind Traders",
                          "Description Qty Price Amount", "Blue Pen 2 4.00 8.00", "Notebook A4 3 2.50 7.50",
                          "Subtotal 15.50", "Tax 1.55", "Total 17.05"]), "Invoice")
    assert r["fields"]["Invoice Number"] == "INV-2041"
    assert r["fields"]["Date"] == "12/03/2025"
    assert r["fields"]["Customer Name"] == "Northwind Traders"
    assert r["fields"]["Total Amount"] == "17.05"
    assert [i["description"] for i in r["items"]] == ["Blue Pen", "Notebook A4"]
    assert r["items"][0]["quantity"] == "2" and r["items"][0]["price"] == "8.00"


def test_missing_fields_are_not_found_never_invented():
    from modules.extraction.extractor import FieldExtractor
    ex = FieldExtractor(use_ner=False)
    r = ex.extract(lines(["Some unrelated text", "nothing useful here"]), "Receipt")
    assert set(r["fields"]) == set(FIELDS["Receipt"])
    assert r["fields"]["Date"] == NOT_FOUND and r["fields"]["Total Amount"] == NOT_FOUND
    r2 = ex.extract([], "Application Form")
    assert all(v == NOT_FOUND for v in r2["fields"].values())


def test_ocr_engine_rebuilds_predictor_once_after_runtime_error():
    """Regression: Paddle predictors reused across Streamlit reruns raised 'Unknown exception'."""
    from modules.ocr.ocr_engine import OCREngine
    eng = object.__new__(OCREngine)
    calls = {"read": 0, "build": 0}

    def fake_read(rgb, min_conf):
        calls["read"] += 1
        if calls["read"] == 1:
            raise RuntimeError("Unknown exception")
        return [{"text": "ok", "bbox": [0, 0, 1, 1], "conf": 1.0}]
    eng._read = fake_read
    eng._build = lambda: calls.__setitem__("build", calls["build"] + 1)
    assert eng.read(np.zeros((4, 4, 3), np.uint8))[0]["text"] == "ok"
    assert calls == {"read": 2, "build": 1}
