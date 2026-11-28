"""End-to-end DocuVision AI pipeline: load -> preprocess -> classify -> layout detection ->
segmentation -> OCR -> reading order -> information extraction.

Every stage uses a real trained/pretrained model. If a checkpoint is missing, that stage is
skipped and a warning is returned - no placeholder predictions are ever produced.
Coordinates of layout boxes, masks, OCR boxes and field boxes refer to the *analysis image*
(the resized + deskewed page, `PageResult["analysis"]`).
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

from config import settings as S
from modules.preprocessing.preprocess import DocumentLoadError, load_document, preprocess_page


class DocumentError(Exception):
    """User-facing processing error (message is safe to show in the UI)."""


def pick_device(device="auto") -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class DocumentPipeline:
    def __init__(self, device: str = "auto", det_thresh: float = S.DET_SCORE_THRESH, use_ner: bool = True):
        self.device = pick_device(device)
        self.det_thresh = det_thresh
        self.use_ner = use_ner
        self._cls = self._det = self._seg = self._ocr = self._ro = self._ext = None
        self.load_errors: dict[str, str] = {}

    # --------------------------------------------------------------- lazy loaders
    def _load(self, name, fn):
        if getattr(self, name) is None and name not in self.load_errors:
            try:
                setattr(self, name, fn())
            except FileNotFoundError:
                self.load_errors[name] = "checkpoint not found (model not trained yet)"
            except Exception as e:  # keep the app alive, report the reason
                self.load_errors[name] = f"{type(e).__name__}: {e}"
        return getattr(self, name)

    @property
    def classifier(self):
        from modules.classification.classifier import DocClassifier
        return self._load("_cls", lambda: DocClassifier(S.CLS_CKPT, self.device))

    @property
    def detector(self):
        from modules.layout.layout_models import LayoutDetector
        det = self._load("_det", lambda: LayoutDetector(S.DET_CKPT, self.device, self.det_thresh))
        if det is not None:
            det.score_thresh = self.det_thresh
        return det

    @property
    def segmenter(self):
        from modules.layout.layout_models import Segmenter
        return self._load("_seg", lambda: Segmenter(S.SEG_CKPT, self.device))

    @property
    def ocr(self):
        from modules.ocr.ocr_engine import OCREngine
        return self._load("_ocr", OCREngine)

    @property
    def reading_order(self):
        from modules.reading_order.model import ReadingOrderPredictor
        return self._load("_ro", lambda: ReadingOrderPredictor(S.RO_CKPT, self.device))

    @property
    def extractor(self):
        from modules.extraction.extractor import FieldExtractor
        return self._load("_ext", lambda: FieldExtractor(self.use_ner, 0 if self.device == "cuda" else -1))

    def model_status(self) -> dict:
        return {
            "device": self.device,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "checkpoints": {k: Path(p).exists() for k, p in {
                "classifier (ResNet-18)": S.CLS_CKPT, "layout detector (Faster R-CNN)": S.DET_CKPT,
                "segmenter (U-Net)": S.SEG_CKPT, "reading order (Transformer)": S.RO_CKPT,
                "VAE": S.VAE_CKPT}.items()},
            "load_errors": dict(self.load_errors),
        }

    # --------------------------------------------------------------- main entry
    def process(self, path, progress=None, category_override: str | None = None) -> dict:
        from modules.layout.layout_models import Segmenter, draw_boxes
        prog = progress or (lambda f, m: None)
        t = {}
        t0 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        warnings: list[str] = []
        if category_override and category_override not in S.CATEGORIES:
            raise DocumentError(f"Unknown category '{category_override}'. Choose one of: {', '.join(S.CATEGORIES)}.")
        prog(0.02, "Loading document")
        try:
            raw_pages = load_document(path)
        except DocumentLoadError as e:
            raise DocumentError(str(e)) from e
        t["load"] = time.perf_counter() - t0
        if str(path).lower().endswith(".pdf"):
            from modules.preprocessing.preprocess import pdf_page_count
            total = pdf_page_count(path)
            if total > len(raw_pages):
                warnings.append(f"Only the first {len(raw_pages)} of {total} PDF pages were analysed.")

        pages, probs_all = [], []
        stage = {k: 0.0 for k in ("preprocess", "classify", "layout", "segment", "ocr", "reading_order")}
        n = len(raw_pages)
        for i, raw in enumerate(raw_pages):
            base, step = 0.05 + 0.8 * i / n, 0.8 / n
            prog(base, f"Page {i + 1}/{n}: preprocessing")
            s = time.perf_counter()
            pp = preprocess_page(raw)
            rgb = pp["rgb"]
            h, w = rgb.shape[:2]
            stage["preprocess"] += time.perf_counter() - s

            prog(base + step * 0.15, f"Page {i + 1}/{n}: classifying")
            s = time.perf_counter()
            if self.classifier is not None:
                probs_all.append(self.classifier.predict(rgb)["probs"])
            stage["classify"] += time.perf_counter() - s

            prog(base + step * 0.3, f"Page {i + 1}/{n}: detecting layout")
            s = time.perf_counter()
            layout = self.detector.predict(rgb) if self.detector is not None else []
            stage["layout"] += time.perf_counter() - s

            prog(base + step * 0.45, f"Page {i + 1}/{n}: segmenting regions")
            s = time.perf_counter()
            if self.segmenter is not None:
                mask = self.segmenter.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
                seg_vis = Segmenter.overlay(rgb, mask)
            else:
                mask, seg_vis = np.zeros((h, w), np.uint8), rgb.copy()
            stage["segment"] += time.perf_counter() - s

            prog(base + step * 0.6, f"Page {i + 1}/{n}: reading text (OCR)")
            s = time.perf_counter()
            ocr = self.ocr.read(rgb) if self.ocr is not None else []
            stage["ocr"] += time.perf_counter() - s
            if not ocr:
                warnings.append(f"Page {i + 1}: no readable text detected.")

            prog(base + step * 0.85, f"Page {i + 1}/{n}: ordering text")
            s = time.perf_counter()
            if ocr and self.reading_order is not None:
                order = self.reading_order.predict([o["bbox"] for o in ocr], w, h)
                ocr = [dict(ocr[k], order=r, page=i) for r, k in enumerate(order)]
            else:
                ocr = [dict(o, order=r, page=i) for r, o in enumerate(ocr)]
            stage["reading_order"] += time.perf_counter() - s

            pages.append({
                "index": i, "original": raw, "analysis": rgb, "preprocessed": pp["gray"],
                "binary": pp["binary"], "skew_angle": pp["skew_angle"], "layout": layout,
                "layout_vis": draw_boxes(rgb, layout), "seg_mask": mask, "seg_vis": seg_vis,
                "ocr": ocr, "text": "\n".join(o["text"] for o in ocr), "fields_vis": rgb.copy()})
        t.update(stage)

        # ---- classification (probabilities averaged over pages)
        if probs_all:
            avg = {c: float(np.mean([p[c] for p in probs_all])) for c in S.CATEGORIES}
            predicted = max(avg, key=avg.get)
        else:
            avg, predicted = {c: 0.0 for c in S.CATEGORIES}, None
            warnings.append("Classifier unavailable: please choose the category manually.")
        category = category_override or predicted or S.CATEGORIES[0]

        # ---- extraction
        prog(0.9, "Extracting information")
        s = time.perf_counter()
        all_lines = [o for p in pages for o in p["ocr"]]
        if self.extractor is not None:
            ext = self.extractor.extract(all_lines, category)
            if not ext["ner_available"]:
                warnings.append("Transformer NER model unavailable; used rules/regex only.")
        else:
            ext = {"fields": {f: S.NOT_FOUND for f in S.FIELDS[category]}, "items": [],
                   "sources": {f: {"page": None, "bbox": None, "method": None} for f in S.FIELDS[category]}}
        for f, src in ext["sources"].items():
            if src.get("bbox") is not None:
                x0, y0, x1, y1 = map(int, src["bbox"])
                img = pages[src["page"]]["fields_vis"]
                cv2.rectangle(img, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), (59, 130, 246), 3)
                cv2.putText(img, f, (x0, max(12, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (59, 130, 246), 1, cv2.LINE_AA)
        t["extract"] = time.perf_counter() - s
        t["total"] = time.perf_counter() - t0
        names = {"_cls": "Document classifier", "_det": "Layout detector", "_seg": "Segmentation model", "_ocr": "OCR engine",
                 "_ro": "Reading-order model", "_ext": "Field extractor"}
        for name, err in self.load_errors.items():
            warnings.append(f"{names.get(name, name)} not loaded ({err}). Restart the app after fixing it.")
        if self.reading_order is not None and getattr(self.reading_order, "load_error", None):
            warnings.append(f"Reading-order checkpoint could not be loaded ({self.reading_order.load_error}); "
                            "used the line heuristic instead.")
        prog(1.0, "Done")
        return {
            "filename": Path(path).name, "num_pages": n, "category": category,
            "predicted_category": predicted, "category_confidence": avg.get(predicted, 0.0) if predicted else 0.0,
            "category_probs": avg, "fields": ext["fields"], "field_sources": ext["sources"],
            "items": ext["items"], "pages": pages, "runtime": {k: round(v, 3) for k, v in t.items()},
            "memory": {"gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch.cuda.is_available() else None,
                       "rss_mb": round(psutil.Process().memory_info().rss / 2**20, 1)},
            "reading_order_method": self.reading_order.method if self.reading_order is not None else None,
            "warnings": warnings,
        }
