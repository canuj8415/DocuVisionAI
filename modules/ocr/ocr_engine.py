"""PaddleOCR wrapper (text detection DBNet + CRNN/SVTR recognition, pretrained, run locally on CPU).

Supports both the PaddleOCR 2.x (`ocr.ocr`) and 3.x (`ocr.predict`) APIs. Returns only what
the OCR engine actually read - nothing is invented. Lines below `min_conf` (default 0.3) are dropped;
the remaining lines carry their `conf` value so the UI can show it.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")  # no network check at start-up
# Verified on this machine (paddlepaddle 3.1.1, Windows): the new PIR executor + oneDNN raises
# "ConvertPirAttribute2RuntimeAttribute not support", and the non-oneDNN path segfaults (MKL vsAdd).
# The legacy executor with oneDNN is stable and ~5x faster. Must be set before paddle is imported.
os.environ.setdefault("FLAGS_enable_pir_api", "0")
os.environ.setdefault("OMP_NUM_THREADS", "4")


def _poly_to_bbox(poly) -> list[float]:
    p = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]


class OCREngine:
    def __init__(self, lang: str = "en"):
        import paddleocr
        self.lang = lang
        self.version = str(getattr(paddleocr, "__version__", "3"))
        self.major = int(self.version.split(".")[0]) if self.version[0].isdigit() else 3
        self._build()

    def _build(self):
        from paddleocr import PaddleOCR
        lang = self.lang
        if self.major >= 3:
            # PP-OCRv5 mobile det + English mobile rec: fast on CPU, accurate on printed documents
            self.ocr = PaddleOCR(lang=lang, use_doc_orientation_classify=False, use_doc_unwarping=False,
                                 use_textline_orientation=False, device="cpu", enable_mkldnn=True, cpu_threads=4,
                                 text_detection_model_name="PP-OCRv5_mobile_det",
                                 text_recognition_model_name="en_PP-OCRv5_mobile_rec")
        else:
            self.ocr = PaddleOCR(use_angle_cls=False, lang=lang, show_log=False)

    def read(self, rgb: np.ndarray, min_conf: float = 0.3) -> list[dict]:
        try:
            return self._read(rgb, min_conf)
        except RuntimeError:
            # Verified failure: inside Streamlit's script-runner threads, a Paddle predictor reused for a later
            # document can raise "RuntimeError: Unknown exception" (Paddle-internal state). Rebuilding the
            # predictor and retrying once fixes it; a second failure propagates as a real error.
            self._build()
            return self._read(rgb, min_conf)

    def _read(self, rgb: np.ndarray, min_conf: float) -> list[dict]:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR)
        out = []
        if self.major >= 3:
            for r in self.ocr.predict(bgr) or []:
                texts, scores = r["rec_texts"], r["rec_scores"]
                polys = r.get("rec_polys", r.get("dt_polys"))
                for t, s, p in zip(texts, scores, polys):
                    if t and t.strip() and s >= min_conf:
                        out.append({"text": t.strip(), "bbox": _poly_to_bbox(p), "conf": float(s)})
        else:
            res = self.ocr.ocr(bgr, cls=False)
            for line in (res[0] if res and res[0] else []):
                poly, (t, s) = line
                if t and t.strip() and s >= min_conf:
                    out.append({"text": t.strip(), "bbox": _poly_to_bbox(poly), "conf": float(s)})
        return out
