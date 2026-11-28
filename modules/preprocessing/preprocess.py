"""Document loading (PDF / image) and OpenCV preprocessing.

Steps (each is a small pure function so it can be unit-tested and explained):
  resize -> grayscale -> denoise -> contrast enhancement (CLAHE) -> skew correction
  -> adaptive thresholding -> normalisation to [0,1] (for models that need it)
"""
from __future__ import annotations

from pathlib import Path

import cv2
import fitz  # PyMuPDF
import numpy as np

from config.settings import ALLOWED_EXT, MAX_SIDE, MAX_UPLOAD_MB, PDF_DPI


class DocumentLoadError(Exception):
    """Raised with a user-friendly message when a file cannot be read."""


def load_document(path: str | Path, dpi: int = PDF_DPI, max_pages: int = 20) -> list[np.ndarray]:
    """Return a list of RGB uint8 page images (PDFs: the first `max_pages` pages; see `pdf_page_count`)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in ALLOWED_EXT:
        raise DocumentLoadError(f"Unsupported file format '{ext or 'none'}'. Please upload a PDF, JPG, JPEG or PNG file.")
    if not path.exists() or path.stat().st_size == 0:
        raise DocumentLoadError("The file is empty or missing. Please upload a valid document.")
    if path.stat().st_size > MAX_UPLOAD_MB * 1024 * 1024:
        raise DocumentLoadError(f"The file is larger than {MAX_UPLOAD_MB} MB.")
    if ext == ".pdf":
        try:
            doc = fitz.open(path)
        except Exception as e:  # corrupted / not a PDF
            raise DocumentLoadError("This PDF appears to be corrupted and could not be opened.") from e
        try:
            if doc.page_count == 0:
                raise DocumentLoadError("The PDF has no pages.")
            pages = []
            for i in range(min(doc.page_count, max_pages)):
                try:
                    pix = doc[i].get_pixmap(dpi=dpi, alpha=False)
                except Exception as e:
                    raise DocumentLoadError(f"Page {i + 1} of the PDF could not be rendered (file may be damaged).") from e
                img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
                pages.append(img[..., :3].copy() if pix.n >= 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB))
            return pages
        finally:
            doc.close()
    data = np.fromfile(str(path), dtype=np.uint8)  # np.fromfile handles non-ASCII Windows paths
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise DocumentLoadError("The image could not be decoded. The file may be corrupted.")
    if img.dtype != np.uint8:  # 16-bit PNG/TIFF-like data
        img = (img / 257).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:  # transparent PNG: composite on white (transparent pixels are often RGB=0 = black)
        a = img[..., 3:4].astype(np.float32) / 255.0
        img = (img[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
    return [cv2.cvtColor(img, cv2.COLOR_BGR2RGB)]


def pdf_page_count(path) -> int:
    """Total number of pages of a PDF (0 if it cannot be opened)."""
    try:
        with fitz.open(path) as d:
            return d.page_count
    except Exception:
        return 0


def resize_max_side(img: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def denoise(gray: np.ndarray) -> np.ndarray:
    # Non-local means keeps character edges better than a Gaussian blur.
    return cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)


def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def threshold(gray: np.ndarray) -> np.ndarray:
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)


def normalize(gray: np.ndarray) -> np.ndarray:
    return gray.astype(np.float32) / 255.0


def estimate_skew(gray: np.ndarray, max_angle: float = 15.0) -> float:
    """Estimate text skew (degrees) by a projection-profile search: rotate the binarised
    page over candidate angles and keep the angle whose row-sum profile has the highest
    variance (text lines become sharp horizontal bands)."""
    small = resize_max_side(gray, 1000)
    binv = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    if binv.mean() < 1:  # blank page
        return 0.0
    best, best_score = 0.0, -1.0
    h, w = binv.shape
    for a in np.arange(-max_angle, max_angle + 0.01, 0.5):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        rot = cv2.warpAffine(binv, M, (w, h), flags=cv2.INTER_NEAREST)
        score = np.var(rot.sum(axis=1).astype(np.float64))
        if score > best_score:
            best, best_score = a, score
    return float(best)


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.25:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    border = (255, 255, 255) if img.ndim == 3 else 255
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)


def preprocess_page(rgb: np.ndarray, deskew: bool = True) -> dict:
    """Full preprocessing chain. Returns the deskewed RGB page (used by the models),
    the cleaned grayscale page and the binary page."""
    rgb = resize_max_side(rgb)
    gray = to_gray(rgb)
    angle = estimate_skew(gray) if deskew else 0.0
    if abs(angle) >= 0.25:
        rgb = rotate(rgb, angle)
        gray = to_gray(rgb)
    clean = enhance_contrast(denoise(gray))
    return {"rgb": rgb, "gray": clean, "binary": threshold(clean), "skew_angle": angle}
