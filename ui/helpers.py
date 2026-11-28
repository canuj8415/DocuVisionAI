"""Non-visual helpers: temp-file processing (no permanent storage), export records, system info."""
import atexit
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

from config import settings

# One private temp dir per app process; removed on interpreter exit.
_TMP_ROOT = Path(tempfile.mkdtemp(prefix="docuvision_"))
atexit.register(shutil.rmtree, _TMP_ROOT, ignore_errors=True)


def validate_upload(name: str, size: int):
    """Return an error message, or None if the upload is acceptable."""
    ext = Path(name).suffix.lower()
    if ext not in settings.ALLOWED_EXT:
        return f"Unsupported file type '{ext}'. Please upload one of: {', '.join(sorted(settings.ALLOWED_EXT))}."
    if size == 0:
        return "The uploaded file is empty."
    if size > settings.MAX_UPLOAD_MB * 1024 * 1024:
        return f"File is larger than the {settings.MAX_UPLOAD_MB} MB limit."
    return None


def process_bytes(pipe, data: bytes, filename: str, progress=None, category_override=None, det_thresh=None):
    """Write bytes to a fresh temp file named like the original, run the pipeline, always delete the file."""
    if det_thresh is not None and hasattr(pipe, "det_thresh"):
        pipe.det_thresh = det_thresh
    work = Path(tempfile.mkdtemp(dir=_TMP_ROOT))
    path = work / Path(filename).name  # basename only: no path traversal from client-supplied names
    try:
        path.write_bytes(data)
        return pipe.process(str(path), progress=progress or (lambda f, m: None),
                            category_override=category_override)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def build_record(result: dict, fields: dict, items: list) -> dict:
    """Export record per INTERFACE_CONTRACT (user-corrected values)."""
    return {"filename": result["filename"], "category": result["category"], "fields": dict(fields),
            "items": list(items), "num_pages": result["num_pages"],
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}


def items_from_df(df) -> list:
    """Editable line-item table -> contract list of string dicts, dropping fully empty rows."""
    cols = ["description", "quantity", "price"]
    rows = []
    for rec in df.to_dict("records"):
        row = {c: "" if rec.get(c) is None or str(rec.get(c)) == "nan" else str(rec.get(c)) for c in cols}
        if any(row.values()):
            rows.append(row)
    return rows


def device_info() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})"
        return "CPU (no CUDA GPU detected)"
    except Exception as exc:  # torch missing or broken
        return f"Unknown (PyTorch unavailable: {exc.__class__.__name__})"


CHECKPOINTS = {
    "Document classifier (ResNet-18)": settings.CLS_CKPT,
    "Layout detector (Faster R-CNN)": settings.DET_CKPT,
    "Region segmentation (U-Net)": settings.SEG_CKPT,
    "Reading-order Transformer": settings.RO_CKPT,
    "Convolutional VAE": settings.VAE_CKPT,
}


def checkpoint_status() -> list:
    return [{"Model": k, "Checkpoint": str(v.relative_to(settings.ROOT)),
             "Status": "Available" if v.exists() else "Missing"} for k, v in CHECKPOINTS.items()]
