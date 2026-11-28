# DocuVision AI – Internal Interface Contract

All modules exchange plain Python dicts / numpy arrays so that the UI, exporters and tests stay decoupled.

## Pipeline entry point (`modules/pipeline.py`)

```python
from modules.pipeline import DocumentPipeline
pipe = DocumentPipeline(device="auto")          # loads all models lazily, once
result = pipe.process(path, progress=lambda frac, msg: None, category_override=None)
```

Raises `modules.pipeline.DocumentError(message)` with a user-friendly message for
unsupported formats, corrupted files, empty PDFs, oversize files.

## `result` (DocumentResult dict)

| key | type | meaning |
|---|---|---|
| `filename` | str | original file name |
| `num_pages` | int | pages processed |
| `category` | str | one of `config.settings.CATEGORIES` (after override if given) |
| `predicted_category` | str or None | raw classifier prediction (probabilities averaged over pages); None if the classifier checkpoint is missing |
| `category_confidence` | float | softmax prob of predicted class |
| `category_probs` | dict[str,float] | per-class probabilities |
| `fields` | dict[str,str] | keys = `config.settings.FIELDS[category]`; value or `"Not Found"` |
| `field_sources` | dict[str,dict] | per field: `{"page": int, "bbox": [x0,y0,x1,y1] or None, "method": "regex"/"ner"/"rule"}` |
| `items` | list[dict] | invoice/receipt line items: `{"description": str, "quantity": str, "price": str}` (strings exactly as OCR read them; empty string if absent) |
| `pages` | list[PageResult] | see below |
| `runtime` | dict[str,float] | seconds per stage (`load`, `preprocess`, `classify`, `layout`, `segment`, `ocr`, `reading_order`, `extract`, `total`) |
| `memory` | dict | `{"gpu_peak_mb": float or None, "rss_mb": float}` |
| `reading_order_method` | str or None | "transformer", the heuristic-fallback label, or None if the predictor could not be created |
| `warnings` | list[str] | non-fatal problems (e.g. "Page 2: no text detected") |

## `PageResult`

| key | type | meaning |
|---|---|---|
| `index` | int | 0-based page index |
| `original` | np.ndarray uint8 HxWx3 RGB | rendered page (as uploaded) |
| `analysis` | np.ndarray uint8 HxWx3 RGB | resized (long side <= 1600) + deskewed page; **all boxes/masks below use these coordinates** |
| `binary` | np.ndarray uint8 HxW | adaptive-threshold image |
| `preprocessed` | np.ndarray uint8 HxW | OpenCV-preprocessed grayscale page |
| `skew_angle` | float | degrees corrected |
| `layout` | list[dict] | `{"bbox":[x0,y0,x1,y1], "label": "header|question|answer|other", "score": float}` in analysis-image pixel coords |
| `layout_vis` | np.ndarray RGB | analysis image with coloured layout boxes |
| `seg_mask` | np.ndarray uint8 HxW | U-Net class index per pixel (resized to page size) |
| `seg_vis` | np.ndarray RGB | colour overlay of the mask |
| `ocr` | list[dict] | `{"text": str, "bbox": [x0,y0,x1,y1], "conf": float, "order": int, "page": int}` sorted by predicted reading order |
| `text` | str | page text joined in reading order |
| `fields_vis` | np.ndarray RGB | analysis image with boxes around extracted field values |

## Export (`modules/export/exporter.py`)

```python
to_excel_bytes(record: dict) -> bytes
to_pdf_bytes(record: dict) -> bytes
```
`record = {"filename", "category", "fields": {...}, "items": [...], "num_pages", "generated_at"}`
(the user-corrected values, not necessarily the raw model output).
