"""Build extraction ground truth for the VALIDATION splits of katanaml invoices and CORD-v2
(data/processed/extraction_gt/{invoices,cord}_validation.json), pointing at the already prepared
images in data/processed/classification/validation/. Images removed by de-duplication are skipped.

Why: the extraction rules were refined after inspecting errors on the TEST documents. The validation
documents were never inspected, so evaluating the final rules on them gives an unbiased estimate.
Run: venv\\Scripts\\python scripts\\build_validation_gt.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pyarrow.parquet as pq  # noqa: E402

from config.settings import DATA, ROOT  # noqa: E402

RAW, OUT = DATA / "raw", DATA / "processed" / "extraction_gt"
CLS = DATA / "processed" / "classification" / "validation"


def rows(f, cols):
    for b in pq.ParquetFile(f).iter_batches(batch_size=16, columns=cols):
        yield from b.to_pylist()


def main():
    inv = []
    f = next((RAW / "invoices").glob("validation-*.parquet"))
    for i, r in enumerate(rows(f, ["ground_truth"])):
        p = CLS / "Invoice" / f"inv_validation_{i}.png"
        if p.exists():
            inv.append({"file": p.relative_to(ROOT).as_posix(), "gt": json.loads(r["ground_truth"])["gt_parse"]})
    cord = []
    f = next((RAW / "cord").glob("validation-*.parquet"))
    for i, r in enumerate(rows(f, ["ground_truth"])):
        p = CLS / "Receipt" / f"cord_{f.stem}_{i}.png"
        if p.exists():
            cord.append({"file": p.relative_to(ROOT).as_posix(), "gt": json.loads(r["ground_truth"])["gt_parse"]})
    (OUT / "invoices_validation.json").write_text(json.dumps(inv, indent=1), encoding="utf-8")
    (OUT / "cord_validation.json").write_text(json.dumps(cord, indent=1), encoding="utf-8")
    print(f"invoices validation: {len(inv)} docs, CORD validation: {len(cord)} docs")


if __name__ == "__main__":
    main()
