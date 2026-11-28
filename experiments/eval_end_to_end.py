"""End-to-end evaluation of the full pipeline (classification -> layout -> OCR -> reading
order -> extraction) on held-out documents with ground truth.

Test sets
  invoices : katanaml invoices TEST split (real-format synthetic-template invoices, MIT)
  cord     : CORD-v2 TEST split receipts (real photographs, CC-BY-4.0), first --n_cord images
  synthetic: data/synthetic/test (our own generated docs, all 3 categories)
  edge     : data/synthetic/edge_cases (low quality, rotated, multipage, corrupted, unsupported...)
Metrics: field-level precision / recall / F1 (normalised exact match), line-item F1,
classification accuracy inside the pipeline, runtime per stage, peak GPU / RSS memory.
Matching rules (documented, applied identically to every system):
  amounts -> digits only ("$1,234.50" == "1234.50"); other fields -> lowercase alphanumerics;
  Customer Name (katanaml) -> exact match with the NAME part of the ground-truth client block
  (whole-word prefix followed by the start of the address; the dataset stores name + address in one string).
  CORD receipts without a labelled total are excluded from Total Amount scoring.
Usage: venv\\Scripts\\python experiments\\eval_end_to_end.py --n_cord 50
"""
import argparse
import json
import re
import traceback

from common import ROOT, out_dir, save_json

import numpy as np

from config.settings import DATA, NOT_FOUND
from modules.pipeline import DocumentError, DocumentPipeline

AMOUNT_FIELDS = {"Total Amount"}


def norm(field, v):
    v = str(v or "")
    if field in AMOUNT_FIELDS or field in ("price", "quantity"):
        return re.sub(r"\D", "", v)
    return re.sub(r"[^a-z0-9]", "", v.lower())


ADDRESS_WORDS = {"unit", "box", "suite", "apt", "psc", "usns", "uss", "usnv", "usns", "po", "p.o.", "cmr", "dpo", "fpo", "apo"}


def is_complete_name(pred, client_block):
    """katanaml stores name + address in one string ("Castro PLC Unit 9678 Box ..."). A predicted customer
    name is correct only if it is a whole-word prefix of that string AND the next word starts the address
    (contains a digit, or is an address word such as Unit/Box/PSC followed by a number). This rejects
    truncated names ("Castro") and names with address text glued on."""
    pt, gt = str(pred).split(), str(client_block).split()
    if not pt or len(pt) > len(gt) or [t.lower() for t in pt] != [t.lower() for t in gt[:len(pt)]]:
        return False
    if pt[-1].lower().strip(",") in ADDRESS_WORDS:
        return False  # address word glued onto the name
    rest = gt[len(pt):]
    if not rest or any(ch.isdigit() for ch in rest[0]):
        return True
    return rest[0].lower().strip(",") in ADDRESS_WORDS and len(rest) > 1 and any(ch.isdigit() for ch in rest[1])


def match(field, pred, gt, prefix=False):
    """Exact match after normalisation. prefix=True: katanaml Customer Name rule (is_complete_name)."""
    if prefix:
        return is_complete_name(pred, gt)
    p, g = norm(field, pred), norm(field, gt)
    return bool(p) and bool(g) and p == g


class FieldScore:
    def __init__(self):
        self.c = {}

    def add(self, field, pred, gt, prefix=False):
        d = self.c.setdefault(field, {"tp": 0, "fp": 0, "fn": 0})
        has_pred = pred not in (None, "", NOT_FOUND)
        has_gt = gt not in (None, "")
        ok = has_pred and has_gt and match(field, pred, gt, prefix)
        if ok:
            d["tp"] += 1
        else:
            if has_pred:
                d["fp"] += 1
            if has_gt:
                d["fn"] += 1

    def table(self):
        out = {}
        for f, d in list(self.c.items()) + [("ALL (micro)", {k: sum(x[k] for x in self.c.values()) for k in ("tp", "fp", "fn")})]:
            p = d["tp"] / (d["tp"] + d["fp"]) if d["tp"] + d["fp"] else 0.0
            r = d["tp"] / (d["tp"] + d["fn"]) if d["tp"] + d["fn"] else 0.0
            out[f] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0, **d}
        return out


def item_f1(pred_items, gt_items):
    """Line items matched on (digits of) price; returns tp, n_pred, n_gt."""
    gp = [norm("price", g.get("price", "")) for g in gt_items]
    tp, used = 0, set()
    for it in pred_items:
        p = norm("price", it.get("price", ""))
        for j, g in enumerate(gp):
            if j not in used and p and p == g:
                used.add(j); tp += 1; break
    return tp, len(pred_items), len(gt_items)


def run_set(pipe, name, docs, category, scorer, items_acc, log, runtimes, fallbacks=None):
    for d in docs:
        try:
            r = pipe.process(ROOT / d["file"] if not str(d["file"]).startswith(str(ROOT)) else d["file"])
        except Exception as e:
            log.append({"set": name, "file": str(d["file"]), "error": f"{type(e).__name__}: {e}"}); continue
        runtimes.append(r["runtime"] | {"gpu_peak_mb": r["memory"]["gpu_peak_mb"], "pages": r["num_pages"]})
        cat_ok = r["predicted_category"] == category
        # extraction is scored with the TRUE category so classification errors don't double count
        if r["category"] != category:
            r = pipe.process(ROOT / d["file"], category_override=category)
        for f, g in d["fields"].items():
            if g in (None, "") and name == "cord":
                continue  # receipt has no labelled value for this field: not scorable (5/100 CORD test receipts)
            scorer.add(f, r["fields"].get(f), g, prefix=(name == "invoices" and f == "Customer Name"))
        if d.get("items") is not None:
            items_acc.append(item_f1(r["items"], d["items"]))
        log.append({"set": name, "file": str(d["file"]), "predicted_category": r["predicted_category"], "category_correct": cat_ok,
                    "pred_fields": r["fields"], "gt_fields": d["fields"], "n_items_pred": len(r["items"]),
                    "n_items_gt": len(d.get("items") or []), "total_s": r["runtime"]["total"]})
        print(f"[{name}] {d['file']}: cat_ok={cat_ok} {r['runtime']['total']:.1f}s", flush=True)


def items_summary(acc):
    tp, npred, ngt = map(sum, zip(*acc)) if acc else (0, 0, 0)
    p = tp / npred if npred else 0.0; r = tp / ngt if ngt else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "tp": tp, "pred": npred, "gt": ngt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_cord", type=int, default=50)
    ap.add_argument("--n_inv", type=int, default=50)
    ap.add_argument("--split", default="test", choices=["test", "validation"],
                    help="validation = documents never inspected while writing the rules (unbiased estimate)")
    args = ap.parse_args()
    od = out_dir("end_to_end")
    pipe = DocumentPipeline()
    results, log, runtimes = {}, [], []

    inv = json.loads((DATA / "processed" / "extraction_gt" / f"invoices_{args.split}.json").read_text(encoding="utf-8"))[:args.n_inv]
    inv_docs = [{"file": d["file"], "fields": {"Invoice Number": d["gt"]["header"].get("invoice_no", ""),
                                               "Customer Name": d["gt"]["header"].get("client", ""),
                                               "Date": d["gt"]["header"].get("invoice_date", ""),
                                               "Total Amount": d["gt"].get("summary", {}).get("total_gross_worth", "")},
                 "items": [{"price": it.get("item_gross_worth", "")} for it in d["gt"].get("items", [])]} for d in inv]
    cord = json.loads((DATA / "processed" / "extraction_gt" / f"cord_{args.split}.json").read_text(encoding="utf-8"))[:args.n_cord]

    def cord_items(gt):
        menu = gt.get("menu", [])
        menu = [menu] if isinstance(menu, dict) else menu
        return [{"price": m.get("price", "") if isinstance(m.get("price"), str) else ""} for m in menu]
    cord_docs = [{"file": d["file"], "fields": {"Total Amount": (d["gt"].get("total") or {}).get("total_price", "")
                  if isinstance(d["gt"].get("total"), dict) else ""}, "items": cord_items(d["gt"])} for d in cord]
    syn_path = DATA / "synthetic" / "test" / "ground_truth.json"
    syn = json.loads(syn_path.read_text(encoding="utf-8")) if syn_path.exists() and args.split == "test" else []

    for name, docs, cat in [("invoices", inv_docs, "Invoice"), ("cord", cord_docs, "Receipt")]:
        sc, ia = FieldScore(), []
        run_set(pipe, name, docs, cat, sc, ia, log, runtimes)
        results[name] = {"n_docs": len(docs), "fields": sc.table(), "line_items": items_summary(ia)}
    for cat in (("Application Form", "Invoice", "Receipt") if syn else ()):
        docs = [{"file": (syn_path.parent / d["file"]).relative_to(ROOT).as_posix(), "fields": d["fields"],
                 "items": d.get("items") if cat != "Application Form" else None} for d in syn if d["category"] == cat]
        sc, ia = FieldScore(), []
        run_set(pipe, f"synthetic_{cat}", docs, cat, sc, ia, log, runtimes)
        results[f"synthetic_{cat}"] = {"n_docs": len(docs), "fields": sc.table(),
                                       "line_items": items_summary(ia) if cat != "Application Form" else None}
    ok = [l for l in log if "category_correct" in l]
    results["pipeline_classification_accuracy"] = {s: round(float(np.mean([l["category_correct"] for l in ok if l["set"] == s])), 4)
                                                   for s in sorted({l["set"] for l in ok})}

    # ---- final document testing on edge cases
    edge_dir = DATA / "synthetic" / "edge_cases"
    if args.split != "test":
        edge_dir = edge_dir / "__skip__"  # edge cases are only run with the test split
    edge = []
    egt = {}
    if (edge_dir / "ground_truth.json").exists():
        egt = {d["file"]: d for d in json.loads((edge_dir / "ground_truth.json").read_text(encoding="utf-8"))}
    for f in sorted(p for p in (edge_dir.glob("*") if edge_dir.exists() else []) if p.is_file() and p.name not in ("ground_truth.json", "README.md")):
        rec = {"file": f.name}
        try:
            r = pipe.process(f)
            rec.update({"outcome": "processed", "pages": r["num_pages"], "predicted_category": r["predicted_category"],
                        "fields": r["fields"], "warnings": r["warnings"], "total_s": r["runtime"]["total"]})
            if f.name in egt:
                g = egt[f.name]
                rec["true_category"] = g.get("category")
                fs = g.get("fields", {})
                rec["fields_correct"] = f"{sum(match(k, r['fields'].get(k), v) for k, v in fs.items() if v)}/{sum(1 for v in fs.values() if v)}"
        except DocumentError as e:
            rec.update({"outcome": "friendly error", "message": str(e)})
        except Exception as e:
            rec.update({"outcome": "CRASH", "message": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-800:]})
        edge.append(rec); print("[edge]", rec["file"], rec["outcome"], flush=True)
    results["edge_cases"] = edge
    results["split"] = args.split
    keys = ["load", "preprocess", "classify", "layout", "segment", "ocr", "reading_order", "extract", "total"]
    results["runtime_seconds_mean"] = {k: round(float(np.mean([r[k] for r in runtimes])), 3) for k in keys} if runtimes else None
    results["gpu_peak_mb_max"] = max((r["gpu_peak_mb"] or 0) for r in runtimes) if runtimes else None
    results["device"] = pipe.device
    results["reading_order_method"] = pipe.reading_order.method if pipe.reading_order else None
    save_json({"results": results, "per_document": log}, od / ("end_to_end_results.json" if args.split == "test" else f"end_to_end_results_{args.split}.json"))
    print(json.dumps({k: v for k, v in results.items() if k != "edge_cases"}, indent=1))


if __name__ == "__main__":
    main()
