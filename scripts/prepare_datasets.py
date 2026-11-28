"""Convert raw datasets into the training/evaluation layout used by DocuVision AI.

Run after scripts/download_datasets.py:
    venv\\Scripts\\python scripts\\prepare_datasets.py

Produces
  data/processed/funsd/{train,val,test}.json   layout boxes (FUNSD train -> 129 train / 20 val, seed 42; test kept)
  data/processed/classification/{train,validation,test}/<class>/*.png
        Application Form <- FUNSD + RVL-CDIP 'form'; Invoice <- katanaml invoices + RVL-CDIP 'invoice';
        Receipt <- CORD-v2. ORIGINAL dataset splits are preserved (no test image is ever re-assigned).
  data/processed/extraction_gt/{cord_test,invoices_test}.json  field ground truth for evaluation
  data/train|validation|test/ manifest.csv  (pointer files listing each split)
  outputs/dataset/  statistics + visualisations
Leakage control: perceptual dHash (64-bit) over all classification images; any train/val image
within Hamming distance <= 4 of a test image (or train image near a val image) is dropped.
"""
import io
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from PIL import Image  # noqa: E402

from config.settings import CATEGORIES, DATA, OUTPUTS, ROOT, SEED  # noqa: E402

RAW, PROC = DATA / "raw", DATA / "processed"
CLS = PROC / "classification"
FUNSD_LABELS = {"header": 1, "question": 2, "answer": 3, "other": 4}
SPLIT_MAP = {"train": "train", "validation": "validation", "val": "validation", "test": "test"}
MAX_SIDE = 1000


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def save_img(img: Image.Image, path: Path):
    img = img.convert("RGB")
    s = MAX_SIDE / max(img.size)
    if s < 1:
        img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def dhash(path: Path) -> int:
    g = np.asarray(Image.open(path).convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def split_of(fname: str) -> str:
    return SPLIT_MAP[Path(fname).name.split("-")[0]]


def rows(parquet: Path, columns=None):
    # stream in small batches: one CORD shard is ~460 MB of image bytes
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=8, columns=columns):
        yield from batch.to_pylist()


# ----------------------------------------------------------------------------- FUNSD
def prep_funsd():
    base = RAW / "funsd" / "dataset"
    out = {}
    for split, folder in [("train", "training_data"), ("test", "testing_data")]:
        items = []
        for ann in sorted((base / folder / "annotations").glob("*.json")):
            img_path = base / folder / "images" / (ann.stem + ".png")
            w, h = Image.open(img_path).size
            boxes, labels, words = [], [], []
            for e in json.loads(ann.read_text(encoding="utf-8"))["form"]:
                x0, y0, x1, y1 = e["box"]
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue  # degenerate boxes break the detector loss
                boxes.append([x0, y0, x1, y1]); labels.append(FUNSD_LABELS[e["label"]]); words.append(e["text"])
            items.append({"id": ann.stem, "image": rel(img_path), "width": w, "height": h,
                          "boxes": boxes, "labels": labels, "texts": words})
        out[split] = items
    random.Random(SEED).shuffle(out["train"])
    out["val"], out["train"] = out["train"][:20], out["train"][20:]
    (PROC / "funsd").mkdir(parents=True, exist_ok=True)
    for s, items in out.items():
        (PROC / "funsd" / f"{s}.json").write_text(json.dumps(items), encoding="utf-8")
    print("FUNSD:", {s: len(v) for s, v in out.items()})
    return out


# ----------------------------------------------------------------------------- classification
def add(records, img, cls, split, name, source):
    p = CLS / split / cls / f"{name}.png"
    save_img(img, p)
    records.append({"file": rel(p), "class": cls, "split": split, "source": source})


def prep_classification(funsd):
    records = []
    for s, items in funsd.items():  # FUNSD forms (val stays val, test stays test)
        for it in items:
            add(records, Image.open(ROOT / it["image"]), "Application Form", {"val": "validation"}.get(s, s),
                f"funsd_{it['id']}", "FUNSD")
    # RVL-CDIP subset: standard RVL-CDIP label order (verified on the dataset card): 1=form, 11=invoice
    for f in sorted((RAW / "rvl_cdip_small").glob("*.parquet")):
        for i, r in enumerate(rows(f)):
            cls = {1: "Application Form", 11: "Invoice"}.get(r["label"])
            if cls:
                add(records, Image.open(io.BytesIO(r["image"]["bytes"])), cls, split_of(f.name), f"rvl_{split_of(f.name)}_{i}", "RVL-CDIP")
    inv_gt = []
    for f in sorted((RAW / "invoices").glob("*.parquet")):
        sp = split_of(f.name)
        for i, r in enumerate(rows(f)):
            name = f"inv_{sp}_{i}"
            add(records, Image.open(io.BytesIO(r["image"]["bytes"])), "Invoice", sp, name, "katanaml-invoices")
            if sp == "test":
                inv_gt.append({"file": rel(CLS / sp / "Invoice" / f"{name}.png"), "gt": json.loads(r["ground_truth"])["gt_parse"]})
    cord_gt = []
    for f in sorted((RAW / "cord").glob("*.parquet")):
        sp = split_of(f.name)
        for i, r in enumerate(rows(f)):
            name = f"cord_{Path(f.name).stem}_{i}"
            add(records, Image.open(io.BytesIO(r["image"]["bytes"])), "Receipt", sp, name, "CORD-v2")
            if sp == "test":
                cord_gt.append({"file": rel(CLS / sp / "Receipt" / f"{name}.png"), "gt": json.loads(r["ground_truth"])["gt_parse"]})
    (PROC / "extraction_gt").mkdir(parents=True, exist_ok=True)
    (PROC / "extraction_gt" / "invoices_test.json").write_text(json.dumps(inv_gt, indent=1), encoding="utf-8")
    (PROC / "extraction_gt" / "cord_test.json").write_text(json.dumps(cord_gt, indent=1), encoding="utf-8")
    return records


def dedupe(records):
    """Remove exact duplicates inside a split and near-duplicates that would leak across splits."""
    for r in records:
        r["hash"] = dhash(ROOT / r["file"])
    priority = {"test": 0, "validation": 1, "train": 2}
    keep, kept_hashes, removed = [], {"test": [], "validation": [], "train": []}, []
    for r in sorted(records, key=lambda r: priority[r["split"]]):
        h = r["hash"]
        clash = None
        for s in ("test", "validation", "train"):
            if priority[s] > priority[r["split"]]:
                continue
            if any(bin(h ^ k).count("1") <= (0 if s == r["split"] else 4) for k in kept_hashes[s]):
                clash = s; break
        if clash:
            removed.append({**r, "clash_with": clash}); (ROOT / r["file"]).unlink()
        else:
            keep.append(r); kept_hashes[r["split"]].append(h)
    print(f"dedupe: removed {len(removed)} images")
    return keep, removed


def stats_and_plots(records, removed, funsd):
    od = OUTPUTS / "dataset"; od.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    table = df.groupby(["split", "class"]).size().unstack(fill_value=0).reindex(["train", "validation", "test"])
    src = df.groupby(["class", "source"]).size()
    print(table)
    for s in ("train", "validation", "test"):
        (DATA / s).mkdir(exist_ok=True)
        df[df.split == s][["file", "class", "source"]].to_csv(DATA / s / "manifest.csv", index=False)
    table.plot.bar(figsize=(7, 4), color=["#3B82F6", "#22C55E", "#EAB308"])
    plt.title("Classification images per split and class"); plt.ylabel("images"); plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(od / "class_distribution.png", dpi=130); plt.close()
    fig, axs = plt.subplots(3, 5, figsize=(12, 9))
    rng = random.Random(SEED)
    for ci, c in enumerate(CATEGORIES):
        files = df[(df["class"] == c) & (df.split == "train")]["file"].tolist()
        for j, f in enumerate(rng.sample(files, min(5, len(files)))):
            axs[ci, j].imshow(Image.open(ROOT / f).convert("L"), cmap="gray"); axs[ci, j].axis("off")
        axs[ci, 0].set_title(c, loc="left")
    plt.suptitle("Random training samples"); plt.tight_layout(); plt.savefig(od / "samples_grid.png", dpi=110); plt.close()
    lab_counts = {s: Counter(l for it in v for l in it["labels"]) for s, v in funsd.items()}
    inv = {v: k for k, v in FUNSD_LABELS.items()}
    plt.figure(figsize=(6, 4))
    for k, s in enumerate(["train", "val", "test"]):
        plt.bar(np.arange(4) + k * 0.27, [lab_counts[s][i] for i in range(1, 5)], 0.27, label=s)
    plt.xticks(np.arange(4) + 0.27, [inv[i] for i in range(1, 5)]); plt.legend(); plt.title("FUNSD layout boxes per class")
    plt.tight_layout(); plt.savefig(od / "funsd_label_distribution.png", dpi=130); plt.close()
    areas = [np.log10(max(1, (b[2] - b[0]) * (b[3] - b[1]))) for it in funsd["train"] for b in it["boxes"]]
    plt.figure(figsize=(6, 4)); plt.hist(areas, 40, color="#3B82F6"); plt.xlabel("log10(box area px^2)")
    plt.title("FUNSD box size distribution (train)"); plt.tight_layout(); plt.savefig(od / "funsd_box_sizes.png", dpi=130); plt.close()
    summary = {"classification_counts": {s: table.loc[s].to_dict() for s in table.index},
               "sources": {f"{c} / {s}": int(n) for (c, s), n in src.items()},
               "duplicates_removed": len(removed), "duplicates_detail": [{k: r[k] for k in ("file", "split", "clash_with")} for r in removed],
               "funsd_images": {s: len(v) for s, v in funsd.items()},
               "funsd_boxes": {s: {inv[k]: int(n) for k, n in sorted(c.items())} for s, c in lab_counts.items()}}
    (od / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "duplicates_detail"}, indent=1))


if __name__ == "__main__":
    funsd = prep_funsd()
    if CLS.exists():
        import shutil
        shutil.rmtree(CLS)
    recs = prep_classification(funsd)
    recs, removed = dedupe(recs)
    stats_and_plots(recs, removed, funsd)
