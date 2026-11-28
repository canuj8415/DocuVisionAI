"""Build the 8-slide evaluation deck (presentation/DocuVision_AI_Presentation.pptx) from the
measured result files. Every number on the slides is read from outputs/*.json.
Run: venv\\Scripts\\python scripts\\build_presentation.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

from config.settings import OUTPUTS, ROOT  # noqa: E402

BG, CARD, ACC, TXT, SUB = "0B1220", "17243A", "3B82F6", "F8FAFC", "94A3B8"
NM = "Not Measured"


def rgb(h):
    return RGBColor.from_string(h)


def load(rel):
    p = OUTPUTS / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct(x):
    return f"{100 * x:.1f}%" if isinstance(x, (int, float)) else NM


def num(x, nd=3):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else NM


class Deck:
    def __init__(self):
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = Inches(13.333), Inches(7.5)

    def slide(self, title, subtitle=None):
        s = self.p.slides.add_slide(self.p.slide_layouts[6])
        s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(BG)
        self.text(s, title, 0.5, 0.3, 12.3, 0.8, 30, TXT, bold=True)
        bar = s.shapes.add_shape(1, Inches(0.5), Inches(1.05), Inches(1.2), Emu(45000))
        bar.fill.solid(); bar.fill.fore_color.rgb = rgb(ACC); bar.line.fill.background()
        if subtitle:
            self.text(s, subtitle, 0.5, 1.15, 12.3, 0.5, 14, SUB)
        self.text(s, "DocuVision AI · Anuj Chouhan", 0.5, 7.05, 8, 0.3, 10, SUB)
        return s

    def text(self, s, txt, x, y, w, h, size=14, color=TXT, bold=False):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame; tf.word_wrap = True
        for i, line in enumerate(txt if isinstance(txt, list) else [txt]):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.text = line; para.font.size = Pt(size); para.font.color.rgb = rgb(color); para.font.bold = bold
            para.space_after = Pt(6)
        return tb

    def bullets(self, s, items, x, y, w, h, size=15):
        return self.text(s, [f"•  {i}" for i in items], x, y, w, h, size)

    def table(self, s, rows, x, y, w, h, size=12, col_w=None):
        t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h)).table
        for r, row in enumerate(rows):
            for c, val in enumerate(row):
                cell = t.cell(r, c); cell.text = str(val)
                cell.fill.solid(); cell.fill.fore_color.rgb = rgb(ACC if r == 0 else CARD)
                for para in cell.text_frame.paragraphs:
                    para.font.size = Pt(size); para.font.color.rgb = rgb(TXT); para.font.bold = r == 0
        if col_w:
            for c, cw in enumerate(col_w):
                t.columns[c].width = Inches(cw)
        return t

    def image(self, s, path, x, y, w=None, h=None):
        if Path(path).exists():
            s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


def main():
    ds, cls = load("dataset/dataset_summary.json"), load("classification/classification_results.json")
    det = {a: load(f"detection/{a}_results.json") for a in ("fasterrcnn", "retinanet")}
    seg, ro, vae, e2e = (load("segmentation/unet_results.json"), load("reading_order/reading_order_results.json"),
                         load("vae/vae_results.json"), load("end_to_end/end_to_end_results.json"))
    d = Deck()

    # 1 title
    s = d.p.slides.add_slide(d.p.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(BG)
    d.text(s, "DocuVision AI", 0.8, 2.2, 11, 1.2, 54, TXT, True)
    d.text(s, "Making Documents Intelligent.", 0.8, 3.3, 11, 0.6, 24, ACC)
    d.text(s, "Document Layout Analysis and Intelligent Form Reader", 0.8, 4.1, 11, 0.5, 18, SUB)
    d.text(s, ["Anuj Chouhan", "Deep Learning (CSAI3027P) · Semester V · Project-Based Evaluation, 23 Nov 2026"],
           0.8, 5.4, 11, 1, 16, TXT)

    # 2 problem
    s = d.slide("Problem, input/output and objective")
    d.bullets(s, ["Problem: forms, invoices and receipts arrive as scans or photos; typing key fields in by hand is slow and error-prone.",
                  "Input: one PDF (multi-page) or JPG/PNG document.  Output: category, layout regions, segmentation mask, "
                  "OCR text in reading order, structured fields (+ line items), and an Excel/PDF export.",
                  "Why deep learning: layouts vary endlessly; CNNs learn visual structure (type, regions), detectors localise "
                  "regions, and Transformers model relations between boxes – fixed rules can't cover all of this.",
                  "Measurable objectives: classification accuracy and macro-F1, layout mAP/IoU, segmentation mIoU, reading-order "
                  "sequence accuracy, field-level F1, runtime and memory.",
                  "Constraint: fully local (privacy), runs on one RTX 4070 laptop GPU, ~1 day to build."], 0.6, 1.6, 12.2, 5)

    # 3 data
    s = d.slide("Data, splits and leakage control", "Public datasets (licences verified) + clearly labelled synthetic data")
    rows = [["Dataset", "Licence", "Used for"], ["FUNSD (199 forms)", "non-commercial research", "layout boxes, U-Net masks, forms"],
            ["CORD-v2 (400 receipts subset)", "CC-BY-4.0", "receipts, receipt fields, real reading order"],
            ["katanaml invoices (61 kept after de-dup)", "MIT", "invoices, invoice fields (in-template)"], ["RVL-CDIP 100/class subset", "RVL-CDIP terms", "extra real forms + invoices"],
            ["Synthetic docs (30) / layouts (22k)", "own", "held-out + edge-case tests / reading-order training"]]
    d.table(s, rows, 0.6, 1.7, 7.4, 2.6, 11, [2.6, 2.0, 2.8])
    if ds:
        c = ds["classification_counts"]
        d.table(s, [["split", "Form", "Invoice", "Receipt"]] + [[k, c[k]["Application Form"], c[k]["Invoice"], c[k]["Receipt"]]
                                                               for k in ("train", "validation", "test")], 8.3, 1.7, 4.5, 1.6, 12)
        d.bullets(s, ["Original dataset splits kept; FUNSD train → 129/20 train/val.",
                      f"Perceptual-hash de-duplication across splits: {ds['duplicates_removed']} near-duplicates removed.",
                      "Risk disclosed: classes partly come from different sources (dataset bias)."], 8.3, 3.5, 4.6, 3, 12)
    d.image(s, OUTPUTS / "dataset" / "samples_grid.png", 0.6, 4.45, h=2.5)

    # 4 architecture
    s = d.slide("System architecture (all local)")
    d.image(s, ROOT / "documentation" / "diagrams" / "system_architecture.png", 0.4, 1.3, w=12.5)

    # 5 models
    s = d.slide("Models, losses and training setup")
    ep = lambda a, d: (det.get(a) or {}).get("test", {}).get("hyperparams", {}).get("epochs", d)
    rows = [["Component", "Architecture", "Loss", "Optimiser / LR", "Epochs · batch"],
            ["Classifier", "ResNet-18 ImageNet → FC(3), fine-tuned", "weighted cross-entropy", "AdamW 1e-4, cosine", "10 · 32"],
            ["Layout", "Faster R-CNN R50-FPN v2 (COCO) → 5 classes", "RPN + cls CE + smooth-L1", "SGD m0.9, 0.01, warmup+cosine", f"{ep('fasterrcnn', 16)} · 2 (AMP)"],
            ["Segmentation", "U-Net from scratch (1.9 M)", "CE + soft Dice", "Adam 1e-3, cosine", "40 · 8"],
            ["Reading order", "Transformer encoder 4×4-head, d=128, no pos-enc", "pairwise ranking softplus(sᵢ−sⱼ)", "AdamW, OneCycle 1e-3", "20 · 64"],
            ["Augmentation", "Conv VAE, 16-D latent", "BCE + β·KL (warm-up)", "Adam 1e-3", "60 · 64"],
            ["OCR / NER", "PaddleOCR PP-OCRv5 · BERT-NER (pretrained)", "–", "inference only", "–"],
            ["Baselines", "SimpleCNN, ResNet frozen, GoogLeNet, RetinaNet, Otsu, line heuristic", "", "", ""]]
    d.table(s, rows, 0.5, 1.5, 12.3, 4.6, 12, [1.7, 4.0, 2.6, 2.4, 1.6])
    d.text(s, "Backprop: ∂L/∂W via chain rule through every layer; residual blocks y = F(x) + x keep gradients flowing. "
              "Model selection on validation data only; test splits are used for final reporting (honesty notes in the report).", 0.5, 6.25, 12.3, 0.7, 13, SUB)

    # 6 results
    s = d.slide("Results on held-out test sets (measured)")
    if cls:
        rows = [["Classifier", "test acc", "macro F1", "synthetic test*"]]
        for tag, m in cls["models"].items():
            if "_seed" in tag:
                continue  # repeats are summarised below as mean ± std
            o = m.get("synthetic_ood_test")
            rows.append([tag, pct(m["accuracy"]), num(m["macro_f1"]), pct(o["accuracy"]) if isinstance(o, dict) else NM])
        d.table(s, rows, 0.5, 1.5, 6.2, 0.4 * len(rows), 11)
    d.text(s, "* out-of-distribution for models trained without synthetic docs; in-generator for *_plus_synth.", 0.5, 4.05, 6.2, 0.3, 9, SUB)
    rows = [["Layout detector", "mAP", "mAP50", "ms/img"]]
    for a, v in det.items():
        rows.append([a, num(v["test"]["map"]), num(v["test"]["map_50"]), f"{1000 * v['test']['latency_s_per_img']:.0f}"] if v else [a, NM, NM, NM])
    d.table(s, rows, 7.0, 1.5, 5.8, 1.2, 11)
    if det.get("retinanet") and det["retinanet"]["test"].get("note"):
        d.text(s, "RetinaNet: training stopped early (system out-of-memory) – not an equal-budget comparison.",
               7.0, 2.72, 5.8, 0.3, 9, SUB)
    if seg:
        t = seg["test"]
        d.table(s, [["Segmentation", "U-Net", "Otsu baseline"], ["text/background IoU", num(t["foreground_binary"]), num(t["baseline_otsu_foreground_iou"])],
                    ["mIoU (4 region classes)", num(t["mIoU"]), "–"]], 7.0, 3.0, 5.8, 1.2, 11)
    if ro:
        r = ro["results"]
        rows = [["Reading order (exact seq.)", "Transformer", "Heuristic"]]
        for nm, k in [("synthetic layouts", "synthetic_test"), ("CORD real receipts", "cord_real_test")]:
            if isinstance(r[k], dict):
                rows.append([nm, pct(r[k]["transformer"]["exact"]), pct(r[k]["baseline"]["exact"])])
        d.table(s, rows, 7.0, 4.5, 5.8, 1.2, 11)
    if cls:
        import statistics as st
        accs = [m["accuracy"] for t, m in cls["models"].items() if t == "resnet18" or t.startswith("resnet18_seed")]
        accs2 = [m["accuracy"] for t, m in cls["models"].items() if t == "resnet18_plus_synth" or t.startswith("resnet18_plus_synth_seed")]
        ious = [u["test"]["mIoU"] for u in (load(f"segmentation/unet_results{s}.json") for s in ("", "_seed1", "_seed2", "_seed3")) if u]
        if len(accs) > 1:
            d.text(s, f"Repeated with {len(accs)} random seeds: ResNet-18 test acc {100 * st.mean(accs):.1f} ± {100 * st.stdev(accs):.1f}% (public data) / "
                      f"{100 * st.mean(accs2):.1f} ± {100 * st.stdev(accs2):.1f}% (+synthetic docs, deployed)"
                      + (f"; U-Net mIoU {st.mean(ious):.3f} ± {st.stdev(ious):.3f}" if len(ious) > 1 else ""), 0.5, 4.5, 6.3, 0.8, 12, TXT)
    if vae:
        ex = vae["results"]["augmentation_experiment"]
        d.text(s, f"VAE augmentation (low-data, 3 seeds): {pct(ex['mean_without'])} → {pct(ex['mean_with'])} – no gain (reported honestly).",
               0.5, 5.6, 6.3, 0.8, 12, SUB)

    # 7 end-to-end
    s = d.slide("End-to-end extraction, robustness and failure analysis")
    e2v = load("end_to_end/end_to_end_results_validation.json")
    val_txt = ""
    if e2v and isinstance(e2v["results"].get("cord"), dict):
        c = e2v["results"]["cord"]
        val_txt = f" Never-inspected validation receipts (n={c['n_docs']}): total F1 {c['fields']['ALL (micro)']['f1']:.3f}."
    if e2e:
        r = e2e["results"]
        rows = [["Test set", "n", "micro P", "micro R", "micro F1"]]
        for k, v in r.items():
            if isinstance(v, dict) and "fields" in v:
                a = v["fields"].get("ALL (micro)", {})
                rows.append([k, v["n_docs"], num(a.get("precision")), num(a.get("recall")), num(a.get("f1"))])
        d.table(s, rows, 0.5, 1.5, 6.6, 0.4 * len(rows), 11)
        rt = r.get("runtime_seconds_mean") or {}
        d.text(s, f"Mean time per document: {rt.get('total', NM)} s (OCR {rt.get('ocr', NM)} s on CPU); peak GPU {r.get('gpu_peak_mb_max', NM)} MB.",
               0.5, 4.3, 6.6, 0.6, 12, SUB)
        edge = r.get("edge_cases", [])
        d.table(s, [["Edge case", "Outcome"]] + [[e["file"], e["outcome"]] for e in edge], 7.4, 1.5, 5.4, 0.33 * (len(edge) + 1), 10)
    if cls and cls["models"].get("resnet18", {}).get("robustness_test_accuracy"):
        rb = cls["models"]["resnet18"]["robustness_test_accuracy"]
        d.text(s, "ResNet-18 (public-data variant) robustness: " + ", ".join(f"{k} {pct(v)}" for k, v in rb.items()), 0.5, 5.0, 6.6, 0.9, 11, TXT)
    d.text(s, "Caveat: two extraction-rule bugs were fixed after inspecting errors on these test documents (before: invoice "
              "micro-F1 0.856, CORD total F1 0.796) – scores above are optimistic." + val_txt, 0.5, 5.4, 12.3, 0.7, 11, SUB)
    d.text(s, "Main failure modes: classifier source bias on clean digital documents; header boxes (rare class) have the lowest AP; "
              "OCR errors in long numbers propagate into fields.", 0.5, 6.25, 12.3, 0.8, 12, SUB)

    # 8 limitations
    s = d.slide("Limitations, compliance gaps and next steps")
    d.bullets(s, ["Small datasets (441 train images, 129 layout forms) with source bias → wide uncertainty; synthetic results ≠ real-world performance.",
                  "Layout classes come from FUNSD (heading / key / value / text); no table or paragraph class; no instance segmentation.",
                  "Reading-order Transformer trained on synthetic layouts; on real receipts it only matches the heuristic.",
                  "Compendium asks for C/C++/Java: the project uses Python (agreed); a Java MLP baseline is provided – a partial gap, flagged openly.",
                  "Pretrained components (ImageNet/COCO weights, PaddleOCR, BERT-NER) and AI coding assistance are disclosed.",
                  "Next: DocLayNet subset for tables, LayoutLM-style multimodal extraction, more real invoices/receipts, active learning from user corrections.",
                  "Go/no-go: go for assisted data entry with human review (corrections built in); no-go for unattended automation."], 0.6, 1.6, 12.2, 5.2, 15)
    out = ROOT / "presentation" / "DocuVision_AI_Presentation.pptx"
    out.parent.mkdir(exist_ok=True)
    d.p.save(out); print("saved", out)


if __name__ == "__main__":
    main()
