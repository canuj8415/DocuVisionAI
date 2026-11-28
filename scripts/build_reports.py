"""Build documentation/EXPERIMENT_REPORT.md and documentation/MODEL_CARDS.md directly from the
metric JSON files in outputs/ (so every number in the reports is a measured number).
Missing results are written as "Not Measured".
Run: venv\\Scripts\\python scripts\\build_reports.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import OUTPUTS, ROOT  # noqa: E402

DOC = ROOT / "documentation"
NM = "Not Measured"


def load(rel):
    p = OUTPUTS / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def f(x, nd=3, pct=False):
    if x is None or isinstance(x, str):
        return NM if x is None else x
    return f"{100 * x:.1f}%" if pct else f"{x:.{nd}f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def img(rel, alt):
    return f"![{alt}](../outputs/{rel})" if (OUTPUTS / rel).exists() else f"*({alt}: {NM})*"


def mean_std(vals):
    import statistics
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals:
        return NM, 0
    if len(vals) < 2:
        return f"{vals[0]:.4f} (single run, no spread)", 1
    return f"{statistics.mean(vals):.4f} ± {statistics.stdev(vals):.4f}", len(vals)


def seed_variance_section(cls):
    """Run-to-run variance over random seeds (42 = original run, 1-3 = repeats)."""
    L = ["## 7b. Run-to-run variance (repeated training with different random seeds)", "",
         "Experiments were repeated with seeds 1, 2, 3 in addition to the original seed 42 (same data, same "
         "hyper-parameters; the seed changes weight initialisation of new layers, data order and augmentation). "
         "Values are mean ± sample standard deviation over the runs that **completed** (n). Repeats that were killed by "
         "Windows out-of-memory errors (other applications) were simply re-run until they completed; no run was discarded for its result. "
         "cuDNN is not run in deterministic mode, so runs are not bit-exact. Deployed models are the seed-42 runs.", ""]
    rows = []
    if cls:
        for base, label in [("resnet18", "ResNet-18 FT (public data)"), ("resnet18_plus_synth", "ResNet-18 FT + synthetic docs")]:
            runs = [m for t, m in cls["models"].items() if t == base or t.startswith(base + "_seed")]
            for key, name in [("accuracy", "test accuracy"), ("macro_f1", "test macro-F1")]:
                v, n = mean_std([r[key] for r in runs]); rows.append([label, name, v, n])
            ood = [r["synthetic_ood_test"]["accuracy"] for r in runs if isinstance(r.get("synthetic_ood_test"), dict)]
            v, n = mean_std(ood); rows.append([label, "synthetic test accuracy (OOD only without synthetic training)", v, n])
    unets = [load(f"segmentation/unet_results{s}.json") for s in ("", "_seed1", "_seed2", "_seed3")]
    unets = [u["test"] for u in unets if u]
    for key, name in [("mIoU", "test mIoU"), ("foreground_binary", "text-vs-background IoU")]:
        v, n = mean_std([u[key] for u in unets]); rows.append(["U-Net", name, v, n])
    ros = [load(f"reading_order/reading_order_results{s}.json") for s in ("", "_seed1", "_seed2", "_seed3")]
    ros = [r["results"] for r in ros if r]
    for ts, tn in [("synthetic_test", "synthetic"), ("cord_real_test", "CORD real")]:
        v, n = mean_std([r[ts]["transformer"]["exact"] for r in ros if isinstance(r.get(ts), dict)])
        rows.append(["Reading-order Transformer", f"exact sequence acc ({tn})", v, n])
    L += [table(["model", "metric", "mean ± std", "n runs"], rows), ""]
    return L


def main():
    ds, cls = load("dataset/dataset_summary.json"), load("classification/classification_results.json")
    det = {a: load(f"detection/{a}_results.json") for a in ("fasterrcnn", "retinanet")}
    seg, ro, vae = load("segmentation/unet_results.json"), load("reading_order/reading_order_results.json"), load("vae/vae_results.json")
    e2e = load("end_to_end/end_to_end_results.json")
    fund = (OUTPUTS / "fundamentals" / "results.md")
    deployed = json.loads((ROOT / "models" / "classification" / "DEPLOYED.json").read_text()) if (ROOT / "models" / "classification" / "DEPLOYED.json").exists() else {}
    L = ["# Experiment & Performance Report – DocuVision AI", "",
         "All numbers are read automatically from the metric files in `outputs/` by `scripts/build_reports.py`.",
         "Hardware: NVIDIA RTX 4070 Laptop (8 GB), Windows 11, PyTorch 2.11 + CUDA 12.8; OCR on CPU. Seed 42.", ""]

    # ---------------------------------------------------------------- 1 data
    L += ["## 1. Data", ""]
    if ds:
        rows = [[s] + [ds["classification_counts"][s].get(c, 0) for c in ("Application Form", "Invoice", "Receipt")] +
                [sum(ds["classification_counts"][s].values())] for s in ("train", "validation", "test")]
        L += [table(["split", "Application Form", "Invoice", "Receipt", "total"], rows), "",
              f"Near-duplicates removed (dHash, Hamming ≤ 4 across splits): **{ds['duplicates_removed']}**. "
              f"FUNSD layout pages: {ds['funsd_images']['train']} train / {ds['funsd_images']['val']} val / {ds['funsd_images']['test']} test. Details: `documentation/DATASET_CARD.md`.", "",
              img("dataset/class_distribution.png", "class distribution"), img("dataset/funsd_label_distribution.png", "FUNSD labels"), ""]

    # ---------------------------------------------------------------- 2 classification
    L += ["## 2. Document classification", "",
          "Metric choice: accuracy plus **macro** precision / recall / F1, because the classes are imbalanced and every "
          "class matters equally. Test split = original dataset test splits (never used for model selection; the best epoch "
          "was chosen on the validation split).", ""]
    if cls:
        rows = []
        for tag, m in cls["models"].items():
            ood = m.get("synthetic_ood_test")
            rows.append([tag, f(m["accuracy"], pct=True), f(m["macro_precision"]), f(m["macro_recall"]), f(m["macro_f1"]),
                         f(m["best_val_acc"], pct=True), f(ood["accuracy"], pct=True) if isinstance(ood, dict) else NM,
                         m["trainable_params_m"], m["train_minutes"], m["ms_per_image"]])
        L += ["Note: 'synthetic test acc' is out-of-distribution only for models trained without synthetic documents; "
              "for `*_plus_synth` it is an in-generator held-out set.", "",
              table(["model", "test acc", "macro P", "macro R", "macro F1", "best val acc", "synthetic test acc (n=10)",
                     "trainable params (M)", "train min", "ms / img"], rows), ""]
        r18 = cls["models"].get("resnet18")
        if r18:
            labs = ["Application Form", "Invoice", "Receipt"]
            L += ["**ResNet-18 (fine-tuned) – test confusion matrix** (rows = true, columns = predicted):", "",
                  table(["true \\ pred"] + labs, [[labs[i]] + r for i, r in enumerate(r18["confusion"])]), "",
                  img("classification/resnet18_confusion.png", "confusion"), img("classification/resnet18_loss.png", "loss curves"),
                  img("classification/resnet18_acc.png", "accuracy curves"), ""]
            if r18.get("robustness_test_accuracy"):
                rb = r18["robustness_test_accuracy"]
                L += ["**Robustness (ResNet-18 FT, test split, accuracy under perturbation):**", "",
                      table(list(rb), [[f(v, pct=True) for v in rb.values()]]), ""]
            if r18.get("misclassified"):
                L += [f"**Error analysis:** {len(r18['misclassified'])} test errors. Examples:", ""]
                L += [table(["file", "true", "pred", "conf"], [[Path(w["file"]).name, w["true"], w["pred"], f(w["conf"], 2)]
                                                              for w in r18["misclassified"][:10]]), ""]
        if deployed:
            L += [f"**Deployed classifier checkpoint:** `{deployed.get('tag')}` – {deployed.get('reason')}", ""]
        sel = load("classification/model_selection.json")
        if sel:
            L += ["**Model selection (validation data only):**", "",
                  table(["variant", "seeds", "mean real-val acc", "mean synthetic-val acc", "selection score"],
                        [[k, v["n_seeds"], f(v["mean_real_val"], pct=True), f(v["mean_synthetic_val"], pct=True), f(v["mean_score"])]
                         for k, v in sel["variants"].items()]), "",
                  "**Per-source test accuracy (dataset-bias check, seed-42 models):** a class that comes from a single source "
                  "can be recognised by its *source style*; accuracy per source shows where the model is reliable.", "",
                  table(["class / source", "n"] + list(sel["per_source_test_accuracy"]),
                        [[k, sel["per_source_test_accuracy"]["resnet18"][k]["n"]] +
                         [f(sel["per_source_test_accuracy"][t][k]["accuracy"], pct=True) for t in sel["per_source_test_accuracy"]]
                         for k in sel["per_source_test_accuracy"]["resnet18"]]), ""]
        dep = cls["models"].get(deployed.get("tag", ""), None) if deployed else None
        if dep and deployed.get("tag") != "resnet18":
            labs = ["Application Form", "Invoice", "Receipt"]
            L += [f"**Deployed model (`{deployed['tag']}`) – test confusion matrix:**", "",
                  table(["true / pred"] + labs, [[labs[i]] + r for i, r in enumerate(dep["confusion"])]), ""]
            if dep.get("robustness_test_accuracy"):
                L += ["Robustness of the deployed model:", "", table(list(dep["robustness_test_accuracy"]),
                      [[f(v, pct=True) for v in dep["robustness_test_accuracy"].values()]]), ""]
        L += ["**2D convolution visualisation** (`experiments/visualize_conv.py`):", "",
              img("conv_visualization/conv1_filters.png", "conv1 filters"), img("conv_visualization/feature_maps.png", "feature maps"),
              img("conv_visualization/numpy_conv2d_sobel.png", "NumPy 2D convolution"), ""]

    # ---------------------------------------------------------------- 3 detection
    L += ["## 3. Layout detection (FUNSD, 50 test forms)", "",
          "Metrics: COCO mAP@[.5:.95] (localisation quality averaged over IoU thresholds), mAP@0.5, mean IoU of matched boxes "
          "(IoU ≥ 0.5, score ≥ 0.5) and latency.", ""]
    rows = []
    for a, d in det.items():
        if d:
            t = d["test"]
            rows.append([a, f(t["map"]), f(t["map_50"]), f(t["map_75"]), f(t.get("mar_100")), f(t.get("mean_iou_matched")),
                         *[f(t["per_class_ap"].get(c)) for c in ("header", "question", "answer", "other")],
                         f(t["latency_s_per_img"] * 1000, 0), t["train_minutes"], t["train_gpu_peak_mb"] or NM, t["params_m"]])
        else:
            rows.append([a] + [NM] * 13)
    L += [table(["model", "mAP", "mAP50", "mAP75", "mAR@100", "mean IoU", "AP header", "AP question", "AP answer", "AP other",
                 "ms/img", "train min", "GPU MB", "params M"], rows), ""]
    if det.get("fasterrcnn"):
        L += [img("detection/fasterrcnn_val_map.png", "val mAP"), img("detection/fasterrcnn_loss.png", "loss"),
              img("detection/fasterrcnn_confusion.png", "matched-box confusion"), img("detection/fasterrcnn_example_0.png", "example"), ""]

    # ---------------------------------------------------------------- 4 segmentation
    L += ["## 4. Semantic segmentation – U-Net (from scratch) vs classical baseline", ""]
    if seg:
        t = seg["test"]
        L += ["IoU is computed per test image and then averaged (images where a class is absent are skipped); mIoU averages "
              "the 4 region classes. With only 20 validation forms, validation mIoU (best epoch) is noisy.", "",
              table(["class", "IoU (test)"], [[c, f(t[c])] for c in ("header", "question", "answer", "other")] +
                    [["**mIoU (4 classes)**", f(t["mIoU"])], ["pixel accuracy", f(t["pixel_acc"])],
                     ["text-vs-background IoU – U-Net", f(t["foreground_binary"])],
                     ["text-vs-background IoU – Otsu + dilation baseline", f(t["baseline_otsu_foreground_iou"])]]), "",
              f"Best epoch {t['best_epoch']} (val mIoU {f(t['best_val_miou'])}), {t['params_m']} M params, "
              f"{t['train_minutes']} min, peak GPU {t['gpu_peak_mb']} MB.", "",
              img("segmentation/unet_loss.png", "loss"), img("segmentation/unet_example_0.png", "input | ground truth | prediction"), ""]

    # ---------------------------------------------------------------- 5 reading order
    L += ["## 5. Reading order – Transformer vs heuristic", ""]
    if ro:
        r = ro["results"]
        rows = []
        for name, key in [("synthetic layouts (1,000 held-out, SYNTHETIC)", "synthetic_test"), ("CORD-v2 real receipts (test)", "cord_real_test")]:
            v = r[key]
            if isinstance(v, dict):
                for m in ("transformer", "baseline"):
                    rows.append([name, "Transformer" if m == "transformer" else "line heuristic", f(v[m]["exact"], pct=True),
                                 f(v[m]["position_acc"], pct=True), f(v[m]["kendall_tau"], 4)])
            else:
                rows.append([name, "-", v, v, v])
        L += [table(["test set", "method", "exact sequence acc", "position acc", "Kendall τ"], rows), "",
              "Interpretation: on receipts (single column) the simple heuristic is already near-perfect, so the Transformer can only "
              "match it. On multi-column / sidebar / key–value layouts the heuristic interleaves columns, while the Transformer, which "
              "attends to all boxes at once, learns column structure. The synthetic result is a controlled experiment, **not** "
              "real-world performance.", "", img("reading_order/ro_example.png", "example"), img("reading_order/ro_val.png", "validation"), ""]

    # ---------------------------------------------------------------- 6 VAE
    L += ["## 6. VAE (generative augmentation)", ""]
    if vae:
        r = vae["results"]; ex = r["augmentation_experiment"]
        L += [f"Latent dim {r['latent_dim']}, best val negative-ELBO {f(r['best_val_loss'], 1)} per image, {r['train_minutes']} min.", "",
              "**Augmentation experiment** (tiny CNN, 64×64, low-data subset; generated images come only from the training subset):", "",
              table(["setting", "subset size", "generated", "test acc per seed", "mean"],
                    [["without VAE augmentation", ex["subset_size"], 0, ", ".join(f(a, 3) for a in ex["without_vae_aug"]), f(ex["mean_without"], pct=True)],
                     ["with VAE augmentation", ex["subset_size"], ex["generated"], ", ".join(f(a, 3) for a in ex["with_vae_aug"]), f(ex["mean_with"], pct=True)]]), "",
              img("vae/vae_augmentation_original_vs_SYNTHETIC.png", "original vs SYNTHETIC"), img("vae/vae_latent_tsne.png", "latent t-SNE"),
              img("vae/vae_latent_pca.png", "latent PCA"), img("vae/vae_reconstructions.png", "reconstructions"), ""]

    # ---------------------------------------------------------------- 7 end to end
    L += ["## 7. End-to-end pipeline (OCR + extraction) on held-out documents", "",
          "Field-level precision/recall/F1 with normalised exact match (amounts compared on digits; text lower-cased "
          "alphanumerics). Extraction is scored with the true category (classification errors are reported separately). "
          "Line items are matched on their price.", ""]
    if e2e:
        r = e2e["results"]
        for key in [k for k in r if isinstance(r[k], dict) and "fields" in r[k]]:
            v = r[key]
            L += [f"**{key}** (n = {v['n_docs']} documents)", "",
                  table(["field", "precision", "recall", "F1", "TP", "FP", "FN"],
                        [[fl, f(m["precision"]), f(m["recall"]), f(m["f1"]), m["tp"], m["fp"], m["fn"]] for fl, m in v["fields"].items()]), ""]
            if v.get("line_items"):
                li = v["line_items"]
                L += [f"Line items: P {f(li['precision'])} · R {f(li['recall'])} · F1 {f(li['f1'])} (TP {li['tp']}, pred {li['pred']}, GT {li['gt']})", ""]
        L += ["**Classifier accuracy inside the pipeline:** " + ", ".join(f"{k}: {f(v, pct=True)}" for k, v in r["pipeline_classification_accuracy"].items()), ""]
        if r.get("runtime_seconds_mean"):
            L += ["**Mean runtime per document (s)** on " + r["device"] + ":", "", table(list(r["runtime_seconds_mean"]), [list(r["runtime_seconds_mean"].values())]),
                  "", f"Peak GPU memory during inference: {r['gpu_peak_mb_max']} MB. Reading-order method: {r['reading_order_method']}.", ""]
        L += ["### Final document testing (edge cases)", "",
              table(["file", "outcome", "pages", "predicted category", "fields correct", "note"],
                    [[e["file"], e["outcome"], e.get("pages", "-"), e.get("predicted_category", "-"), e.get("fields_correct", "-"),
                      (e.get("message") or "; ".join(e.get("warnings", [])))[:90]] for e in r["edge_cases"]]), ""]
    else:
        L += [NM, ""]
    e2v = load("end_to_end/end_to_end_results_validation.json")
    if e2v:
        L += ["### 7c. Unbiased extraction estimate – validation documents never inspected while writing the rules", ""]
        for key in [k for k in e2v["results"] if isinstance(e2v["results"][k], dict) and "fields" in e2v["results"][k]]:
            v = e2v["results"][key]
            L += [f"**{key} (validation)** (n = {v['n_docs']} documents)", "",
                  table(["field", "precision", "recall", "F1", "TP", "FP", "FN"],
                        [[fl, f(m["precision"]), f(m["recall"]), f(m["f1"]), m["tp"], m["fp"], m["fn"]] for fl, m in v["fields"].items()]), ""]
            if v.get("line_items"):
                li = v["line_items"]
                L += [f"Line items: P {f(li['precision'])} · R {f(li['recall'])} · F1 {f(li['f1'])}", ""]

    # ---------------------------------------------------------------- 7b seed variance
    L += seed_variance_section(cls)

    # ---------------------------------------------------------------- 8 fundamentals
    L += ["## 8. Neural-network fundamentals (NumPy, separate module)", "",
          "Full measured tables: `outputs/fundamentals/results.md` (embedded below). Java baseline run log: "
          "`outputs/fundamentals/java_baseline_run.txt`.", ""]
    if fund.exists():
        body = fund.read_text(encoding="utf-8").split("\n", 1)[1].replace("](", "](../outputs/fundamentals/")
        L += [body.replace("\n# ", "\n### ").replace("\n## ", "\n### "), ""]
    open_path = DOC / "EXPERIMENT_REPORT.md"
    extra = DOC / "EXPERIMENT_DISCUSSION.md"
    if extra.exists():
        L += [extra.read_text(encoding="utf-8")]
    open_path.write_text("\n".join(L), encoding="utf-8")
    print("wrote", open_path)


if __name__ == "__main__":
    main()
