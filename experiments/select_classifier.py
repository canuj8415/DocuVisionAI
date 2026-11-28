"""Choose the deployed document classifier with a rule fixed IN ADVANCE that uses validation data only,
and report per-source test accuracy (dataset-bias check).

Selection rule (stated before looking at the result):
    score(variant) = mean over seeds of  0.5 * real-validation accuracy (174 images)
                                       + 0.5 * synthetic-validation accuracy (12 digital docs, separate seed)
The variant with the higher score is deployed (its seed-42 checkpoint). Test splits are NOT used for the choice.
Variants: "resnet18" (public data only) vs "resnet18_plus_synth" (+20 synthetic training docs).
Run after training: venv\\Scripts\\python experiments\\select_classifier.py
"""
import csv
import json
import shutil
from collections import defaultdict

from common import ROOT, device, out_dir, save_json

import numpy as np
import torch
from PIL import Image

from config.settings import CATEGORIES, CLS_CKPT, DATA, MODELS
from modules.classification.classifier import build_classifier, eval_transform


def load(tag, dev):
    st = torch.load(MODELS / "classification" / f"{tag}.pt", map_location=dev, weights_only=False)
    m = build_classifier(st["arch"], pretrained=False).to(dev).eval()
    m.load_state_dict(st["model"])
    return m


@torch.no_grad()
def acc_on(model, items, dev):
    tf = eval_transform()
    ok = []
    for path, label in items:
        x = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(dev)
        ok.append(int(model(x).argmax(1).item() == CATEGORIES.index(label)))
    return float(np.mean(ok)) if ok else None, ok


def main():
    dev = device(); od = out_dir("classification")
    res = json.loads((od / "classification_results.json").read_text(encoding="utf-8"))["models"]
    sval = json.loads((DATA / "synthetic" / "validation" / "ground_truth.json").read_text(encoding="utf-8"))
    syn_items = [(DATA / "synthetic" / "validation" / d["file"], d["category"]) for d in sval]
    test_rows = list(csv.DictReader(open(DATA / "test" / "manifest.csv", encoding="utf-8")))
    test_items = [(ROOT / r["file"], r["class"]) for r in test_rows]
    report = {"rule": "mean over seeds of 0.5*real-val acc + 0.5*synthetic-val acc; test data not used", "variants": {}}
    for base in ("resnet18", "resnet18_plus_synth"):
        tags = [t for t in res if t == base or t.startswith(base + "_seed")]
        runs = []
        for t in sorted(tags):
            if not (MODELS / "classification" / f"{t}.pt").exists():
                continue
            m = load(t, dev)
            sacc, _ = acc_on(m, syn_items, dev)
            runs.append({"tag": t, "real_val_acc": res[t]["best_val_acc"], "synthetic_val_acc": sacc,
                         "score": 0.5 * res[t]["best_val_acc"] + 0.5 * sacc, "test_acc": res[t]["accuracy"]})
            del m
        report["variants"][base] = {"runs": runs, "mean_score": float(np.mean([r["score"] for r in runs])),
                                    "mean_real_val": float(np.mean([r["real_val_acc"] for r in runs])),
                                    "mean_synthetic_val": float(np.mean([r["synthetic_val_acc"] for r in runs])),
                                    "n_seeds": len(runs)}
        print(base, json.dumps(report["variants"][base], indent=1))
    best = max(report["variants"], key=lambda k: report["variants"][k]["mean_score"])
    shutil.copy(MODELS / "classification" / f"{best}.pt", CLS_CKPT)
    # per-source test accuracy of both seed-42 models (does the model recognise the class or the dataset?)
    per_source = {}
    for tag in ("resnet18", "resnet18_plus_synth"):
        m = load(tag, dev)
        _, ok = acc_on(m, test_items, dev)
        d = defaultdict(list)
        for r, o in zip(test_rows, ok):
            d[f'{r["class"]} / {r["source"]}'].append(o)
        per_source[tag] = {k: {"n": len(v), "accuracy": round(float(np.mean(v)), 4)} for k, v in sorted(d.items())}
        del m
    report["per_source_test_accuracy"] = per_source
    report["deployed"] = best
    save_json(report, od / "model_selection.json")
    reason = (f"Chosen by a validation-only rule fixed in advance: mean over {report['variants'][best]['n_seeds']} seeds of "
              f"0.5*real-validation accuracy + 0.5*synthetic-validation accuracy (12 separately generated digital documents). "
              f"Scores: resnet18 {report['variants']['resnet18']['mean_score']:.3f}, "
              f"resnet18_plus_synth {report['variants']['resnet18_plus_synth']['mean_score']:.3f}. Test data was not used for the choice.")
    (MODELS / "classification" / "DEPLOYED.json").write_text(json.dumps(
        {"tag": best, "file": "models/classification/resnet18_doccls.pt", "reason": reason}, indent=2), encoding="utf-8")
    print("DEPLOYED:", best, "\n", reason)


if __name__ == "__main__":
    main()
