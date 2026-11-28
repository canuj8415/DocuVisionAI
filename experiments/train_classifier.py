"""Train and compare document classifiers (Application Form / Invoice / Receipt).

Architectures: simplecnn (scratch baseline), resnet18_frozen (feature extraction),
resnet18 (fine-tuned, MAIN model), googlenet (fine-tuned, comparison).
Data: data/processed/classification/{train,validation,test}/<class>/*.png (built by
scripts/prepare_datasets.py, original dataset splits preserved, near-duplicates removed).
Extra checks: synthetic held-out documents (out-of-distribution) and robustness to
blur / noise / rotation / JPEG / low contrast.
Usage: venv\\Scripts\\python experiments\\train_classifier.py --archs simplecnn resnet18_frozen resnet18 googlenet
"""
import argparse
import json
import shutil

from common import ROOT, Timer, device, gpu_peak_mb, out_dir, plot_confusion, plot_curves, save_json, set_seed

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from config.settings import CATEGORIES, CLS_CKPT, DATA, MODELS
from modules.classification.classifier import build_classifier, eval_transform, train_transform

CLS_DIR = DATA / "processed" / "classification"
CFG = {  # epochs, lr  (chosen on the validation split)
    "simplecnn": (20, 1e-3), "resnet18_frozen": (10, 1e-3), "resnet18": (10, 1e-4), "googlenet": (10, 1e-4)}


class CachedFolder(ImageFolder):
    """ImageFolder that decodes every image once and keeps a downsized copy in RAM
    (decoding ~1000 px PNGs every epoch was the bottleneck). Eval images are cached at the
    exact inference size so evaluation matches DocClassifier.predict."""

    def __init__(self, root, transform, size):
        super().__init__(root, transform=transform)
        self.cache = [Image.open(p).convert("RGB").resize(size, Image.BILINEAR) for p, _ in self.samples]

    def __getitem__(self, i):
        return self.transform(self.cache[i]), self.targets[i]


def loaders(bs=32):
    tr = CachedFolder(CLS_DIR / "train", train_transform(), (256, 256))
    va = CachedFolder(CLS_DIR / "validation", eval_transform(), (224, 224))
    te = CachedFolder(CLS_DIR / "test", eval_transform(), (224, 224))
    assert tr.classes == sorted(CATEGORIES), tr.classes
    # num_workers=0: each Windows worker re-loads the CUDA DLLs (~1 GB commit) -> paging-file errors on 16 GB RAM
    return tr, va, te, [DataLoader(d, bs, shuffle=(d is tr), num_workers=0) for d in (tr, va, te)]


def to_cat(idx_classes, k):
    return CATEGORIES.index(idx_classes[k])  # ImageFolder sorts names alphabetically; map to CATEGORIES order


@torch.no_grad()
def predict(model, loader, dev):
    model.eval(); ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(dev)).softmax(1).cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def metrics(y, p):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "macro_precision": float(pr), "macro_recall": float(rc), "macro_f1": float(f1)}


RUN_SEED = 42


def train_one(arch, tr, va, te, tl, vl, testl, dev, od, targets=None, tag=None):
    set_seed(RUN_SEED)
    tag = tag or arch
    epochs, lr = CFG[arch]
    # model outputs are in ImageFolder (alphabetical) index order during training
    model = build_classifier(arch).to(dev)
    counts = np.bincount(targets if targets is not None else tr.targets, minlength=3)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32, device=dev))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best, ck = -1, MODELS / "classification" / f"{tag}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with Timer() as tt:
        for ep in range(epochs):
            model.train(); ls, correct, n = [], 0, 0
            for x, y in tl:
                x, y = x.to(dev), y.to(dev)
                out = model(x); loss = crit(out, y)
                opt.zero_grad(); loss.backward(); opt.step()
                ls.append(loss.item()); correct += (out.argmax(1) == y).sum().item(); n += len(y)
            sched.step()
            yv, pv = predict(model, vl, dev)
            vloss = float(nn.functional.nll_loss(torch.log(torch.tensor(pv) + 1e-9), torch.tensor(yv)))
            vacc = float((pv.argmax(1) == yv).mean())
            for k, v in zip(hist, [np.mean(ls), correct / n, vloss, vacc]):
                hist[k].append(float(v))
            print(f"[{tag}] ep {ep + 1:02d} loss {np.mean(ls):.4f} acc {correct / n:.4f} val_loss {vloss:.4f} val_acc {vacc:.4f}", flush=True)
            if vacc > best:
                best = vacc
                torch.save({"arch": arch, "model": model.state_dict(), "classes": tr.classes, "epoch": ep + 1}, ck)
    state = torch.load(ck, map_location=dev, weights_only=False); model.load_state_dict(state["model"])
    yt, pt = predict(model, testl, dev)
    res = metrics(yt, pt)
    with Timer() as inf:
        predict(model, testl, dev)
    res.update({"arch": arch, "tag": tag, "best_epoch": state["epoch"], "best_val_acc": best, "train_minutes": round(tt.s / 60, 2),
                "gpu_peak_mb": gpu_peak_mb(), "ms_per_image": round(1000 * inf.s / len(te), 2),
                "trainable_params_m": round(sum(p.numel() for p in params) / 1e6, 3),
                "hyperparams": {"epochs": epochs, "lr": lr, "optimizer": "AdamW wd=1e-4 cosine", "batch": 32,
                                "loss": "class-weighted cross-entropy", "seed": RUN_SEED},
                "confusion": confusion_matrix(yt, pt.argmax(1), labels=[0, 1, 2]).tolist(),
                "report": classification_report(yt, pt.argmax(1), target_names=tr.classes, output_dict=True, zero_division=0)})
    plot_curves(hist, ["train_loss", "val_loss"], od / f"{tag}_loss.png", f"{tag} loss")
    plot_curves(hist, ["train_acc", "val_acc"], od / f"{tag}_acc.png", f"{tag} accuracy")
    plot_confusion(res["confusion"], tr.classes, od / f"{tag}_confusion.png", f"{tag} – test confusion")
    return model, res, hist, (yt, pt)


def synthetic_eval(model, classes, dev):
    gt = ROOT / "data" / "synthetic" / "test" / "ground_truth.json"
    if not gt.exists():
        return "Not Measured (synthetic test set missing)"
    tf, rows = eval_transform(), json.loads(gt.read_text())
    y, p = [], []
    model.eval()
    with torch.no_grad():
        for r in rows:
            f = gt.parent / r["file"]
            if f.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            x = tf(Image.open(f).convert("RGB")).unsqueeze(0).to(dev)
            p.append(int(model(x).argmax(1))); y.append(classes.index(r["category"]))
    return {"n": len(y), "accuracy": float(np.mean(np.array(y) == np.array(p))) if y else None,
            "confusion": confusion_matrix(y, p, labels=[0, 1, 2]).tolist() if y else None}


def robustness(model, te, dev):
    tf = eval_transform()
    perturb = {
        "clean": lambda im: im,
        "gaussian_blur": lambda im: cv2.GaussianBlur(im, (7, 7), 2),
        "gaussian_noise": lambda im: np.clip(im + np.random.default_rng(0).normal(0, 20, im.shape), 0, 255).astype(np.uint8),
        "rotation_5deg": lambda im: cv2.warpAffine(im, cv2.getRotationMatrix2D((im.shape[1] / 2, im.shape[0] / 2), 5, 1),
                                                   (im.shape[1], im.shape[0]), borderValue=(255, 255, 255)),
        "jpeg_q15": lambda im: cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 15])[1], cv2.IMREAD_COLOR),
        "low_contrast": lambda im: (im.astype(np.float32) * 0.4 + 140).astype(np.uint8),
    }
    out = {}
    model.eval()
    for name, fn in perturb.items():
        ok = 0
        with torch.no_grad():
            for path, y in te.samples:
                im = cv2.imread(path)
                x = tf(Image.fromarray(cv2.cvtColor(fn(im), cv2.COLOR_BGR2RGB))).unsqueeze(0).to(dev)
                ok += int(model(x).argmax(1).item() == y)
        out[name] = round(ok / len(te.samples), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", nargs="+", default=["simplecnn", "resnet18_frozen", "resnet18", "googlenet"])
    ap.add_argument("--add_synthetic", type=int, default=0,
                    help="also train on the 20 SYNTHETIC training documents, repeated K times (held-out synthetic test untouched)")
    ap.add_argument("--seed", type=int, default=42, help="extra seeds are saved as <arch>[_plus_synth]_seed<N>; never deployed")
    args = ap.parse_args()
    global RUN_SEED
    RUN_SEED = args.seed
    set_seed(args.seed)
    dev = device(); od = out_dir("classification")
    tr, va, te, (tl, vl, testl) = loaders()
    split_counts = {s: {c: len(list((CLS_DIR / s / c).glob("*.png"))) for c in tr.classes} for s in ("train", "validation", "test")}
    print("split counts", split_counts)
    allres = {"split_counts": split_counts, "models": {}}
    prev = od / "classification_results.json"
    if prev.exists():
        allres["models"] = json.loads(prev.read_text()).get("models", {})
    targets, tag_sfx = None, ""
    if args.add_synthetic:
        from torch.utils.data import ConcatDataset
        gt = json.loads((ROOT / "data" / "synthetic" / "train" / "ground_truth.json").read_text())
        tf = train_transform()
        syn = [(Image.open(ROOT / "data" / "synthetic" / "train" / d["file"]).convert("RGB").resize((256, 256), Image.BILINEAR),
                tr.classes.index(d["category"])) for d in gt]
        syn_ds = [(img, y) for img, y in syn] * args.add_synthetic

        class SynDS(torch.utils.data.Dataset):
            def __len__(self):
                return len(syn_ds)

            def __getitem__(self, i):
                return tf(syn_ds[i][0]), syn_ds[i][1]
        tl = DataLoader(ConcatDataset([tr, SynDS()]), 32, shuffle=True, num_workers=0)
        targets = list(tr.targets) + [y for _, y in syn_ds]
        tag_sfx = "_plus_synth"
        print(f"added {len(syn)} synthetic training docs x{args.add_synthetic}")
    if args.seed != 42:
        tag_sfx += f"_seed{args.seed}"
    for arch in args.archs:
        tag = arch + tag_sfx
        model, res, hist, (yt, pt) = train_one(arch, tr, va, te, tl, vl, testl, dev, od, targets, tag)
        res["synthetic_ood_test"] = synthetic_eval(model, tr.classes, dev)
        if arch == "resnet18":
            res["robustness_test_accuracy"] = robustness(model, te, dev)
            # the deployed checkpoint is chosen separately by experiments/select_classifier.py (validation-only rule)
            wrong = [(te.samples[i][0], tr.classes[yt[i]], tr.classes[pt[i].argmax()], float(pt[i].max()))
                     for i in np.where(pt.argmax(1) != yt)[0]]
            res["misclassified"] = [{"file": str(w[0]), "true": w[1], "pred": w[2], "conf": w[3]} for w in wrong]
        allres["models"][tag] = dict(res, history=hist)
        print(json.dumps({k: v for k, v in res.items() if k not in ("report", "misclassified")}, indent=1))
        save_json(allres, prev)


if __name__ == "__main__":
    main()
