"""Fine-tune a COCO-pretrained detector on FUNSD layout regions and evaluate it.

Usage: venv\\Scripts\\python experiments\\train_detector.py --arch fasterrcnn --epochs 16
       venv\\Scripts\\python experiments\\train_detector.py --arch retinanet  --epochs 12
Outputs: models/detection/<arch>_funsd.pt, outputs/detection/<arch>_*.png/json
Metrics: COCO mAP@[.5:.95], mAP@0.5, per-class AP (torchmetrics), mean IoU of matched boxes,
         class confusion of matched boxes, latency, GPU memory.
"""
import argparse
import json
import math
import shutil

from pathlib import Path

from common import ROOT, Timer, device, gpu_peak_mb, out_dir, plot_confusion, plot_curves, save_json, set_seed

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou

from config.settings import DATA, DET_CKPT, LAYOUT_CLASSES, MODELS
from modules.layout.layout_models import build_detector, draw_boxes


class FunsdDet(Dataset):
    def __init__(self, split, train=False):
        self.items = json.loads((DATA / "processed" / "funsd" / f"{split}.json").read_text())
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = cv2.cvtColor(cv2.imread(str(ROOT / it["image"])), cv2.COLOR_BGR2RGB)
        if self.train:  # photometric augmentation only (flips would break document semantics)
            alpha, beta = np.random.uniform(0.75, 1.25), np.random.uniform(-25, 25)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        x = torch.from_numpy(img).permute(2, 0, 1).float() / 255
        boxes = torch.tensor(it["boxes"], dtype=torch.float32).reshape(-1, 4)
        return x, {"boxes": boxes, "labels": torch.tensor(it["labels"], dtype=torch.int64)}


def collate(b):
    return tuple(zip(*b))


@torch.no_grad()
def evaluate(model, loader, dev, full=False):
    model.eval()
    # Standard COCO setting (max 100 detections per page). Checked: raising the cap to 300 leaves mAR unchanged
    # (0.4728 for Faster R-CNN), so the 100 cap does not under-report here; torchmetrics returns map=-1 for other caps.
    metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
    n_cls = len(LAYOUT_CLASSES)
    cm = np.zeros((n_cls, n_cls), int)  # rows true (0=missed), cols pred (0=background / false positive)
    ious, times = [], []
    for xs, ts in loader:
        xs = [x.to(dev) for x in xs]
        with Timer() as tm:
            outs = model(xs)
            if dev.type == "cuda":
                torch.cuda.synchronize()
        times.append(tm.s / len(xs))
        outs = [{k: v.cpu() for k, v in o.items()} for o in outs]
        metric.update(outs, list(ts))
        if full:
            for o, t in zip(outs, ts):
                keep = o["scores"] >= 0.5
                pb, pl = o["boxes"][keep], o["labels"][keep]
                if len(t["boxes"]) == 0:
                    continue
                if len(pb) == 0:
                    for l in t["labels"]:
                        cm[l, 0] += 1
                    continue
                iou = box_iou(t["boxes"], pb)
                # one-to-one matching, highest IoU pairs first (greedy by IoU, as in COCO-style matching)
                used_g, used = set(), set()
                for flat in torch.argsort(iou.flatten(), descending=True).tolist():
                    gi, j = divmod(flat, iou.shape[1])
                    if iou[gi, j] < 0.5:
                        break
                    if gi in used_g or j in used:
                        continue
                    used_g.add(gi); used.add(j); cm[t["labels"][gi], pl[j]] += 1; ious.append(float(iou[gi, j]))
                for gi in range(len(t["boxes"])):
                    if gi not in used_g:
                        cm[t["labels"][gi], 0] += 1
                for j in range(len(pb)):
                    if j not in used:
                        cm[0, pl[j]] += 1
    r = metric.compute()
    res = {"map": float(r["map"]), "map_50": float(r["map_50"]), "map_75": float(r["map_75"]),
           "mar_100": float(r["mar_100"]),
           "per_class_ap": {LAYOUT_CLASSES[int(c)]: float(a) for c, a in zip(r["classes"], r["map_per_class"])},
           "latency_s_per_img": float(np.mean(times))}
    if full:
        res["mean_iou_matched"] = float(np.mean(ious)) if ious else 0.0
        res["confusion"] = cm.tolist()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="fasterrcnn")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--min_size", type=int, default=704)
    ap.add_argument("--max_size", type=int, default=960)
    ap.add_argument("--eval_only", default=None, metavar="TRAIN_LOG",
                    help="skip training: test the saved best checkpoint; history is parsed from TRAIN_LOG "
                         "(used when a run was killed by a system out-of-memory error after saving checkpoints)")
    args = ap.parse_args()
    set_seed(); dev = device(); od = out_dir("detection")
    if dev.type == "cuda":
        # keep allocations inside dedicated VRAM: on Windows an over-full GPU spills into shared system RAM,
        # which exhausted the commit limit (OpenCV/OpenBLAS out-of-memory) in an earlier run
        torch.cuda.set_per_process_memory_fraction(0.6)
    tr, va, te = FunsdDet("train", True), FunsdDet("val"), FunsdDet("test")
    print(f"train {len(tr)} val {len(va)} test {len(te)}")
    tl = DataLoader(tr, args.bs, shuffle=True, collate_fn=collate, num_workers=0)
    vl = DataLoader(va, 2, collate_fn=collate)
    model = build_detector(args.arch, min_size=args.min_size, max_size=args.max_size).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    lr = args.lr if args.arch.startswith("fasterrcnn") else args.lr / 2  # RetinaNet diverges at 0.01 with bs 2
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    total = args.epochs * len(tl); warm = min(200, len(tl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    hist = {"train_loss": [], "val_map": [], "val_map50": []}
    best, ckpt = -1, MODELS / "detection" / f"{args.arch}_funsd.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with Timer() as train_t:
        for ep in range(0 if args.eval_only else args.epochs):
            model.train(); losses = []
            for xs, ts in tl:
                xs = [x.to(dev) for x in xs]; ts = [{k: v.to(dev) for k, v in t.items()} for t in ts]
                with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                    loss = sum(model(xs, ts).values())
                opt.zero_grad(); scaler.scale(loss).backward()
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 10.0)
                scaler.step(opt); scaler.update(); sched.step()
                losses.append(loss.item())
            v = evaluate(model, vl, dev)
            hist["train_loss"].append(float(np.mean(losses))); hist["val_map"].append(v["map"]); hist["val_map50"].append(v["map_50"])
            print(f"ep {ep + 1:02d} loss {np.mean(losses):.4f} val mAP {v['map']:.4f} mAP50 {v['map_50']:.4f}", flush=True)
            if v["map"] > best:
                best = v["map"]
                torch.save({"arch": args.arch, "model": model.state_dict(), "epoch": ep + 1, "val_map": best,
                            "min_size": args.min_size, "max_size": args.max_size}, ckpt)
    train_peak = gpu_peak_mb()
    note = None
    if args.eval_only:
        import re as _re
        for ln in Path(args.eval_only).read_text(encoding="utf-8", errors="ignore").splitlines():
            m = _re.match(r"ep (\d+) loss ([\d.]+) val mAP ([\d.]+) mAP50 ([\d.]+)", ln)
            if m:
                hist["train_loss"].append(float(m[2])); hist["val_map"].append(float(m[3])); hist["val_map50"].append(float(m[4]))
        best = max(hist["val_map"]) if hist["val_map"] else best
        done = len(hist["val_map"])
        note = ("metrics re-computed from the saved best checkpoint (training time and peak GPU memory come from the original run)"
                if done >= args.epochs else
                f"training stopped after epoch {done}/{args.epochs} by a system out-of-memory error (Windows commit limit); "
                f"best saved checkpoint evaluated")
        train_peak = None
    state = torch.load(ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(state["model"])
    test = evaluate(model, DataLoader(te, 2, collate_fn=collate), dev, full=True)
    test.update({"arch": args.arch, "best_epoch": state["epoch"], "best_val_map": best,
                 "train_minutes": "Not Measured" if args.eval_only else round(train_t.s / 60, 2),
                 "train_gpu_peak_mb": train_peak, "note": note,
                 "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                 "hyperparams": {"epochs": args.epochs, "min_size": args.min_size, "max_size": args.max_size, "batch_size": args.bs, "lr": lr, "optimizer": "SGD m=0.9 wd=1e-4",
                                 "schedule": "linear warmup + cosine", "amp": dev.type == "cuda", "seed": 42, "deterministic_cudnn": False}})
    print(json.dumps({k: v for k, v in test.items() if k != "confusion"}, indent=1))
    save_json({"history": hist, "test": test}, od / f"{args.arch}_results.json")
    plot_curves(hist, ["train_loss"], od / f"{args.arch}_loss.png", f"{args.arch} training loss")
    plot_curves(hist, ["val_map", "val_map50"], od / f"{args.arch}_val_map.png", f"{args.arch} validation mAP")
    plot_confusion(test["confusion"], ["missed/bg"] + LAYOUT_CLASSES[1:], od / f"{args.arch}_confusion.png",
                   f"{args.arch} matched-box confusion (IoU>=0.5, score>=0.5)")
    model.eval()  # qualitative examples
    for k in range(3):
        x, t = te[k]
        with torch.no_grad():
            o = model([x.to(dev)])[0]
        img = (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        boxes = [{"bbox": b.tolist(), "label": LAYOUT_CLASSES[int(l)]} for b, l, s in
                 zip(o["boxes"].cpu(), o["labels"].cpu(), o["scores"].cpu()) if s >= 0.5]
        cv2.imwrite(str(od / f"{args.arch}_example_{k}.png"), cv2.cvtColor(draw_boxes(img, boxes), cv2.COLOR_RGB2BGR))
    if args.arch == "fasterrcnn":
        shutil.copy(ckpt, DET_CKPT) if ckpt != DET_CKPT else None


if __name__ == "__main__":
    main()
