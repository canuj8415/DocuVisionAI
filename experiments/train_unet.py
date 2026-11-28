"""Train the from-scratch U-Net for layout semantic segmentation on FUNSD.

Masks are rasterised from FUNSD entity boxes (5 classes incl. background) at 512x512.
Baseline: classical Otsu threshold + morphological dilation for text-vs-background,
compared with the U-Net's foreground (any non-background class) using binary IoU.
Usage: venv\\Scripts\\python experiments\\train_unet.py --epochs 40
"""
import argparse
import json

from common import ROOT, Timer, device, gpu_peak_mb, out_dir, plot_curves, save_json, set_seed

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from config.settings import DATA, SEG_CKPT, SEG_CLASSES, SEG_SIZE
from modules.layout.layout_models import Segmenter
from modules.layout.unet import UNet, dice_loss

NC = len(SEG_CLASSES)
DRAW_ORDER = [4, 3, 2, 1]  # other, answer, question, header (smaller/more specific last)


def make_mask(item):
    m = np.zeros((item["height"], item["width"]), np.uint8)
    for cls in DRAW_ORDER:
        for b, l in zip(item["boxes"], item["labels"]):
            if l == cls:
                x0, y0, x1, y1 = map(int, b)
                m[y0:y1 + 1, x0:x1 + 1] = l
    return m


class FunsdSeg(Dataset):
    def __init__(self, split, train=False):
        self.items = json.loads((DATA / "processed" / "funsd" / f"{split}.json").read_text())
        self.train = train
        self.cache = []
        for it in self.items:
            g = cv2.imread(str(ROOT / it["image"]), cv2.IMREAD_GRAYSCALE)
            self.cache.append((cv2.resize(g, (SEG_SIZE, SEG_SIZE), interpolation=cv2.INTER_AREA),
                               cv2.resize(make_mask(it), (SEG_SIZE, SEG_SIZE), interpolation=cv2.INTER_NEAREST)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        g, m = self.cache[i]
        g = g.astype(np.float32)
        if self.train:
            g = g * np.random.uniform(0.8, 1.2) + np.random.uniform(-20, 20) + np.random.normal(0, 5, g.shape)
        g = np.clip(g, 0, 255) / 255.0
        return torch.from_numpy(g.astype(np.float32))[None], torch.from_numpy(m.astype(np.int64))


def iou_scores(pred, gt):
    res = {}
    for c in range(1, NC):
        inter = np.logical_and(pred == c, gt == c).sum(); union = np.logical_or(pred == c, gt == c).sum()
        res[SEG_CLASSES[c]] = float(inter / union) if union else float("nan")
    fg_i = np.logical_and(pred > 0, gt > 0).sum(); fg_u = np.logical_or(pred > 0, gt > 0).sum()
    res["foreground_binary"] = float(fg_i / fg_u)
    res["pixel_acc"] = float((pred == gt).mean())
    return res


def otsu_baseline(gray):
    binv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    return (cv2.dilate(binv, np.ones((5, 9), np.uint8)) > 0).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42, help="extra seeds write to *_seed<N> files and never overwrite the deployed model")
    args = ap.parse_args()
    sfx = "" if args.seed == 42 else f"_seed{args.seed}"
    ckpt = SEG_CKPT if not sfx else SEG_CKPT.with_name(SEG_CKPT.stem + sfx + ".pt")
    set_seed(args.seed); dev = device(); od = out_dir("segmentation")
    tr, va, te = FunsdSeg("train", True), FunsdSeg("val"), FunsdSeg("test")
    tl = DataLoader(tr, args.bs, shuffle=True); vl = DataLoader(va, args.bs)
    model = UNet(1, NC, args.base).to(dev)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    hist = {"train_loss": [], "val_loss": [], "val_miou": []}
    best = -1
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with Timer() as tt:
        for ep in range(args.epochs):
            model.train(); ls = []
            for x, y in tl:
                x, y = x.to(dev), y.to(dev)
                out = model(x)
                loss = F.cross_entropy(out, y) + dice_loss(out, y, NC)
                opt.zero_grad(); loss.backward(); opt.step(); ls.append(loss.item())
            sched.step()
            model.eval(); vls, ious = [], []
            with torch.no_grad():
                for x, y in vl:
                    out = model(x.to(dev)); y = y.to(dev)
                    vls.append((F.cross_entropy(out, y) + dice_loss(out, y, NC)).item())
                    for p, g in zip(out.argmax(1).cpu().numpy(), y.cpu().numpy()):
                        s = iou_scores(p, g); ious.append(np.nanmean([s[c] for c in SEG_CLASSES[1:]]))
            miou = float(np.mean(ious))
            hist["train_loss"].append(float(np.mean(ls))); hist["val_loss"].append(float(np.mean(vls))); hist["val_miou"].append(miou)
            print(f"ep {ep + 1:02d} train {np.mean(ls):.4f} val {np.mean(vls):.4f} val mIoU {miou:.4f}", flush=True)
            if miou > best:
                best = miou
                torch.save({"model": model.state_dict(), "hparams": {"in_ch": 1, "n_classes": NC, "base": args.base},
                            "epoch": ep + 1, "val_miou": best}, ckpt)
    state = torch.load(ckpt, map_location=dev, weights_only=False); model.load_state_dict(state["model"]); model.eval()
    per, base_iou, unet_fg = [], [], []
    with torch.no_grad():
        for i in range(len(te)):
            x, y = te[i]
            p = model(x[None].to(dev)).argmax(1)[0].cpu().numpy(); g = y.numpy()
            per.append(iou_scores(p, g))
            b = otsu_baseline(te.cache[i][0])
            base_iou.append(np.logical_and(b, g > 0).sum() / np.logical_or(b, g > 0).sum())
            if i < 3 and not sfx:
                rgb = cv2.cvtColor(te.cache[i][0], cv2.COLOR_GRAY2RGB)
                vis = np.concatenate([rgb, Segmenter.overlay(rgb, g.astype(np.uint8)), Segmenter.overlay(rgb, p.astype(np.uint8))], 1)
                cv2.imwrite(str(od / f"unet_example_{i}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    test = {k: float(np.nanmean([d[k] for d in per])) for k in per[0]}
    test["mIoU"] = float(np.nanmean([test[c] for c in SEG_CLASSES[1:]]))
    test["baseline_otsu_foreground_iou"] = float(np.mean(base_iou))
    test.update({"best_epoch": state["epoch"], "best_val_miou": best, "train_minutes": round(tt.s / 60, 2),
                 "gpu_peak_mb": gpu_peak_mb(), "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
                 "hyperparams": {"epochs": args.epochs, "batch_size": args.bs, "optimizer": "Adam lr=1e-3 cosine",
                                 "loss": "CE + soft Dice", "input": f"{SEG_SIZE}x{SEG_SIZE} gray", "seed": args.seed}})
    print(json.dumps(test, indent=1))
    save_json({"history": hist, "test": test}, od / f"unet_results{sfx}.json")
    plot_curves(hist, ["train_loss", "val_loss"], od / f"unet_loss{sfx}.png", "U-Net loss")
    plot_curves(hist, ["val_miou"], od / f"unet_val_miou{sfx}.png", "U-Net validation mIoU")


if __name__ == "__main__":
    main()
