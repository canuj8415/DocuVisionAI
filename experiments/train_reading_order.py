"""Train/evaluate the Transformer reading-order model.

Train : 20,000 SYNTHETIC layouts (modules/reading_order/synthetic_layouts.py), val 1,000.
Test  : (a) 1,000 held-out synthetic layouts (different seed),
        (b) REAL receipts: CORD-v2 test split, text lines ordered by annotated row_id
            (left-to-right inside a row) - a real-data sanity check.
Baseline: line-grouping heuristic (top->bottom, left->right).
Metrics: exact sequence accuracy, position accuracy, Kendall tau.
Usage: venv\\Scripts\\python experiments\\train_reading_order.py --epochs 20
"""
import argparse
import io
import json

from common import Timer, device, out_dir, plot_curves, save_json, set_seed

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from config.settings import DATA, RO_CKPT
from modules.reading_order.model import (ReadingOrderTransformer, box_features, pairwise_rank_loss,
                                         sequence_metrics, xy_sort_baseline)
from modules.reading_order.synthetic_layouts import generate_page


def synth_set(n, seed):
    rng = np.random.default_rng(seed)
    return [generate_page(rng) for _ in range(n)]


def cord_pages():
    """Real receipts: one box per annotated text line, GT order by (row_id, x)."""
    import pandas as pd
    files = sorted((DATA / "raw" / "cord").glob("test-*.parquet"))
    if not files:
        return []
    pages = []
    for _, row in pd.read_parquet(files[0]).iterrows():
        gt = json.loads(row["ground_truth"])
        w, h = gt["meta"]["image_size"]["width"], gt["meta"]["image_size"]["height"]
        lines = []
        for vl in gt["valid_line"]:
            for wd in vl["words"]:
                q = wd["quad"]
                lines.append((wd["row_id"], min(q["x1"], q["x4"]), [min(q["x1"], q["x4"]), min(q["y1"], q["y2"]),
                                                                    max(q["x2"], q["x3"]), max(q["y3"], q["y4"])]))
        # merge words of the same row into one line box (OCR engines return line-level boxes)
        rows = {}
        for rid, x, b in lines:
            rows.setdefault(rid, []).append(b)
        boxes = []
        for rid in sorted(rows):
            bs = np.array(rows[rid]); boxes.append([bs[:, 0].min(), bs[:, 1].min(), bs[:, 2].max(), bs[:, 3].max()])
        if len(boxes) >= 2:
            pages.append((np.array(boxes, np.float32), float(w), float(h)))
    return pages


def batchify(pages, rng):
    feats, pos = [], []
    for b, w, h in pages:
        perm = rng.permutation(len(b))           # shuffle: model never sees the true order
        feats.append(torch.from_numpy(box_features(b[perm], w, h)))
        pos.append(torch.from_numpy(np.argsort(perm).argsort().astype(np.float32)))  # GT position of each shuffled box
    f = pad_sequence(feats, batch_first=True)
    p = pad_sequence(pos, batch_first=True, padding_value=-1)
    mask = pad_sequence([torch.zeros(len(x), dtype=torch.bool) for x in feats], batch_first=True, padding_value=True)
    return f, p, mask


@torch.no_grad()
def evaluate(model, pages, dev, seed=0):
    rng = np.random.default_rng(seed)
    model.eval()
    res = {"transformer": [], "baseline": []}
    for b, w, h in pages:
        perm = rng.permutation(len(b)); bp = b[perm]
        s = model(torch.from_numpy(box_features(bp, w, h))[None].to(dev))[0].cpu().numpy()
        # predicted order expressed in ORIGINAL indices: perm[argsort(score)]
        res["transformer"].append(sequence_metrics(perm[np.argsort(s, kind="stable")], len(b)))
        res["baseline"].append(sequence_metrics(perm[xy_sort_baseline(bp)], len(b)))
    return {k: {m: float(np.mean([d[m] for d in v])) for m in v[0]} for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42, help="extra seeds write to *_seed<N> files and never overwrite the deployed model")
    args = ap.parse_args()
    sfx = "" if args.seed == 42 else f"_seed{args.seed}"
    ckpt = RO_CKPT if not sfx else RO_CKPT.with_name(RO_CKPT.stem + sfx + ".pt")
    set_seed(args.seed); dev = device(); od = out_dir("reading_order")
    train, val, test = synth_set(args.n_train, 1), synth_set(1000, 2), synth_set(1000, 3)
    cord = cord_pages()
    print(f"synthetic train {len(train)} val {len(val)} test {len(test)}; CORD real test pages {len(cord)}")
    hp = {"d_model": 128, "nhead": 4, "layers": 4, "dropout": 0.1}
    model = ReadingOrderTransformer(**hp).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 3e-4, weight_decay=1e-2)
    steps = args.epochs * (len(train) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    rng = np.random.default_rng(0)
    hist = {"train_loss": [], "val_exact": [], "val_tau": []}
    best = -1
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    with Timer() as tt:
        for ep in range(args.epochs):
            model.train(); idx = rng.permutation(len(train)); ls = []
            for k in range(len(train) // args.bs):
                f, p, m = batchify([train[i] for i in idx[k * args.bs:(k + 1) * args.bs]], rng)
                f, p, m = f.to(dev), p.to(dev), m.to(dev)
                loss = pairwise_rank_loss(model(f, m), p, m)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); ls.append(loss.item())
            v = evaluate(model, val, dev)["transformer"]
            hist["train_loss"].append(float(np.mean(ls))); hist["val_exact"].append(v["exact"]); hist["val_tau"].append(v["kendall_tau"])
            print(f"ep {ep + 1:02d} loss {np.mean(ls):.4f} val exact {v['exact']:.3f} tau {v['kendall_tau']:.4f}", flush=True)
            if v["kendall_tau"] > best:
                best = v["kendall_tau"]
                torch.save({"model": model.state_dict(), "hparams": hp, "epoch": ep + 1}, ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["model"])
    results = {"synthetic_test": evaluate(model, test, dev, 7),
               "cord_real_test": evaluate(model, cord, dev, 7) if cord else "Not Measured (CORD not downloaded)",
               "train_minutes": round(tt.s / 60, 2), "hyperparams": dict(hp, epochs=args.epochs, batch=args.bs,
                                                                          optimizer="AdamW + OneCycle(max 1e-3)", n_train=args.n_train, seed=args.seed)}
    print(json.dumps(results, indent=1))
    save_json({"history": hist, "results": results}, od / f"reading_order_results{sfx}.json")
    plot_curves(hist, ["train_loss"], od / f"ro_loss{sfx}.png", "Reading-order ranking loss")
    plot_curves(hist, ["val_exact", "val_tau"], od / f"ro_val{sfx}.png", "Validation sequence accuracy / Kendall tau")
    # qualitative: one synthetic two-column page, transformer vs heuristic order
    b, w, h = test[0]
    with torch.no_grad():
        s = model(torch.from_numpy(box_features(b, w, h))[None].to(dev))[0].cpu().numpy()
    fig, axs = plt.subplots(1, 2, figsize=(10, 7))
    for ax, order, name in [(axs[0], np.argsort(s), "Transformer"), (axs[1], xy_sort_baseline(b), "Line heuristic")]:
        for r, i in enumerate(order):
            x0, y0, x1, y1 = b[i]
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color="tab:green" if i == r else "tab:red"))
            ax.text(x0, y0, str(r), fontsize=6)
        ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.set_title(f"{name} (green = correct position)")
    plt.tight_layout(); plt.savefig(od / f"ro_example{sfx}.png", dpi=120); plt.close()


if __name__ == "__main__":
    main()
