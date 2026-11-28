"""Visualise 2D convolution in the trained classifier: first-layer filters of the fine-tuned
ResNet-18, feature maps of conv1 / layer1 / layer3 for one test document, and a hand-made
2D convolution (Sobel edge kernels) computed with NumPy to show the operation itself.
Usage: venv\\Scripts\\python experiments\\visualize_conv.py
"""
from common import ROOT, out_dir

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from config.settings import CLS_CKPT, DATA
from modules.classification.classifier import DocClassifier


def conv2d_numpy(img, k):
    """Plain 'valid' 2D cross-correlation (what deep-learning 'convolution' layers compute)."""
    kh, kw = k.shape
    H, W = img.shape
    out = np.zeros((H - kh + 1, W - kw + 1))
    for i in range(kh):
        for j in range(kw):
            out += k[i, j] * img[i:i + H - kh + 1, j:j + W - kw + 1]
    return out


def main():
    od = out_dir("conv_visualization")
    clf = DocClassifier(CLS_CKPT, "cpu")
    m = clf.model
    w = m.conv1.weight.detach().numpy()  # (64,3,7,7)
    fig, axs = plt.subplots(8, 8, figsize=(8, 8))
    for k, ax in enumerate(axs.flat):
        f = w[k].mean(0); ax.imshow(f, cmap="gray"); ax.axis("off")
    plt.suptitle("ResNet-18 conv1 filters (7x7, channel-mean) after fine-tuning"); plt.tight_layout()
    plt.savefig(od / "conv1_filters.png", dpi=120); plt.close()

    f = sorted((DATA / "processed" / "classification" / "test" / "Invoice").glob("*.png"))[0]
    img = Image.open(f).convert("RGB")
    x = clf.tf(img).unsqueeze(0)
    feats = {}
    hooks = [getattr(m, n).register_forward_hook(lambda mod, i, o, n=n: feats.__setitem__(n, o.detach()))
             for n in ("conv1", "layer1", "layer3")]
    with torch.no_grad():
        m(x)
    for h in hooks:
        h.remove()
    fig, axs = plt.subplots(3, 7, figsize=(14, 6.5))
    for r, n in enumerate(("conv1", "layer1", "layer3")):
        fm = feats[n][0]
        axs[r, 0].imshow(img.convert("L").resize((224, 224)), cmap="gray"); axs[r, 0].set_title(f"input → {n}", fontsize=8)
        top = fm.mean((1, 2)).argsort(descending=True)[:6]
        for c, ch in enumerate(top):
            axs[r, c + 1].imshow(fm[ch], cmap="viridis"); axs[r, c + 1].set_title(f"{n} ch{int(ch)} {tuple(fm.shape[1:])}", fontsize=7)
    for ax in axs.flat:
        ax.axis("off")
    plt.suptitle("Feature maps: early layers respond to strokes/lines, deeper layers to layout blocks"); plt.tight_layout()
    plt.savefig(od / "feature_maps.png", dpi=120); plt.close()

    g = np.asarray(img.convert("L").resize((400, 520)), dtype=np.float32) / 255
    sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
    ex, ey = conv2d_numpy(g, sx), conv2d_numpy(g, sx.T)
    fig, axs = plt.subplots(1, 4, figsize=(14, 4.5))
    for ax, im, t in zip(axs, [g, np.abs(ex), np.abs(ey), np.hypot(ex, ey)],
                         ["input", "Sobel-x (vertical strokes)", "Sobel-y (horizontal lines / rules)", "gradient magnitude"]):
        ax.imshow(im, cmap="gray"); ax.set_title(t, fontsize=9); ax.axis("off")
    plt.suptitle("2D convolution computed from scratch in NumPy (3x3 kernels, valid padding)"); plt.tight_layout()
    plt.savefig(od / "numpy_conv2d_sobel.png", dpi=120); plt.close()
    print("saved", od)


if __name__ == "__main__":
    main()
