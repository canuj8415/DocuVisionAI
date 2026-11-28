"""Draw the system and model architecture diagrams (PNG) into documentation/diagrams/.
Run: venv\\Scripts\\python scripts\\make_diagrams.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from config.settings import ROOT  # noqa: E402

OUT = ROOT / "documentation" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)
BG, CARD, ACC, TXT, SUB = "#0B1220", "#17243A", "#3B82F6", "#F8FAFC", "#94A3B8"


def box(ax, x, y, w, h, title, sub="", color=CARD, edge=ACC):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec=edge, lw=1.5))
    ax.text(x + w / 2, y + h * (0.62 if sub else 0.5), title, ha="center", va="center", color=TXT, fontsize=9.5, weight="bold")
    if sub:
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", color=SUB, fontsize=7.5)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=SUB, lw=1.3))


def canvas(w, h, title):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    ax.text(0.3, h - 0.4, title, color=TXT, fontsize=13, weight="bold", va="center")
    return fig, ax


def system():
    fig, ax = canvas(16, 7.5, "DocuVision AI – System Architecture (all processing local)")
    box(ax, 0.3, 3.2, 2.0, 1.2, "Streamlit UI", "upload · review · edit", "#111C2E")
    stages = [("Loader", "PyMuPDF / OpenCV\nPDF pages, PNG/JPG"), ("Preprocessing", "resize · denoise · CLAHE\ndeskew · threshold"),
              ("Classifier", "ResNet-18 (fine-tuned)\nForm / Invoice / Receipt"), ("Layout detection", "Faster R-CNN R50-FPN\nFUNSD regions"),
              ("Segmentation", "U-Net (scratch)\n5-class mask"), ("OCR", "PaddleOCR PP-OCRv5\n(CPU)"),
              ("Reading order", "Transformer encoder\nranking"), ("Extraction", "rules + regex +\nBERT NER")]
    W, Hb, X0 = 2.25, 1.25, 2.8
    pos = [(X0 + (i % 4) * 2.65, 4.6 if i < 4 else 2.4) for i in range(8)]
    for (x, y), (t, s) in zip(pos, stages):
        box(ax, x, y, W, Hb, t, s)
    for i in range(7):
        (xa, ya), (xb, yb) = pos[i], pos[i + 1]
        if i == 3:  # wrap from end of row 1 to start of row 2
            arrow(ax, (xa + W / 2, ya), (xb + W / 2, yb + Hb))
        else:
            arrow(ax, (xa + W, ya + Hb / 2), (xb, yb + Hb / 2))
    arrow(ax, (2.3, 3.8), (pos[0][0], pos[0][1] + 0.4))
    box(ax, 13.6, 3.9, 2.1, 1.2, "Results dashboard", "boxes · masks · text\nfields · Save/Reset", "#111C2E")
    arrow(ax, (pos[7][0] + W, pos[7][1] + Hb / 2), (13.6, 4.3))
    box(ax, 13.6, 2.0, 2.1, 1.1, "Export", "Excel (openpyxl)\nPDF (ReportLab)", "#111C2E")
    arrow(ax, (14.65, 3.9), (14.65, 3.1))
    box(ax, 2.9, 0.2, 6.2, 1.0, "Offline training (experiments/)", "FUNSD · CORD-v2 · katanaml invoices · RVL-CDIP subset · synthetic layouts", "#111C2E", SUB)
    box(ax, 9.4, 0.2, 3.9, 1.0, "Separate NumPy module", "neural fundamentals · learning rules · Java baseline", "#111C2E", SUB)
    ax.text(0.3, 6.4, "Temporary files are deleted after processing · no login · no history · no cloud calls", color=SUB, fontsize=8.5)
    fig.savefig(OUT / "system_architecture.png", dpi=150, facecolor=BG); plt.close(fig)


def models():
    fig, ax = canvas(16, 10, "DocuVision AI – Model Architectures")
    ax.text(0.3, 8.9, "1  Document classifier – ResNet-18 transfer learning", color=ACC, fontsize=10.5, weight="bold")
    seq = [("Input", "3×224×224 gray"), ("Conv7×7 s2\n+BN+ReLU", "64"), ("MaxPool", ""), ("4 residual stages", "64-128-256-512\n(2 BasicBlocks each)"),
           ("Global AvgPool", "512"), ("FC (new)", "512→3"), ("Softmax", "class probs")]
    for i, (t, s) in enumerate(seq):
        box(ax, 0.3 + i * 2.2, 7.6, 2.0, 1.0, t, s)
        if i:
            arrow(ax, (0.3 + i * 2.2 - 0.2, 8.1), (0.3 + i * 2.2, 8.1))
    ax.text(0.3, 7.3, "ImageNet weights, all layers fine-tuned · AdamW lr 1e-4 · class-weighted cross-entropy · residual: y = F(x) + x", color=SUB, fontsize=8)
    ax.text(0.3, 6.7, "2  Layout detector – Faster R-CNN (two-stage)", color=ACC, fontsize=10.5, weight="bold")
    seq = [("Page image", "≈800–1100 px"), ("ResNet-50\nbackbone", "COCO weights"), ("FPN", "multi-scale\nfeatures"), ("RPN", "anchors →\nproposals"),
           ("RoIAlign", "7×7 per RoI"), ("Box head", "cls (5) + bbox\nregression"), ("NMS", "regions")]
    for i, (t, s) in enumerate(seq):
        box(ax, 0.3 + i * 2.2, 5.4, 2.0, 1.0, t, s)
        if i:
            arrow(ax, (0.3 + i * 2.2 - 0.2, 5.9), (0.3 + i * 2.2, 5.9))
    ax.text(0.3, 5.1, "Loss = RPN objectness + RPN box + classifier CE + box smooth-L1 · SGD m0.9 lr 0.01 · comparison: RetinaNet (one-stage, focal loss)", color=SUB, fontsize=8)
    ax.text(0.3, 4.5, "3  U-Net segmentation (implemented from scratch)", color=ACC, fontsize=10.5, weight="bold")
    enc = [("1×512²", 3.2), ("16", 3.0), ("32", 2.6), ("64", 2.2), ("128", 1.8)]
    for i, (t, y) in enumerate(enc):
        box(ax, 0.3 + i * 0.9, y - 0.2, 0.8, 0.6, t)
    box(ax, 4.9, 1.2, 1.0, 0.6, "256", "bottleneck")
    for i, (t, y) in enumerate(reversed(enc[1:])):
        box(ax, 6.2 + i * 0.9, y - 0.2, 0.8, 0.6, t)
    box(ax, 9.9, 3.0, 1.1, 0.6, "1×1 conv", "5 classes")
    ax.text(0.3, 0.8, "DoubleConv(3×3-BN-ReLU)×2 · MaxPool ↓ · ConvTranspose ↑ · skip concatenations · loss = CE + soft Dice", color=SUB, fontsize=8)
    ax.text(11.4, 4.5, "4  Reading-order Transformer", color=ACC, fontsize=10.5, weight="bold")
    for i, (t, s) in enumerate([("Box set", "N×10 geometry"), ("Linear embed", "d=128"), ("4× Encoder", "4-head self-attn\nno pos. enc."), ("Score head", "sort ↑")]):
        box(ax, 11.4, 3.5 - i * 0.85, 2.2, 0.7, t, s)
    ax.text(13.75, 2.2, "pairwise\nranking loss\nsoftplus(sᵢ−sⱼ)", color=SUB, fontsize=8)
    ax.text(11.4, 0.55, "5  Conv VAE: 64² → 4 strided convs → μ, logσ² (16-D) → z=μ+σε → mirror decoder\n    loss = BCE + β·KL, KL warm-up 10 epochs", color=SUB, fontsize=8)
    fig.savefig(OUT / "model_architectures.png", dpi=150, facecolor=BG); plt.close(fig)


def simple_flow():
    """Plain-language version of the pipeline for non-experts."""
    fig, ax = canvas(16, 5.2, "How DocuVision AI reads a document – in plain words")
    steps = [("1. Open", "turn PDF pages\ninto pictures"), ("2. Clean", "straighten, sharpen,\nremove noise"),
             ("3. Recognise type", "form? invoice?\nreceipt? (ResNet)"), ("4. Find parts", "boxes around headings,\nlabels, values (R-CNN)"),
             ("5. Colour pixels", "paint each region\n(U-Net)"), ("6. Read text", "letters → words\n(PaddleOCR)"),
             ("7. Put in order", "which line comes\nfirst (Transformer)"), ("8. Fill the form", "name, total, date…\n(rules + BERT)")]
    for i, (t, s) in enumerate(steps):
        x = 0.3 + i * 1.95
        box(ax, x, 1.6, 1.8, 1.9, t, s)
        if i:
            arrow(ax, (x - 0.15, 2.55), (x, 2.55))
    ax.text(0.3, 0.7, "You check and correct the answers, then download Excel / PDF.  Nothing leaves your computer.",
            color=SUB, fontsize=10)
    fig.savefig(OUT / "how_it_works_simple.png", dpi=150, facecolor=BG); plt.close(fig)


def training_loop():
    """The learning loop every neural network in the project uses."""
    fig, ax = canvas(12, 6.5, "How a neural network learns (one training step)")
    pts = [(4.6, 4.3, "1. Guess", "forward pass:\nimage → prediction"), (8.3, 2.6, "2. Measure error", "loss function\n(e.g. cross-entropy)"),
           (4.6, 0.6, "3. Blame", "backpropagation:\nchain rule gives each\nweight its share"), (0.9, 2.6, "4. Adjust", "optimiser nudges weights\nw ← w − η·∂L/∂w")]
    for x, y, t, s in pts:
        box(ax, x, y, 2.8, 1.4, t, s)
    arrow(ax, (7.4, 5.0), (8.9, 4.05)); arrow(ax, (9.0, 2.6), (7.45, 1.4)); arrow(ax, (4.6, 1.3), (2.5, 2.6)); arrow(ax, (2.4, 4.0), (4.6, 4.9))
    ax.text(4.25, 3.05, "repeat for every batch;\none pass over all data = 1 epoch;\nstop when validation score stops improving",
            color=TXT, fontsize=9, ha="left")
    fig.savefig(OUT / "training_loop.png", dpi=150, facecolor=BG); plt.close(fig)


if __name__ == "__main__":
    system(); models(); simple_flow(); training_loop(); print("saved to", OUT)
