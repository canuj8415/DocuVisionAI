"""Procedural generator of synthetic page layouts with known reading order (training data
for the reading-order Transformer). Clearly SYNTHETIC: boxes only, no real documents.

A page (width 1000, height 1414) is a vertical stack of blocks; boxes are emitted in the
true human reading order:
  header        : one centred wide line
  paragraph     : k full-width lines
  two_column    : left column lines first, then right column lines (naive line sorting fails)
  sidebar       : main column then a narrow right-hand column
  key_value     : rows of (key, value) pairs; key read before value
  table         : row-major cells
Small random jitter in x/y imitates imperfect OCR boxes (no page rotation is generated).
"""
import numpy as np

W, H = 1000.0, 1414.0


def _line(rng, x0, x1, y, h):
    x1 = x0 + (x1 - x0) * rng.uniform(0.55, 1.0)
    dy = rng.normal(0, h * 0.12)
    return [x0 + rng.normal(0, 2), y + dy, x1, y + dy + h]


def generate_page(rng: np.random.Generator, max_boxes: int = 80):
    boxes, y = [], rng.uniform(30, 80)
    lh = rng.uniform(16, 26)
    gap = lambda: rng.uniform(0.4, 1.0) * lh
    while y < H - 120 and len(boxes) < max_boxes:
        kind = rng.choice(["header", "paragraph", "two_column", "sidebar", "key_value", "table"],
                          p=[0.12, 0.2, 0.22, 0.12, 0.17, 0.17])
        m = rng.uniform(40, 90)
        if kind == "header":
            w = rng.uniform(250, 600); x0 = (W - w) / 2 + rng.normal(0, 30)
            boxes.append([x0, y, x0 + w, y + lh * 1.4]); y += lh * 1.4 + gap() * 2
        elif kind == "paragraph":
            for _ in range(rng.integers(2, 7)):
                boxes.append(_line(rng, m, W - m, y, lh)); y += lh + gap()
            y += gap() * 2
        elif kind in ("two_column", "sidebar"):
            split = W / 2 if kind == "two_column" else rng.uniform(0.62, 0.72) * W
            nl, nr = rng.integers(3, 9), rng.integers(2, 9)
            y_l = y_r = y
            left, right = [], []
            for _ in range(nl):
                left.append(_line(rng, m, split - 20, y_l, lh)); y_l += lh + gap()
            ry0 = y + rng.uniform(-0.2, 0.6) * lh
            y_r = ry0
            for _ in range(nr):
                right.append(_line(rng, split + 20, W - m, y_r, lh)); y_r += lh + gap()
            boxes += left + right; y = max(y_l, y_r) + gap() * 2
        elif kind == "key_value":
            kx1 = rng.uniform(220, 380)
            for _ in range(rng.integers(2, 7)):
                k = [m, y, m + rng.uniform(80, kx1 - m), y + lh]
                v = _line(rng, kx1 + rng.uniform(5, 30), W - m, y + rng.normal(0, 2), lh)
                boxes += [k, v]; y += lh + gap() * 1.5
            y += gap() * 2
        else:  # table
            nc, nr = rng.integers(2, 5), rng.integers(2, 7)
            xs = np.linspace(m, W - m, nc + 1)
            for _ in range(nr):
                ry = y + rng.normal(0, 1.5)
                for c in range(nc):
                    cw = (xs[c + 1] - xs[c]) * rng.uniform(0.3, 0.9)
                    boxes.append([xs[c] + 5, ry + rng.normal(0, lh * 0.1), xs[c] + 5 + cw, ry + lh])
                y += lh + gap() * 1.2
            y += gap() * 2
    b = np.array(boxes[:max_boxes], dtype=np.float32)
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, W); b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, H)
    return b, W, H
