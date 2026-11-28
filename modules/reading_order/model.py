"""Transformer-based reading-order model.

Input : a SET of N text boxes (no order). Each box -> 10 geometric features
        [x0, y0, x1, y1, cx, cy, w, h, x0_rank, y0_rank] normalised to [0,1].
Model : linear embedding -> TransformerEncoder (self-attention lets every box look at
        every other box, e.g. to discover columns) -> scalar "reading position" score.
        No positional encoding is used on purpose: the input is unordered, so the model
        must infer order from geometry alone (permutation-equivariant).
Loss  : pairwise logistic ranking loss. For every pair (i, j) where i comes before j in
        the ground-truth order we want s_i < s_j:  L = mean softplus(s_i - s_j).
Decode: sort boxes by ascending score.
Baseline: classic heuristic (group into lines by y, then sort by x).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_FEAT = 10


def box_features(boxes: np.ndarray, width: float, height: float) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    n = len(b)
    x0, y0, x1, y1 = b[:, 0] / width, b[:, 1] / height, b[:, 2] / width, b[:, 3] / height
    rank = lambda v: (np.argsort(np.argsort(v, kind="stable")) / max(n - 1, 1)).astype(np.float32)
    f = np.stack([x0, y0, x1, y1, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, rank(x0), rank(y0)], 1)
    return np.clip(f, 0, 1).astype(np.float32)


class ReadingOrderTransformer(nn.Module):
    def __init__(self, d_model=128, nhead=4, layers=4, dropout=0.1):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(N_FEAT, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=4 * d_model, dropout=dropout,
                                         batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, feats, pad_mask=None):  # feats (B,N,F); pad_mask True = padding
        h = self.encoder(self.embed(feats), src_key_padding_mask=pad_mask)
        return self.head(h).squeeze(-1)


def pairwise_rank_loss(scores, order_pos, pad_mask):
    """scores, order_pos: (B,N); order_pos = ground-truth position of each box."""
    valid = ~pad_mask
    before = (order_pos.unsqueeze(2) < order_pos.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
    diff = scores.unsqueeze(2) - scores.unsqueeze(1)          # s_i - s_j
    return F.softplus(diff)[before].mean()


def xy_sort_baseline(boxes: np.ndarray) -> np.ndarray:
    """Heuristic order: cluster boxes into text lines (a box joins the current line if its
    vertical centre lies inside the band of the line's first box), lines top->bottom,
    boxes left->right inside a line. Returns indices in reading order."""
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if len(b) == 0:
        return np.zeros(0, dtype=int)
    idx = np.argsort((b[:, 1] + b[:, 3]) / 2, kind="stable")
    lines, cur, band_bottom = [], [idx[0]], b[idx[0], 3]
    for i in idx[1:]:
        if (b[i, 1] + b[i, 3]) / 2 <= band_bottom:
            cur.append(i)
        else:
            lines.append(cur); cur, band_bottom = [i], b[i, 3]
    lines.append(cur)
    return np.array([i for ln in lines for i in sorted(ln, key=lambda k: b[k, 0])], dtype=int)


def sequence_metrics(pred_order: np.ndarray, n: int) -> dict:
    """pred_order: predicted permutation where ground truth is identity 0..n-1."""
    pred_order = np.asarray(pred_order)
    pos = np.empty(n, dtype=int); pos[pred_order] = np.arange(n)
    exact = float(np.array_equal(pred_order, np.arange(n)))
    pos_acc = float((pos == np.arange(n)).mean()) if n else 1.0
    if n < 2:
        tau = 1.0
    else:
        i, j = np.triu_indices(n, 1)
        tau = float(np.sign(pos[j] - pos[i]).mean())  # all GT pairs have i<j
    return {"exact": exact, "position_acc": pos_acc, "kendall_tau": tau}


class ReadingOrderPredictor:
    """Inference wrapper used by the pipeline. Falls back to the heuristic if no trained
    checkpoint exists (and reports which method was used)."""

    def __init__(self, ckpt_path, device="cpu"):
        self.device = device
        self.model = None
        self.load_error = None
        try:
            state = torch.load(ckpt_path, map_location=device, weights_only=False)
            self.model = ReadingOrderTransformer(**state.get("hparams", {})).to(device).eval()
            self.model.load_state_dict(state["model"])
        except FileNotFoundError:
            self.model = None
        except Exception as e:  # corrupt / mismatched checkpoint: keep the heuristic fallback, report why
            self.model, self.load_error = None, f"{type(e).__name__}: {e}"

    @property
    def method(self):
        return "transformer" if self.model is not None else "line-heuristic (no checkpoint)"

    @torch.no_grad()
    def predict(self, boxes, width, height) -> np.ndarray:
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        if len(boxes) < 2 or self.model is None:
            return xy_sort_baseline(boxes)
        f = torch.from_numpy(box_features(boxes, width, height)).unsqueeze(0).to(self.device)
        s = self.model(f)[0].cpu().numpy()
        return np.argsort(s, kind="stable")
