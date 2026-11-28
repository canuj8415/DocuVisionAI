"""Layout detection (Faster R-CNN / RetinaNet) and U-Net segmentation inference wrappers.

Faster R-CNN = ResNet-50-FPN backbone -> Region Proposal Network (anchors, objectness)
-> RoIAlign -> box head (class scores + box regression). Two-stage, strong localisation.
RetinaNet    = same backbone/FPN, single stage, dense anchors, focal loss to handle the
huge background/foreground imbalance. Used as the comparison architecture.
Both start from COCO-pretrained weights; the class heads are replaced for the 4 FUNSD
region classes (+ background) and fine-tuned.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from torchvision.models import detection as D
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.retinanet import RetinaNetClassificationHead

from config.settings import LAYOUT_CLASSES, LAYOUT_COLORS, SEG_CLASSES, SEG_SIZE
from modules.layout.unet import UNet

N_DET = len(LAYOUT_CLASSES)  # includes background


def build_detector(arch: str, pretrained: bool = True, min_size: int = 800, max_size: int = 1100):
    kw = dict(min_size=min_size, max_size=max_size)
    if arch == "fasterrcnn":
        m = D.fasterrcnn_resnet50_fpn_v2(weights=D.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None,
                                         box_detections_per_img=300, **kw)
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, N_DET)
        return m
    if arch == "fasterrcnn_mobilenet":
        m = D.fasterrcnn_mobilenet_v3_large_fpn(
            weights=D.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1 if pretrained else None,
            box_detections_per_img=300, **kw)
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, N_DET)
        return m
    if arch == "retinanet":
        m = D.retinanet_resnet50_fpn_v2(weights=D.RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None,
                                        detections_per_img=300, **kw)
        na = m.head.classification_head.num_anchors
        m.head.classification_head = RetinaNetClassificationHead(256, na, N_DET)
        return m
    raise ValueError(arch)


def draw_boxes(rgb: np.ndarray, boxes: list[dict], thickness: int = 2) -> np.ndarray:
    out = rgb.copy()
    for b in boxes:
        x0, y0, x1, y1 = map(int, b["bbox"])
        col = LAYOUT_COLORS.get(b["label"], (59, 130, 246))
        cv2.rectangle(out, (x0, y0), (x1, y1), col, thickness)
    return out


class LayoutDetector:
    def __init__(self, ckpt_path, device="cpu", score_thresh=0.5):
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.arch = state["arch"]
        self.model = build_detector(self.arch, pretrained=False, min_size=state.get("min_size", 800),
                                   max_size=state.get("max_size", 1100)).to(device).eval()
        self.model.load_state_dict(state["model"])
        self.device = device
        self.score_thresh = score_thresh

    @torch.no_grad()
    def predict(self, rgb: np.ndarray) -> list[dict]:
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(self.device)
        out = self.model([x])[0]
        res = []
        for box, lab, sc in zip(out["boxes"].cpu().numpy(), out["labels"].cpu().numpy(), out["scores"].cpu().numpy()):
            if sc >= self.score_thresh:
                res.append({"bbox": [float(v) for v in box], "label": LAYOUT_CLASSES[int(lab)], "score": float(sc)})
        return res


SEG_PALETTE = np.array([(0, 0, 0)] + [LAYOUT_COLORS[c] for c in SEG_CLASSES[1:]], dtype=np.uint8)


class Segmenter:
    def __init__(self, ckpt_path, device="cpu"):
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.model = UNet(**state.get("hparams", {})).to(device).eval()
        self.model.load_state_dict(state["model"])
        self.device = device

    @torch.no_grad()
    def predict(self, gray: np.ndarray) -> np.ndarray:
        h, w = gray.shape[:2]
        x = cv2.resize(gray, (SEG_SIZE, SEG_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = torch.from_numpy(x)[None, None].to(self.device)
        m = self.model(x).argmax(1)[0].cpu().numpy().astype(np.uint8)
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)

    @staticmethod
    def overlay(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
        col = SEG_PALETTE[mask]
        out = rgb.copy()
        fg = mask > 0
        out[fg] = (rgb[fg] * (1 - alpha) + col[fg] * alpha).astype(np.uint8)
        return out
