"""Document classification: Application Form / Invoice / Receipt.

Main model : ResNet-18 pretrained on ImageNet (torchvision), final FC replaced by a
             3-way linear layer and the whole network fine-tuned (transfer learning).
Comparisons: GoogLeNet (fine-tuned), ResNet-18 as frozen feature extractor, and a small
             CNN trained from scratch (baseline).
Input      : page converted to grayscale (colour is not informative for these classes and
             it reduces dataset-source colour bias), replicated to 3 channels, 224x224,
             ImageNet mean/std normalisation.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from config.settings import CATEGORIES, CLS_IMG_SIZE

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def eval_transform():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((CLS_IMG_SIZE, CLS_IMG_SIZE)),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def train_transform():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.RandomResizedCrop(CLS_IMG_SIZE, scale=(0.8, 1.0), ratio=(0.6, 1.6)),
        transforms.RandomRotation(5, fill=255),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.RandomApply([transforms.GaussianBlur(3)], p=0.3),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class SimpleCNN(nn.Module):
    """Baseline trained from scratch: 4 conv blocks + global average pooling."""

    def __init__(self, n_classes=3):
        super().__init__()
        layers, c = [], 3
        for ch in (16, 32, 64, 128):
            layers += [nn.Conv2d(c, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(), nn.MaxPool2d(2)]
            c = ch
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(c, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_classifier(arch: str, n_classes: int = len(CATEGORIES), pretrained: bool = True) -> nn.Module:
    if arch == "simplecnn":
        return SimpleCNN(n_classes)
    if arch in ("resnet18", "resnet18_frozen"):
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        if arch == "resnet18_frozen":
            for p in m.parameters():
                p.requires_grad = False
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m
    if arch == "googlenet":
        if pretrained:
            m = models.googlenet(weights=models.GoogLeNet_Weights.IMAGENET1K_V1)
        else:
            # transform_input=True matches the ImageNet-weights configuration used during training
            m = models.googlenet(weights=None, aux_logits=False, init_weights=False, transform_input=True)
        m.aux_logits = False; m.aux1 = None; m.aux2 = None
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m
    raise ValueError(arch)


class DocClassifier:
    def __init__(self, ckpt_path, device="cpu"):
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.arch = state["arch"]
        self.model = build_classifier(self.arch, pretrained=False).to(device).eval()
        self.model.load_state_dict(state["model"])
        self.device = device
        self.tf = eval_transform()

    @torch.no_grad()
    def predict(self, rgb: np.ndarray) -> dict:
        x = self.tf(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        p = self.model(x).softmax(1)[0].cpu().numpy()
        k = int(p.argmax())
        return {"category": CATEGORIES[k], "confidence": float(p[k]),
                "probs": {c: float(v) for c, v in zip(CATEGORIES, p)}}
