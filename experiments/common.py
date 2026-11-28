"""Shared helpers for training / evaluation scripts (seeding, device, logging, plots)."""
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from config.settings import OUTPUTS, SEED  # noqa: E402


def set_seed(seed: int = SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def out_dir(name: str) -> Path:
    d = OUTPUTS / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def plot_curves(history: dict, keys, path, title=""):
    plt.figure(figsize=(6, 4))
    for k in keys:
        if k in history:
            plt.plot(range(1, len(history[k]) + 1), history[k], label=k)
    plt.xlabel("epoch"); plt.title(title); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(path, dpi=130); plt.close()


def plot_confusion(cm, labels, path, title="Confusion matrix"):
    cm = np.asarray(cm)
    plt.figure(figsize=(1.4 * len(labels) + 2, 1.2 * len(labels) + 1.5))
    plt.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, int(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xticks(range(len(labels)), labels, rotation=30, ha="right"); plt.yticks(range(len(labels)), labels)
    plt.xlabel("predicted"); plt.ylabel("true"); plt.title(title); plt.tight_layout()
    plt.savefig(path, dpi=130); plt.close()


class Timer:
    def __enter__(self):
        self.t = time.perf_counter(); return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t


def gpu_peak_mb():
    return round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch.cuda.is_available() else None
