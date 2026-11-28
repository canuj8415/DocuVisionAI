"""Central configuration for DocuVision AI. All paths are relative to the project root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
SEED = 42

# Document categories (classification head order is fixed: do not reorder)
CATEGORIES = ["Application Form", "Invoice", "Receipt"]

# Layout classes learned from FUNSD entity labels (index 0 = background for torchvision detectors)
LAYOUT_CLASSES = ["background", "header", "question", "answer", "other"]
LAYOUT_DISPLAY = {"header": "Heading", "question": "Form field (key)",
                  "answer": "Form field (value)", "other": "Text region"}
LAYOUT_COLORS = {"header": (239, 68, 68), "question": (59, 130, 246),
                 "answer": (34, 197, 94), "other": (234, 179, 8)}

# Segmentation classes (U-Net): 0 background + same 4 region types
SEG_CLASSES = ["background", "header", "question", "answer", "other"]
SEG_SIZE = 512

CLS_IMG_SIZE = 224
VAE_IMG_SIZE = 64
VAE_LATENT = 16

# Pipeline
PDF_DPI = 150
MAX_SIDE = 1600          # resize long side before analysis
DET_SCORE_THRESH = 0.5
ALLOWED_EXT = {".pdf", ".png", ".jpg", ".jpeg"}
MAX_UPLOAD_MB = 25

FIELDS = {
    "Application Form": ["Name", "Email", "Phone Number", "Address"],
    "Invoice": ["Invoice Number", "Customer Name", "Date", "Total Amount"],
    "Receipt": ["Shop Name", "Date", "Total Amount"],
}
NOT_FOUND = "Not Found"

# Checkpoint locations
CLS_CKPT = MODELS / "classification" / "resnet18_doccls.pt"
DET_CKPT = MODELS / "detection" / "fasterrcnn_funsd.pt"
SEG_CKPT = MODELS / "segmentation" / "unet_funsd.pt"
RO_CKPT = MODELS / "transformer" / "reading_order.pt"
VAE_CKPT = MODELS / "vae" / "conv_vae.pt"
NER_MODEL = "dslim/bert-base-NER"
