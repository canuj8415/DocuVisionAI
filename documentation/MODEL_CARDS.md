# Model Cards – DocuVision AI

Every model below was trained or evaluated on this machine (RTX 4070 Laptop 8 GB, PyTorch 2.11 + CUDA 12.8, seed 42).
Measured metrics are in `documentation/EXPERIMENT_REPORT.md` (generated from `outputs/**/*.json`).

---

## 1. Document classifier – ResNet-18 (fine-tuned)
| | |
|---|---|
| File | `models/classification/resnet18_doccls.pt` (deployed copy; see `models/classification/DEPLOYED.json`) |
| Architecture | torchvision ResNet-18 (ImageNet-1k weights); final FC 512→3 replaced; all layers fine-tuned |
| Input / output | grayscale page → 3×224×224, ImageNet normalisation → softmax over {Application Form, Invoice, Receipt} |
| Training data | 441 train / 174 val real images (FUNSD, RVL-CDIP form & invoice, katanaml invoices, CORD receipts) **plus the 20 synthetic training documents (×5)** for the deployed variant |
| Loss / optimiser | class-weighted cross-entropy · AdamW lr 1e-4, wd 1e-4, cosine schedule · 10 epochs · batch 32 · best epoch chosen on validation |
| Augmentation | random resized crop (0.8–1), rotation ±5°, brightness/contrast jitter, Gaussian blur |
| Comparisons | SimpleCNN (scratch), ResNet-18 frozen features, GoogLeNet fine-tuned, ResNet-18 trained on public data only (the non-deployed variant) |
| Intended use | routing an uploaded document to the right field set; the user can always override the category |
| Limitations | dataset/source bias (each class partly from one source): invoices from RVL-CDIP scans are only ≈ 70 % correct (per-source table in the experiment report); the synthetic-document training fixes clean digital pages only in-generator; only 3 classes; multi-page documents get averaged page probabilities |

## 2. Layout detector – Faster R-CNN ResNet-50-FPN v2
| | |
|---|---|
| File | `models/detection/fasterrcnn_funsd.pt` |
| Architecture | ResNet-50 + FPN backbone, RPN, RoIAlign, box head; COCO-pretrained; predictor replaced for 5 classes (bg + header, question, answer, other) |
| Input | page resized to min side 704 / max side 960 px |
| Training data | FUNSD 129 train forms (20 val), entity-level boxes |
| Loss / optimiser | RPN objectness (BCE) + RPN box (smooth-L1) + RoI classification (CE) + RoI box regression (smooth-L1) · SGD momentum 0.9, lr 0.01, wd 1e-4, linear warm-up + cosine · 16 epochs · batch 2 · mixed precision |
| Comparison | RetinaNet ResNet-50-FPN v2 (one-stage, focal loss) |
| Limitations | trained only on noisy 1980s–90s forms; no table/paragraph classes; header is a rare class |

## 3. U-Net segmenter (implemented from scratch)
| | |
|---|---|
| File | `models/segmentation/unet_funsd.pt` |
| Architecture | 4-level encoder–decoder, DoubleConv (3×3 conv-BN-ReLU ×2), max-pool / transposed-conv, skip connections, base width 16, 1.94 M params |
| Input / output | 512×512 grayscale → per-pixel 5-class map (background, header, question, answer, other) |
| Labels | rasterised from FUNSD entity boxes |
| Loss / optimiser | cross-entropy + soft Dice · Adam 1e-3, cosine · 40 epochs · batch 8 · photometric + Gaussian-noise augmentation |
| Baseline | Otsu threshold + dilation (text vs background) |
| Limitations | box-shaped labels make region boundaries coarse; fine semantic distinctions (question vs answer) need text, which the U-Net does not see |

## 4. Reading-order Transformer
| | |
|---|---|
| File | `models/transformer/reading_order.pt` |
| Architecture | MLP embedding of 10 geometric box features → 4 Transformer encoder layers (d = 128, 4 heads, pre-norm, dropout 0.1), **no positional encoding** (permutation-equivariant) → scalar score; order = argsort(score) |
| Training data | 20,000 procedurally generated **synthetic** layouts (paragraphs, two-column, sidebars, key–value rows, tables) |
| Loss / optimiser | pairwise logistic ranking loss · AdamW + OneCycle (max lr 1e-3) · 20 epochs · batch 64 |
| Evaluation | 1,000 held-out synthetic layouts + real CORD-v2 test receipts; baseline = line-grouping heuristic |
| Limitations | trained on synthetic geometry only; text content is not used |

## 5. Convolutional VAE
| | |
|---|---|
| File | `models/vae/conv_vae.pt` |
| Architecture | encoder 4 strided convs (32-64-128-256) → μ, log σ² (16-D); decoder mirror with transposed convs + sigmoid |
| Loss / optimiser | BCE reconstruction + β·KL (β = 1, linear warm-up over 10 epochs) · Adam 1e-3 · 60 epochs · batch 64 · 64×64 grayscale |
| Use | latent-space visualisation and generating augmented document thumbnails (always stamped **SYNTHETIC**) |
| Limitations | 64×64 outputs are blurry; in our low-data experiment the augmentation did not improve accuracy |

## 6. Pretrained components used without retraining
| Component | Model | Role |
|---|---|---|
| OCR | PaddleOCR PP-OCRv5 mobile detection + `en_PP-OCRv5_mobile_rec` (CPU) | text detection + recognition |
| NER | `dslim/bert-base-NER` (BERT-base fine-tuned on CoNLL-2003) | fallback for person / organisation / location fields |

## Responsible use
DocuVision AI assists data entry; it is not meant for unattended decisions. Low-confidence fields and "Not Found" values
must be checked by a person. Documents are processed locally and never stored.
