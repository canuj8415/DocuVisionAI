# DocuVision AI – Technical Project Report

**Document Layout Analysis and Intelligent Form Reader**
Anuj Chouhan· Deep Learning (CSAI3027P), Semester V · Project-Based Evaluation, 23 November 2026

---

## Abstract
DocuVision AI is a locally hosted document-intelligence system for application forms, invoices and receipts. A single
uploaded document (PDF, possibly multi-page, or image) is preprocessed with OpenCV and classified by a fine-tuned
ResNet-18. A Faster R-CNN detects layout regions, a from-scratch U-Net segments them, and PaddleOCR reads the text. A
Transformer encoder puts the text boxes in reading order, and rules, regular expressions and a pretrained BERT NER model
extract the key fields. A Streamlit dashboard shows every intermediate result, lets the user correct fields and exports
them to Excel or PDF. A convolutional VAE provides latent-space analysis and synthetic augmentation, and a separate NumPy
module (with a small Java baseline) implements neural-network fundamentals from scratch. Every metric in this report was
measured; the full tables are in `EXPERIMENT_REPORT.md`.

## 1. Problem definition
* **Use case.** Back-office data entry: staff copy names, totals, dates and invoice numbers from scanned paperwork into
  systems by hand. DocuVision AI pre-fills these values and a person verifies them.
* **Input.** One PDF/JPG/JPEG/PNG file (≤ 25 MB, every PDF page processed).
* **Output.** Document category with probabilities; layout boxes (heading, form key, form value, text region); a
  segmentation mask; OCR text in reading order; structured fields (forms: name, email, phone, address; invoices: invoice
  number, customer, date, total, items, quantities; receipts: shop, date, items, prices, total); Excel/PDF export.
* **Measurable objectives.** Classification accuracy and macro-F1; detection mAP and IoU; segmentation mIoU;
  reading-order exact-sequence accuracy and Kendall τ; field-level precision/recall/F1; runtime and memory.
* **Why deep learning.** Document appearance varies without limit (scan quality, templates, languages, photos). CNNs
  learn hierarchical visual features (strokes → lines → blocks → page type) that fixed rules cannot enumerate.
  Region-proposal detectors localise structures of any size, and self-attention models relations between all text boxes
  at once, which reading order needs. Rules remain useful where the target is a strict pattern (email, dates, amounts),
  so the system is deliberately hybrid.

## 2. Data
Summary (full details in `DATASET_CARD.md`):

| Purpose | Data | Train / Val / Test |
|---|---|---|
| Classification | FUNSD + RVL-CDIP (forms), katanaml + RVL-CDIP (invoices), CORD-v2 (receipts) | 441 / 174 / 226 images |
| Layout detection, segmentation | FUNSD entity boxes (header / question / answer / other) | 129 / 20 / 50 forms |
| Reading order | synthetic layouts (train/val/test) + CORD-v2 test receipts (real) | 20,000 / 1,000 / 1,000 + 100 |
| Extraction evaluation | katanaml invoice test, CORD-v2 receipt test, synthetic held-out docs | test only |

**Leakage prevention:** original dataset splits are kept, model selection uses validation only, and perceptual-hash
de-duplication removes 459 near-duplicates across splits. Synthetic training and test documents are disjoint (checked by a test).
**Disclosed limitation:** each class partly comes from its own source, so a classifier can learn dataset style; this is
measured with an out-of-distribution test (§6).

## 3. Methods and mathematics

### 3.1 Preprocessing (OpenCV)
Resize so the long side is ≤ 1600 px → grayscale → non-local-means denoising → CLAHE contrast enhancement → skew
estimation by projection profiles (rotate the binarised page by θ ∈ [−15°, 15°] and keep the θ that maximises the
variance of row sums, because sharp text lines produce peaky profiles) → rotation → adaptive Gaussian thresholding →
normalisation to [0, 1].

### 3.2 Learning fundamentals used throughout
A layer computes **z = Wx + b**, **a = φ(z)**. For softmax outputs p and one-hot targets y, the cross-entropy loss is
**L = −Σ yₖ log pₖ**, with gradient **∂L/∂z = p − y**. Backpropagation applies the chain rule layer by layer:
**δˡ = (Wˡ⁺¹)ᵀ δˡ⁺¹ ⊙ φ′(zˡ)**, **∂L/∂Wˡ = δˡ (aˡ⁻¹)ᵀ**. Optimisers: SGD **θ ← θ − η∇L**; Momentum
**v ← μv − η∇L(θ), θ ← θ + v**; Nesterov evaluates the gradient at the look-ahead point θ + μv; AdamW adds per-parameter
adaptive step sizes from first/second moment estimates with decoupled weight decay. All of this is implemented from
scratch and gradient-checked in the NumPy module (max relative error 2.14 × 10⁻⁹).

### 3.3 Document classification – ResNet-18 transfer learning
ResNet-18 = 7×7 stem conv + 4 stages of BasicBlocks, **y = F(x, W) + x**. The identity shortcut lets gradients reach
early layers (∂y/∂x = ∂F/∂x + I), which prevents vanishing gradients in deep networks. ImageNet weights give generic
edge/texture filters; the 1000-way FC is replaced by a 512→3 layer and **all layers are fine-tuned** with AdamW
(lr 10⁻⁴, cosine schedule, 10 epochs, batch 32). The loss is class-weighted cross-entropy (weights ∝ 1/class frequency)
because invoices are under-represented. **Deployed variant:** the same network additionally fine-tuned with the 20 synthetic training documents (×5) – chosen by a validation-only rule (`experiments/select_classifier.py`, `models/classification/DEPLOYED.json`). Baselines: a 4-block CNN from scratch, ResNet-18 as a frozen feature extractor
(only the FC trained), and GoogLeNet (Inception modules: parallel 1×1/3×3/5×5 convolutions) fine-tuned the same way.

### 3.4 Layout detection – Faster R-CNN
A ResNet-50 + Feature Pyramid Network produces multi-scale feature maps. The **Region Proposal Network** slides over
them with anchors of several scales and aspect ratios, predicting an objectness score and box offsets
(tₓ = (x − xₐ)/wₐ, t_w = log(w/wₐ), …). The top proposals are pooled with **RoIAlign** (bilinear sampling, no
quantisation) to 7×7 and classified into 5 classes with refined boxes. Loss:
**L = L_cls^RPN (BCE) + L_box^RPN (smooth-L1) + L_cls^RoI (CE) + L_box^RoI (smooth-L1)**. COCO-pretrained weights,
SGD (momentum 0.9, lr 0.01, warm-up + cosine), 16 epochs, batch 2, mixed precision, VRAM capped at 60 %.
Comparison: **RetinaNet**, a one-stage detector that classifies dense anchors directly and uses the **focal loss**
FL(p_t) = −α(1 − p_t)^γ log p_t to down-weight the many easy background anchors.

### 3.5 Semantic segmentation – U-Net (own implementation)
An encoder of DoubleConv(3×3 conv–BN–ReLU ×2) + max-pool halves resolution 4 times (16 → 128 channels, bottleneck
256); the decoder upsamples with transposed convolutions and **concatenates the encoder feature map of the same
resolution** (skip connection) to recover thin text-region boundaries. Loss = cross-entropy + soft Dice,
**Dice = 1 − 2Σpg / (Σp + Σg)**, which counters the dominance of background pixels. 512×512 input, Adam 10⁻³, 40 epochs.

### 3.6 OCR
PaddleOCR PP-OCRv5 (DB text detection + SVTR-style recognition, pretrained), run on the CPU. Only the text the engine
actually reads is used; empty pages produce a warning, never invented text.

### 3.7 Reading order – Transformer encoder
Each OCR box becomes a 10-D geometric feature vector (corners, centre, size, x/y rank). After a linear embedding, four
pre-norm Transformer encoder layers apply multi-head self-attention,
**Attention(Q, K, V) = softmax(QKᵀ/√d) V**, so every box can attend to every other box (for example to find the
column it belongs to). **No positional encoding is added**: the input is an unordered set, so the network is
permutation-equivariant (tested) and must infer order from geometry. A linear head outputs a score sᵢ and boxes are read
in ascending score. Training uses a pairwise logistic ranking loss over every ordered pair (i before j):
**L = mean softplus(sᵢ − sⱼ)**. Baseline: group boxes into lines by vertical overlap, then read top→bottom, left→right.

### 3.8 Information extraction
For each field, in order: (1) **label rules**: find a key such as "Invoice No", "Bill To" or "Address" inside an OCR box
and take the value after it, the box to its right, or the box directly below (column-aware, so side-by-side blocks such
as "Seller | Client" are not mixed); (2) **regular expressions** for typed values (email, phone, dates in several formats,
money, invoice numbers); (3) **Transformer NER** (`dslim/bert-base-NER`) for persons, organisations and locations as a
fallback. Totals prefer "grand total / amount due" lines and exclude "subtotal / tax". Line items are rows with text and
a trailing amount, excluding keyword rows. Missing values are returned as "Not Found".

### 3.9 Generative augmentation – VAE
The encoder q(z|x) outputs μ and log σ² (16-D). Sampling uses the reparameterisation **z = μ + σ ⊙ ε, ε ~ N(0, I)**,
which keeps sampling differentiable. The decoder reconstructs a 64×64 page. The loss is the negative ELBO
**L = BCE(x, x̂) + β · KL(q(z|x) ‖ N(0, I))**, with **KL = −½ Σ(1 + log σ² − μ² − σ²)**; β is warmed up over 10 epochs
to avoid posterior collapse. New variants are decoded from perturbed latent codes of real training pages and stamped
"SYNTHETIC".

## 4. Implementation
Modular Python package (`modules/`), training and evaluation scripts (`experiments/`), and a Streamlit UI (`app.py`,
`ui/`) bound by an explicit interface contract (`documentation/INTERFACE_CONTRACT.md`). The pipeline loads models
lazily, uses the GPU if available (CPU fallback), and skips a stage with a visible warning if a checkpoint is missing (it
never fakes output). Uploaded files live in temporary files that are deleted after processing. Testing: unit tests (core
modules, export, synthetic data, fundamentals), app smoke tests, pipeline integration tests and an end-to-end evaluation
on held-out documents (`tests/`, `experiments/eval_end_to_end.py`).

**Engineering problems solved (worth knowing for the viva):**
* PaddlePaddle 3.3 crashed on the CPU (oneDNN/PIR bug, MKL access violation). Downgrading to 3.1.1 and using the
  legacy executor (`FLAGS_enable_pir_api=0`) with oneDNN made it stable (≈1.1 s OCR per page in the end-to-end evaluation; the only working non-oneDNN configuration took ≈50 s per page).
* In the Streamlit app, the cached Paddle predictor raised `RuntimeError: Unknown exception` on the second uploaded
  document (found by the automated demo recording). The OCR engine now rebuilds its predictor once and retries
  (regression test `test_ocr_engine_rebuilds_predictor_once_after_runtime_error`).
* Windows memory pressure: DataLoader workers each re-load the CUDA DLLs, and a full GPU spills into shared system RAM.
  Fixes: `num_workers=0` with in-RAM image caching, and a VRAM cap for the detector.

## 5. Student contribution and use of external components
* **Own design and implementation:** system architecture, data preparation and leakage control, synthetic document and
  layout generators, U-Net, reading-order Transformer and ranking loss, VAE and augmentation experiment, extraction
  rules, pipeline, UI, export, evaluation protocol, NumPy fundamentals and learning rules, Java baseline.
* **Pretrained / external:** torchvision architectures and ImageNet/COCO weights (fine-tuned), PaddleOCR models,
  `dslim/bert-base-NER`, public datasets (FUNSD, CORD-v2, katanaml invoices, RVL-CDIP subset).
* **AI assistance:** an AI coding assistant (Claude) helped write code and documents following the student's master
  specification. This is disclosed as the evaluation guidelines require.

## 6. Results (summary – full tables, plots and error analysis in EXPERIMENT_REPORT.md)
See `EXPERIMENT_REPORT.md` §2–§7: classification comparison and robustness, detection mAP (Faster R-CNN vs RetinaNet),
U-Net mIoU vs Otsu baseline, reading-order accuracy vs heuristic, VAE augmentation experiment, end-to-end field F1,
runtime/memory, and edge-case tests. The discussion of overfitting, generalisation and failure cases is in the same
document.

## 7. Limitations and responsible use
* Small datasets with source bias; synthetic results are controlled experiments, not real-world performance.
* Layout classes are limited to FUNSD's four (no table/paragraph classes; no instance segmentation).
* The reading-order model learned from synthetic geometry and ignores text content.
* OCR mistakes (long digit strings, low-quality photos) propagate into fields; the human review step is part of the design.
* Python instead of the C/C++/Java the compendium asks for is an acknowledged gap (`REQUIREMENTS_TRACEABILITY.md`).

## 8. Conclusion
The project delivers a working, tested, local pipeline in which every model is real and connected to the application.
The measured comparisons show where deep learning clearly helps (transfer-learned classification, layout detection,
U-Net over thresholding, the Transformer on multi-column layouts), where it does not (the VAE augmentation; reading order
on simple receipts), and where the data, not the model, is the bottleneck (source bias, small layout dataset).

## References
Harley et al. 2015 (RVL-CDIP); Jaume et al. 2019 (FUNSD); Park et al. 2019 (CORD); He et al. 2016 (ResNet);
Szegedy et al. 2015 (GoogLeNet); Ren et al. 2015 (Faster R-CNN); Lin et al. 2017 (FPN, RetinaNet/focal loss);
Ronneberger et al. 2015 (U-Net); Vaswani et al. 2017 (Transformer); Kingma & Welling 2014 (VAE); Devlin et al. 2019 (BERT);
PaddleOCR (PaddlePaddle, 2020–2025).
