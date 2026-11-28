# Dataset Card – DocuVision AI

All counts below were produced by `scripts/prepare_datasets.py` (see `outputs/dataset/dataset_summary.json`).

## 1. Sources (verified before download)

| Dataset | Source | License / terms | Downloaded | Used for |
|---|---|---|---|---|
| **FUNSD** (Jaume et al., 2019) | https://guillaumejaume.github.io/FUNSD/ | Non-commercial research use | full (16.8 MB zip, 199 scanned forms) | layout detection (Faster R-CNN / RetinaNet), U-Net segmentation, "Application Form" class |
| **CORD-v2** (Park et al., 2019) | huggingface.co/datasets/naver-clova-ix/cord-v2 | CC-BY-4.0 | test (100), validation (100), 1 of 4 train shards (200) ≈ 922 MB | "Receipt" class, receipt extraction ground truth, real-data reading-order check |
| **Invoices (Donut format)** | huggingface.co/datasets/katanaml-org/invoices-donut-data-v1 | MIT | full (501 invoices, ~198 MB; 61 kept after de-duplication) | "Invoice" class, invoice extraction ground truth |
| **RVL-CDIP 100-per-class subset** | huggingface.co/datasets/jordyvl/rvl_cdip_100_examples_per_class (subset of RVL-CDIP, Harley et al., 2015) | RVL-CDIP research terms (derived from IIT-CDIP / Legacy Tobacco Documents) | full subset (1,600 imgs, ~180 MB); only labels `form` (1) and `invoice` (11) kept | extra real scanned forms & invoices (reduces single-source bias) |
| **Synthetic documents** (ours) | `scripts/generate_synthetic_docs.py` | own work | 20 train / 10 test + 9 edge cases | out-of-distribution classification check, extraction F1, final document testing |
| **Synthetic layouts** (ours) | `modules/reading_order/synthetic_layouts.py` | own work | 20,000 train / 1,000 val / 1,000 test (generated) | reading-order Transformer training |

Huge datasets were deliberately **not** downloaded (full RVL-CDIP 38 GB, DocLayNet 28 GB, SROIE requires manual registration).

## 2. Classes

* Document classification: `Application Form`, `Invoice`, `Receipt`.
* Layout regions (FUNSD): `header` (Heading), `question` (form key), `answer` (form value), `other` (text region).
  Segmentation adds `background`.

## 3. Splits and leakage prevention

Original dataset splits are **preserved** (FUNSD train/test; CORD/katanaml/RVL train/validation/test).
FUNSD has no validation split → 20 training forms are moved to validation (seed 42).

Classification images after de-duplication:

| split | Application Form | Invoice | Receipt | total |
|---|---|---|---|---|
| train | 174 | 78 | 189 | 441 |
| validation | 45 | 32 | 97 | 174 |
| test | 75 | 51 | 100 | 226 |

FUNSD layout data: 129 train / 20 val / 50 test pages; boxes train = 381 header, 2,883 question, 2,485 answer, 807 other.

**De-duplication:** a 64-bit difference hash (dHash, 9×8 grayscale) is computed for every classification image.
Priority test > validation > train: an image is removed if it is an exact hash duplicate inside its split or within
Hamming distance ≤ 4 of an image already kept in a higher-priority split. **459 images were removed** – 440 of them
katanaml invoices (template-generated, near-identical at 9×8 resolution), the rest CORD receipts and a few forms
(FUNSD is itself a subset of RVL-CDIP, so FUNSD/RVL forms can be the same scan). This is conservative
(it also removes different invoices that share a template) but guarantees that no near-copy of a test image is
trained on. The synthetic train and test documents come from the same generator and random stream (same templates, different
random content); `tests/test_synthetic_data.py` checks that no file is duplicated across splits. A separate synthetic
**validation** split (seed 43+1, 12 docs) is used only for model selection. Remaining katanaml invoices share templates
with the test invoices, so invoice results are *in-template* results.

## 4. Preprocessing

* Images re-saved as PNG with the long side ≤ 1000 px (classification set).
* Classifier: grayscale → 3 channels, 224×224, ImageNet normalisation; training augmentation = random resized crop
  (scale 0.8–1), rotation ±5°, brightness/contrast jitter, Gaussian blur (p = 0.3). No horizontal flips (they create
  mirrored text, which never occurs in real documents).
* Detector: pages resized by torchvision to min side 704 / max side 960 px; photometric augmentation (brightness/contrast) only.
* U-Net: 512×512 grayscale, masks rasterised from entity boxes (draw order other → answer → question → header).
* VAE: 64×64 grayscale thumbnails.

## 5. Visualisations

`outputs/dataset/`: `class_distribution.png`, `samples_grid.png`, `funsd_label_distribution.png`, `funsd_box_sizes.png`.

## 6. Limitations (read before interpreting results)

1. **Source bias.** Receipts come only from CORD (photographed Indonesian receipts); most invoices come from one template
   generator. A classifier can partly learn "which dataset" rather than "which document type". Mitigations: grayscale input,
   two sources for forms and invoices, and an out-of-distribution test on our own synthetic documents.
2. **Small data.** 441 training images for classification and 129 forms for layout detection – results have wide confidence intervals.
3. **Layout classes** are FUNSD form entities; tables and multi-paragraph text blocks are not separate classes.
4. **Synthetic data** (documents and layouts) is clearly marked and never reported as real-world performance.
5. CORD receipts are in Indonesian Rupiah formats (e.g. `45,000`); invoices use US/EU number formats.
6. FUNSD and RVL-CDIP images are old, noisy, low-resolution tobacco-industry scans.
