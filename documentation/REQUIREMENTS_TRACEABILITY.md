# Requirements Traceability Matrix – DocuVision AI

Status legend: **Done (tested)** = implemented and covered by an automated test or a measured experiment ·
**Done** = implemented and demonstrated, no dedicated automated test · **Partial** = only partly satisfied ·
**Experimental** = works, but limited evidence · **Not done / Gap** = not implemented or conflicts with the agreed scope.

## A. Master specification (DocuVision_AI_Master_Prompt.pdf)

| Spec § | Requirement | Status | Evidence |
|---|---|---|---|
| 3 | PyTorch, NumPy, Pandas, OpenCV, PyMuPDF, PaddleOCR, ResNet, Faster R-CNN, U-Net, Transformer, VAE, Streamlit, OpenPyXL, ReportLab, Matplotlib, venv | Done | `requirements.txt`, `modules/*` |
| 3 | Inspect driver/CUDA before installing; auto GPU detect; CPU fallback | Done | DECISIONS D3; `pipeline.pick_device`, `experiments/common.device` |
| 1 | Python 3.11 at `C:\DocuVisionAI` | **Partial** | Python 3.12 + E: drive (DECISIONS D1, D2) |
| 4.1 | PDF/JPG/JPEG/PNG, multi-page, one file at a time, drag & drop | Done (tested) | `load_document`; `tests/test_core_modules.py::test_load_png_and_pdf`, `tests/test_integration.py::test_multipage_pdf`; `st.file_uploader` (single) |
| 4.2 | Auto classification (form/invoice/receipt), manual correction, fine-tuned ResNet | Done (tested) | `experiments/train_classifier.py`, `outputs/classification/`; category selectbox in `app.py`; `test_category_override` |
| 4.3 | Resize, denoise, grayscale, threshold, contrast, normalise, deskew; show preprocessed page | Done (tested) | `modules/preprocessing/preprocess.py`; `test_preprocess_outputs_and_deskew`; "Preprocessed" tab |
| 4.4 | Faster R-CNN layout detection (headings, paragraphs, tables, form fields, text regions) | **Partial** | Faster R-CNN fine-tuned on FUNSD: heading / form key / form value / text region. **Paragraph and table classes are not learned** (no labels in FUNSD) – DECISIONS D5 |
| 4.4 | U-Net semantic segmentation, visualised | Done (tested) | `modules/layout/unet.py`, `experiments/train_unet.py`, "Segmented Regions" tab |
| 4.5 | PaddleOCR, page association, multi-page, graceful failure, no invented text | Done (tested) | `modules/ocr/ocr_engine.py`; `test_multipage_pdf`; "no readable text" warning; `test_values_are_copied_from_ocr_text` |
| 4.6 | Pretrained Transformer + rules + regex extraction of all listed fields; "Not Found"; no fabrication | Done (tested) | `modules/extraction/extractor.py` (BERT NER + rules); `test_*_extraction`, `test_missing_fields_are_not_found_never_invented`; field F1 in `outputs/end_to_end/` |
| 4.7 | Transformer reading-order component + sequence accuracy | Done (tested) | `modules/reading_order/`; `outputs/reading_order/`; trained on **synthetic** layouts (DECISIONS D10) |
| 4.8 | VAE: encoder/decoder, latent visualisation, augmentation, original vs generated, marked synthetic | Done | `modules/vae/vae.py`, `experiments/train_vae.py`, `outputs/vae/*SYNTHETIC*.png` |
| 5 | Dashboard sections (original, preprocessed, layout, segmentation, text, fields), highlighted fields, edit, Save/Reset, no annotated export | Done | `app.py` (Document Analysis / Extracted Data pages) |
| 6 | Excel + PDF export with category and fields | Done (tested) | `modules/export/exporter.py`, `tests/test_export.py` |
| 7 | Palette, sidebar items, dashboard text, upload screen, two-column analysis, friendly errors | Done (tested) | `.streamlit/config.toml`, `ui/styles.py`, `tests/test_app_smoke.py` |
| 8 | Local only, no login/history/bulk, temp files cleaned, offline after setup | Done | `ui/helpers.py` (temp file + `atexit`), `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK` |
| 9 | Public datasets verified (source, licence, size), subsets, scripts for download/extraction/organisation/dedup/labels/preprocessing/splits/visualisation, leakage prevention, dataset docs, 20–30 synthetic docs, train/test separation | Done (tested) | `scripts/download_datasets.py`, `scripts/prepare_datasets.py`, `scripts/generate_synthetic_docs.py`, `documentation/DATASET_CARD.md`, `tests/test_synthetic_data.py` |
| 10 | NumPy fundamentals: tensors, broadcasting, matmul, inner products, reshape, SVD, gradient check, MP neuron, sigmoid neuron, MLP, forward/back-prop, loss, updates, step/sigmoid/tanh, batch GD/SGD/Momentum/NAG, init/normalisation/regularisation/augmentation/tuning/overfitting/generalisation, plots, independent | Done (tested) | `modules/neural_fundamentals/`, `outputs/fundamentals/`, `tests/test_fundamentals.py` (18 tests). Only input standardisation is implemented (no batch-norm layer) |
| 11 | Transfer learning, separate NumPy/PyTorch implementations, real model outputs in app, experimental items labelled | Done | Pipeline loads trained checkpoints and skips a stage with a warning (never fakes output) if one is missing |
| 12A | Module tests for every component | Done (tested) | `tests/` (core, export, synthetic data, fundamentals, app smoke, integration) |
| 12B | Integration testing | Done (tested) | `tests/test_integration.py`, `experiments/eval_end_to_end.py` |
| 12C | Final document testing: clear, low quality, rotated, multi-page, missing fields, unsupported, corrupted | Done (tested) | `data/synthetic/edge_cases/`, results table in `EXPERIMENT_REPORT.md` |
| 12 | Metrics: accuracy, precision, recall, field F1, IoU, mAP, sequence accuracy, runtime, memory; confusion matrices, graphs, comparison tables, error analysis, robustness | Done | `outputs/**`, `documentation/EXPERIMENT_REPORT.md` |
| 13 | Modular architecture, folder structure | Done | see README §3 |
| 14/15 | Technical report, architecture diagrams, experiment report, user guide, PPT, demo video, README, model files, dataset/model cards | Done | `documentation/`, `presentation/`, `models/` |
| 16E | PROJECT_STATE.md, DECISIONS.md, README.md | Done | project root |

## B. UPES PBL compendium – Project 14 and common requirements (flagged explicitly)

| Compendium requirement | Status | Comment |
|---|---|---|
| **Implementation in C, C++ or Java** (baseline MLP, tensor maths, main inference, tests, CMake/Maven/Gradle) | **Gap (partial)** | The project deliberately uses **Python** (master-prompt decision). `java_baseline/` gives a dependency-free Java MLP (matrix ops, broadcasting, inner products, reshape, backprop, SGD + Momentum + Nesterov, gradient check, self-tests, `pom.xml`). It does **not** implement the main vision models in Java/C++, and Maven was not available to verify `pom.xml`. **Not claimed as fulfilled.** |
| Tensor sandbox, SVD, gradient checking with visual outputs | Done (Python + partial Java) | `modules/neural_fundamentals/tensor_math.py` |
| MP and sigmoid neurons, MLP with backprop, parameter vs hyperparameter tracking | Done (Python + Java) | `neurons.py`, `mlp.py`, `java_baseline/` |
| Batch GD, SGD, Momentum, Nesterov; initialisation, normalisation, regularisation, augmentation, overfitting/generalisation ablations | Done | `outputs/fundamentals/results.md` |
| **Hebbian, modified Hebbian, competitive, error-correction, Boltzmann/energy-based demos** | Done (NumPy) | `learning_rules.py`: Hebbian, Oja, winner-take-all, perceptron/delta, Hopfield energy, RBM CD-1. Originally outside the master prompt's scope, so they were added and are listed here explicitly. |
| Classify documents, segment layout, detect fields, reading order with Faster R-CNN or RetinaNet | Done | Faster R-CNN (main) + RetinaNet (comparison) |
| Visualise 2D (and 3D where appropriate) convolution operations | Done (2D) / not applicable (3D) | `experiments/visualize_conv.py` → `outputs/conv_visualization/`: fine-tuned ResNet-18 conv1 filters, feature maps of conv1/layer1/layer3, and a from-scratch NumPy 2D convolution (Sobel). 3D convolution is not used (single 2D pages; no volumetric or temporal data). |
| Benchmark ≥2 architectures for classification and detection | Done | Classification: SimpleCNN, ResNet-18 frozen, ResNet-18 FT, GoogLeNet. Detection: Faster R-CNN vs RetinaNet |
| **Instance-level segmentation** | **Not done** | Semantic segmentation (U-Net) plus object detection only; no Mask R-CNN instance masks. |
| Transformer reading order + VAE/GAN augmenter with latent visualisation; step/sigmoid/tanh comparison | Done | VAE (no GAN); activation comparison in the fundamentals module |
| Field F1, mAP, IoU, sequence accuracy, runtime, robustness, error analysis, responsible-use limits | Done | `EXPERIMENT_REPORT.md` |
| Go/no-go deployment recommendation (latency, memory, risks) | Done | `EXPERIMENT_REPORT.md` §9 |
| Demonstration video, report, presentation, user guide, dataset card, model card | Done | `presentation/`, `documentation/` |
| Individual contribution record | Done | This is a solo project; AI assistance is disclosed in the README and report. |
