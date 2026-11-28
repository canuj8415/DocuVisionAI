# PROJECT_STATE.md – DocuVision AI

_Last updated: 2026-11-23 early morning (evaluation day)._

## Overall status: COMPLETE (all agreed deliverables built, trained, tested and documented)

## Installation status
* Python 3.12.10 venv at `venv/` (DECISIONS D1); PyTorch 2.11.0+cu128 / torchvision 0.26, CUDA available on the RTX 4070 Laptop (8 GB).
* paddlepaddle **3.1.1** (CPU) + paddleocr 3.7 (3.3.1 crashed; the working configuration is in `modules/ocr/ocr_engine.py`).
* transformers 5.24 (`dslim/bert-base-NER` cached), streamlit, openpyxl, reportlab, python-pptx, python-docx, playwright (uses the installed MS Edge), imageio-ffmpeg.
* After the first run, all models are cached locally → the app works offline.

## Dataset status
* Downloaded: FUNSD (full), CORD-v2 (test + val + 1/4 train), katanaml invoices (full), RVL-CDIP 100/class subset (~1.3 GB in `data/raw/`).
* Prepared: `data/processed/` (FUNSD layout JSON, classification folders, extraction ground truth), manifests in `data/{train,validation,test}/`, 459 near-duplicates removed.
* Synthetic: 20 train / 10 test documents + 9 edge cases (`data/synthetic/`), 22k synthetic layouts generated on the fly.

## Model status (all checkpoints in `models/`)
| Model | Status | Key test result |
|---|---|---|
| Classifier – ResNet-18 FT (+synthetic, deployed) | trained, evaluated | over 4 seeds: 94.8 ± 0.8 % test acc (public-data-only variant 93.7 ± 1.2 %); deployed = seed 42 |
| Classifier baselines – SimpleCNN, ResNet-18 frozen, GoogLeNet | trained, evaluated | 88.9 % / 87.6 % / 93.8 % |
| Faster R-CNN (FUNSD) | trained, evaluated | mAP 0.320, mAP50 0.551 |
| RetinaNet (FUNSD) | **partially trained** (stopped by low memory after epoch 7/12; two later retries could not start), best checkpoint evaluated | mAP 0.092 |
| U-Net (scratch) | trained, evaluated (4 seeds) | mIoU 0.326 ± 0.025, fg IoU 0.757 (seed 42) vs Otsu 0.516 |
| Reading-order Transformer | trained, evaluated | exact seq. 71.1 % vs 3.8 % (synthetic); 98 % vs 96 % (CORD real) |
| VAE | trained, evaluated | augmentation gave no gain (76.0 % → 74.8 %) |
| NumPy fundamentals + Java baseline | done | 18 pytest + 11 Java self-checks pass |

## Testing status
* `venv\Scripts\python -m pytest tests -q` → **87 passed, 1 skipped** (the skip is intentional: that check runs inside another test). Log: `outputs/logs/pytest_all.txt`.
* End-to-end evaluation (`experiments/eval_end_to_end.py`): invoice micro-F1 0.962, CORD total F1 0.874, synthetic docs 0.92–1.00 (validation documents never inspected: CORD total F1 0.848, n = 97; invoices 7/7 docs perfect), all 9 edge cases handled, 1.6–4.4 s/document depending on PC load.
  Extraction rules were refined after inspecting errors on these documents (disclosed; pre-fix numbers in the experiment report §9.6).
* Real app verified end to end with Playwright (`scripts/record_demo.py`): 3 consecutive documents incl. a 3-page PDF.

## Deliverables
| Deliverable | Location |
|---|---|
| Application | `app.py`, `run.bat` |
| Source code | `modules/`, `experiments/`, `scripts/`, `ui/` |
| Trained models | `models/` |
| Dataset scripts / docs | `scripts/download_datasets.py`, `scripts/prepare_datasets.py`, `documentation/DATASET_CARD.md` |
| Fundamentals module | `modules/neural_fundamentals/`, `java_baseline/` |
| Tests + results | `tests/`, `outputs/` |
| Technical report | `documentation/TECHNICAL_REPORT.md/.docx` |
| Experiment / performance report | `documentation/EXPERIMENT_REPORT.md/.docx` |
| Model cards, user guide, traceability matrix | `documentation/` |
| Architecture diagrams | `documentation/diagrams/` |
| Presentation (8 slides) | `presentation/DocuVision_AI_Presentation.pptx` |
| Demo video (4 min, real app) | `presentation/DocuVision_AI_demo.mp4` |

## Current errors / known issues
* **Intermittent native OCR crash:** in repeated runs of the real-pipeline UI test, PaddleOCR crashed the process (Windows access violation) in a minority of runs and passed in the others (last two full-suite runs: both passed). If it happens in the app, restart `run.bat`; keep `presentation\DocuVision_AI_demo.mp4` ready as backup.
* The Streamlit app that was already open before the fixes is running old code: close it and restart with `run.bat`.
* Machine memory: the Windows commit limit (~40.8 GB) is nearly exhausted by other open applications (games, editors, browsers).
  **Before the demo, close heavy applications.** Training must run one job at a time.
* The first analysis after starting the app takes ~30–50 s (model loading); later pages take ~2–5 s.
* Known gaps (see the traceability matrix): C/C++/Java main implementation (Python by decision; partial Java baseline), no instance
  segmentation, no table/paragraph layout classes, RetinaNet comparison not equal-budget.

## Next development step (future work)
More real invoices/receipts to reduce source bias; a DocLayNet subset for table/paragraph classes; a layout-language model (LayoutLM-style)
for extraction; finish the RetinaNet 12-epoch run on a machine with more free memory.
