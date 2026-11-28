# DocuVision AI – Training Summary and Navigation Guide

Project folder: `DocuVisionAI\`   ·   Status: 22 Nov 2026, night before the evaluation

## 1. How many times the models have trained (completed runs)

| Model | Completed runs | Epochs per run | What the runs are |
|---|---|---|---|
| Document classifier | 11 | 10 (SimpleCNN 20) | SimpleCNN, frozen ResNet-18, ResNet-18, GoogLeNet, ResNet-18 + synthetic docs; plus repeats with seeds 1, 2, 3 for both ResNet-18 variants |
| Layout detector | 2 | 16 / 7 | Faster R-CNN (16 epochs); RetinaNet (stopped by low memory after epoch 7; two later retries could not start) |
| U-Net segmentation | 4 | 40 | seeds 42, 1, 2, 3 |
| Reading-order Transformer | 4 | 20 | seeds 42, 1, 2, 3 |
| VAE | 1 (+ 3 small augmenting VAEs) | 60 (150) | main VAE; small VAEs inside the augmentation experiment |
| **Total** | **22 runs** | **≈ 440 epochs** | ≈ 31,000 weight updates (the Transformer alone ≈ 25,000) |

In addition, about a dozen attempts crashed because the laptop ran out of memory (other open applications) and were
re-run; the results of those crashed attempts were not used. The NumPy fundamentals module also trains dozens of small
teaching networks (not project models). Why not "1000 times": scores stop improving after about 10–30 epochs and more
training causes overfitting; instead, the key experiments were repeated with different random seeds, and the report
(`EXPERIMENT_REPORT.md` §7b) gives mean ± standard deviation.

## 2. What each folder holds

| Folder / file | What is inside |
|---|---|
| `run.bat` | Double-click to start the app (opens http://localhost:8501). |
| `app.py`, `ui\` | The web app (pages, styling, upload handling). |
| `config\` | `settings.py` – all settings: class names, paths, thresholds. |
| `modules\` | The brain – one sub-folder per pipeline station (see section 3). |
| `models\` | Trained model files (.pt). `classification\resnet18_doccls.pt` is the one the app uses (`DEPLOYED.json` explains why); `detection\`, `segmentation\`, `transformer\`, `vae\` hold the others; `_seed1/2/3` files are repeat runs. |
| `data\raw\` | Downloaded datasets as they came: funsd, cord, invoices, rvl_cdip_small. |
| `data\processed\` | Prepared data: `classification\{train,validation,test}\<class>\` images, `funsd\` layout boxes, `extraction_gt\` correct answers used for scoring. |
| `data\synthetic\` | Our generated documents: train, test, validation, edge_cases (corrupted, rotated, multi-page, wrong format…). |
| `data\train`, `data\validation`, `data\test` | `manifest.csv` files listing which image belongs to which split. |
| `experiments\` | Training and evaluation scripts. |
| `scripts\` | Helper scripts: data download/preparation, synthetic documents, diagrams, reports, slides, demo video, training chains. |
| `tests\` | Automated tests (run: `venv\Scripts\python -m pytest tests -q`; 87 pass, 1 intentionally skipped). |
| `outputs\` | All results: one folder per model with metric JSON files and plots; `end_to_end\` full-pipeline scores; `dataset\` data charts; `fundamentals\` maths experiments; `conv_visualization\` CNN filter pictures; `logs\` every training log. |
| `documentation\` | Read `LAYMAN_GUIDE` first; then TECHNICAL_REPORT, EXPERIMENT_REPORT, DATASET_CARD, MODEL_CARDS, USER_GUIDE, REQUIREMENTS_TRACEABILITY, this guide, `diagrams\`. |
| `presentation\` | Slides (.pptx), demo video (.mp4), app screenshots. |
| `java_baseline\` | Small Java neural network (course C/C++/Java requirement). |
| `venv\` | Installed Python libraries – do not touch. |
| `README.md`, `PROJECT_STATE.md`, `DECISIONS.md` | Overview, current status, why each decision was made. |

## 3. Which part of the code is where (brief)

**Application**

| File | Does |
|---|---|
| `app.py` | Streamlit pages: Dashboard, Upload, Analysis, Extracted Data, Export, Settings |
| `ui\helpers.py` | temp-file handling, upload checks, export record, device/checkpoint info |
| `ui\styles.py` | colours, CSS, logo, probability bars, legend |
| `modules\pipeline.py` | runs all 8 stations in order; returns one result dict |

**Pipeline stations (modules\)**

| File | Does |
|---|---|
| `preprocessing\preprocess.py` | load PDF/image, resize, denoise, contrast, deskew, threshold |
| `classification\classifier.py` | ResNet-18 / GoogLeNet / SimpleCNN builders + `DocClassifier` (predicts type) |
| `layout\layout_models.py` | Faster R-CNN / RetinaNet builders, `LayoutDetector`, `Segmenter`, box drawing |
| `layout\unet.py` | our U-Net network + Dice loss |
| `ocr\ocr_engine.py` | PaddleOCR wrapper (text + boxes + confidence) |
| `reading_order\model.py` | our Transformer, ranking loss, line heuristic, sequence metrics |
| `reading_order\synthetic_layouts.py` | generates synthetic page layouts for training |
| `extraction\extractor.py` | field extraction: label rules, regex (money, dates, e-mail, phone), BERT NER, line items |
| `vae\vae.py` | VAE network, loss, augmentation, "SYNTHETIC" stamp |
| `export\exporter.py` | Excel and PDF report creation |
| `neural_fundamentals\*.py` | NumPy: `tensor_math`, `neurons`, `mlp`, `optimizers`, `learning_rules`, `experiments` |

**Training and evaluation (experiments\)**

| File | Does |
|---|---|
| `train_classifier.py` | trains/compares the 4 classifiers (+ synthetic-doc variant, seeds) |
| `select_classifier.py` | picks the deployed classifier with a validation-only rule |
| `train_detector.py` | trains/evaluates Faster R-CNN and RetinaNet |
| `train_unet.py` | trains/evaluates the U-Net vs Otsu baseline |
| `train_reading_order.py` | trains/evaluates the Transformer vs heuristic |
| `train_vae.py` | trains the VAE, latent plots, augmentation experiment |
| `eval_end_to_end.py` | runs the whole pipeline on test/validation documents: field F1, runtime, edge cases |
| `visualize_conv.py` | CNN filter / feature-map pictures |
| `common.py` | shared helpers (seed, plots, JSON) |

**Helper scripts (scripts\)**

| File | Does |
|---|---|
| `download_datasets.py` / `prepare_datasets.py` | get datasets / build splits, remove duplicates, plots |
| `generate_synthetic_docs.py` | creates the synthetic forms, invoices, receipts, edge cases |
| `build_validation_gt.py` | answer keys for validation documents |
| `build_reports.py` / `build_presentation.py` / `md_to_docx.py` | experiment report / slides / Word versions from real results |
| `make_diagrams.py` / `record_demo.py` | architecture diagrams / demo video of the real app |
| `run_training.sh`, `run_multiseed.sh`, `run_final.sh` | run training jobs one after another |

**Tests (`tests\`)**: `test_core_modules.py` (stations), `test_regressions.py` (fixed bugs), `test_integration.py`
(whole pipeline), `test_app_e2e.py` (real app run), `test_export.py`, `test_synthetic_data.py`, `test_fundamentals.py`, `test_app_smoke.py` (app pages).

## 4. Quick paths for the demo
* Start the app: `run.bat`
* Demo document: `data\synthetic\test\invoice_06.png` (also `data\synthetic\edge_cases\multipage.pdf`)
* Backup video: `presentation\DocuVision_AI_demo.mp4`  ·  Slides: `presentation\DocuVision_AI_Presentation.pptx`
* Plain-language explanation: `documentation\LAYMAN_GUIDE.pdf`
