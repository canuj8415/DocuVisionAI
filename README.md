# DocuVision AI — *Making Documents Intelligent.*

Deep Learning PBL project: **Document Layout Analysis and Intelligent Form Reader**
Student: **Anuj Chouhan** · Subject: Deep Learning (CSAI3027P), Semester V

DocuVision AI is a local web application that reads **application forms, invoices and receipts**. It works out the
document type (ResNet-18), finds layout regions (Faster R-CNN), segments them (U-Net), reads the text (PaddleOCR), puts
it in reading order (Transformer) and extracts key fields (rules + regex + BERT NER). Users can correct the results and
export them to Excel or PDF. Everything runs on your own computer; no document leaves the machine.

> **Honesty note.** Every number in this repository comes from scripts that were actually run (logs are in
> `outputs/logs/`, metrics in `outputs/**/*.json`). Anything not measured is labelled *Not Measured*. Synthetic data is
> always labelled synthetic. See `documentation/EXPERIMENT_REPORT.md` and `documentation/REQUIREMENTS_TRACEABILITY.md`.

> **About this repository:** source code, tests, Markdown documentation, diagrams and screenshots. The virtual environment, datasets (~1.7 GB) and trained model checkpoints (~0.9 GB) are not included because of their size; `scripts\download_datasets.py` and the training steps below rebuild them. Word/PDF exports of the documents and the slide deck are also left out; the Markdown versions in `documentation/` have the same content.

---

## 1. Quick start (Windows 11)

```powershell
cd "DocuVisionAI"
.\run.bat
```
`run.bat` activates the virtual environment and opens **http://localhost:8501**. The first analysis loads the models,
which takes about 30–50 s; after that each page takes a few seconds (about 1.6–4.4 s per single-page document, depending on how busy the PC is).

### Fresh installation (another PC)
```powershell
py -3.12 -m venv venv
.\venv\Scripts\python -m pip install --upgrade pip
# check `nvidia-smi` first; cu128 wheels need an NVIDIA driver with CUDA >= 12.8 (otherwise use the CPU wheels)
.\venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\venv\Scripts\python -m pip install -r requirements.txt
```
The first run downloads the pretrained PaddleOCR models (~20 MB) and `dslim/bert-base-NER` (~430 MB). After that the
app works **offline**.

## 2. Reproduce data, training and evaluation

```powershell
.\venv\Scripts\python scripts\download_datasets.py        # FUNSD, CORD-v2 subset, invoices, RVL-CDIP subset (~1.3 GB)
.\venv\Scripts\python scripts\prepare_datasets.py         # splits, de-duplication, label conversion, plots
.\venv\Scripts\python scripts\generate_synthetic_docs.py  # 30 synthetic documents + edge cases
.\venv\Scripts\python scripts\generate_synthetic_docs.py --validation-only   # synthetic validation split (model selection)
.\venv\Scripts\python scripts\build_validation_gt.py      # extraction ground truth for the never-inspected validation splits
.\venv\Scripts\python experiments\train_classifier.py     # SimpleCNN / ResNet-18 frozen / ResNet-18 FT / GoogLeNet
.\venv\Scripts\python experiments\train_classifier.py --archs resnet18 --add_synthetic 5   # + 20 synthetic training docs
.\venv\Scripts\python experiments\select_classifier.py    # validation-only rule picks the deployed classifier
.\venv\Scripts\python experiments\train_detector.py --arch fasterrcnn --epochs 16
.\venv\Scripts\python experiments\train_detector.py --arch retinanet --epochs 12
.\venv\Scripts\python experiments\train_unet.py
.\venv\Scripts\python experiments\train_reading_order.py
.\venv\Scripts\python experiments\train_vae.py
.\venv\Scripts\python experiments\eval_end_to_end.py      # full-pipeline field F1 (test split), runtime, edge cases
.\venv\Scripts\python experiments\eval_end_to_end.py --split validation --n_cord 100   # unbiased extraction estimate
bash scripts/run_multiseed.sh                             # repeat key experiments with seeds 1-3 (variance)
.\venv\Scripts\python -m modules.neural_fundamentals.experiments   # NumPy fundamentals (independent)
java_baseline\build.bat                                   # Java MLP baseline (JDK 17+)
.\venv\Scripts\python -m pytest tests -q                  # all automated tests
```
(`scripts\run_training.sh` runs all the training scripts in sequence from Git Bash.) Deployed models use seed 42; extra seeds 1–3 measure run-to-run variance.

## 3. Project structure

```
app.py, ui/              Streamlit application (6 pages, palette from the spec)
config/settings.py       paths, classes, thresholds, checkpoints
modules/
  preprocessing/         PDF/image loading, OpenCV preprocessing, deskew
  classification/        ResNet-18 / GoogLeNet / SimpleCNN + inference wrapper
  layout/                Faster R-CNN / RetinaNet builders, from-scratch U-Net, segmenter
  ocr/                   PaddleOCR wrapper
  reading_order/         Transformer reading-order model, synthetic layout generator
  extraction/            rules + regex + BERT-NER field extraction
  vae/                   convolutional VAE
  export/                Excel / PDF export
  neural_fundamentals/   NumPy-only fundamentals (independent module)
  pipeline.py            end-to-end pipeline used by the app
experiments/             training + evaluation scripts
scripts/                 dataset download / preparation, synthetic docs, diagrams
models/                  trained checkpoints (*.pt)
data/                    raw/, processed/, synthetic/, train|validation|test manifests
outputs/                 metrics JSON, plots, logs
tests/                   pytest suites (unit, integration, app smoke)
java_baseline/           Java MLP baseline (compendium compliance, partial)
documentation/           report, experiment report, dataset & model cards, user guide, diagrams, traceability
presentation/            PPT + demo video
PROJECT_STATE.md, DECISIONS.md
```

## 4. Documentation

| Document | Path |
|---|---|
| **Navigation guide (folders + code map)** | `documentation/PROJECT_NAVIGATION_GUIDE.md` (+ `.pdf`) |
| **Plain-language guide (start here)** | `documentation/LAYMAN_GUIDE.md` (+ `.docx`) |
| Technical report | `documentation/TECHNICAL_REPORT.md` (+ `.docx`) |
| Experiment / performance report | `documentation/EXPERIMENT_REPORT.md` |
| Dataset card | `documentation/DATASET_CARD.md` |
| Model cards | `documentation/MODEL_CARDS.md` |
| User guide | `documentation/USER_GUIDE.md` |
| Requirements traceability matrix | `documentation/REQUIREMENTS_TRACEABILITY.md` |
| Architecture diagrams | `documentation/diagrams/*.png` |
| Interface contract | `documentation/INTERFACE_CONTRACT.md` |
| Presentation / demo video | `presentation/` |

## 5. Acknowledgements and AI-assistance disclosure

* Pretrained weights: torchvision (ImageNet ResNet-18/GoogLeNet, COCO Faster R-CNN/RetinaNet), PaddleOCR PP-OCRv5,
  Hugging Face `dslim/bert-base-NER`.
* Datasets: FUNSD, CORD-v2, katanaml invoices, RVL-CDIP subset (licences in the dataset card).
* **AI assistance:** the code and documents were developed with an AI coding assistant (Claude), following the student's
  master specification. The student is responsible for understanding and defending every component.

## 6. Known limitations

See the experiment report. In short: small datasets with source bias, FUNSD layout classes only (no table class), OCR
runs on the CPU, the reading-order model is trained on synthetic layouts, and the project is written in Python rather than
the C/C++/Java the PBL compendium asks for (a partial Java baseline is included).
