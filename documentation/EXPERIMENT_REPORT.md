# Experiment & Performance Report – DocuVision AI

All numbers are read automatically from the metric files in `outputs/` by `scripts/build_reports.py`.
Hardware: NVIDIA RTX 4070 Laptop (8 GB), Windows 11, PyTorch 2.11 + CUDA 12.8; OCR on CPU. Seed 42.

## 1. Data

| split | Application Form | Invoice | Receipt | total |
|---|---|---|---|---|
| train | 174 | 78 | 189 | 441 |
| validation | 45 | 32 | 97 | 174 |
| test | 75 | 51 | 100 | 226 |

Near-duplicates removed (dHash, Hamming ≤ 4 across splits): **459**. FUNSD layout pages: 129 train / 20 val / 50 test. Details: `documentation/DATASET_CARD.md`.

![class distribution](../outputs/dataset/class_distribution.png)
![FUNSD labels](../outputs/dataset/funsd_label_distribution.png)

## 2. Document classification

Metric choice: accuracy plus **macro** precision / recall / F1, because the classes are imbalanced and every class matters equally. Test split = original dataset test splits (never used for model selection; the best epoch was chosen on the validation split).

Note: 'synthetic test acc' is out-of-distribution only for models trained without synthetic documents; for `*_plus_synth` it is an in-generator held-out set.

| model | test acc | macro P | macro R | macro F1 | best val acc | synthetic test acc (n=10) | trainable params (M) | train min | ms / img |
|---|---|---|---|---|---|---|---|---|---|
| simplecnn | 88.9% | 0.882 | 0.891 | 0.875 | 89.1% | 40.0% | 0.098 | 2.67 | 3.73 |
| resnet18_frozen | 87.6% | 0.850 | 0.856 | 0.852 | 92.5% | 50.0% | 0.002 | 1.35 | 4.28 |
| resnet18 | 95.1% | 0.945 | 0.938 | 0.941 | 90.2% | 30.0% | 11.178 | 2.16 | 4.9 |
| googlenet | 93.8% | 0.929 | 0.917 | 0.921 | 90.8% | 30.0% | 5.603 | 1.37 | 9.5 |
| resnet18_plus_synth | 93.8% | 0.925 | 0.921 | 0.923 | 92.0% | 100.0% | 11.178 | 1.07 | 6.63 |
| resnet18_seed1 | 92.9% | 0.916 | 0.911 | 0.913 | 92.0% | 40.0% | 11.178 | 0.66 | 1.36 |
| resnet18_plus_synth_seed1 | 95.1% | 0.945 | 0.934 | 0.939 | 91.4% | 100.0% | 11.178 | 0.61 | 1.47 |
| resnet18_seed2 | 94.2% | 0.930 | 0.931 | 0.930 | 93.7% | 30.0% | 11.178 | 0.59 | 2.18 |
| resnet18_plus_synth_seed2 | 94.7% | 0.933 | 0.938 | 0.935 | 93.1% | 100.0% | 11.178 | 0.64 | 1.55 |
| resnet18_plus_synth_seed3 | 95.6% | 0.947 | 0.943 | 0.945 | 91.4% | 100.0% | 11.178 | 0.66 | 1.57 |
| resnet18_seed3 | 92.5% | 0.906 | 0.912 | 0.908 | 92.0% | 40.0% | 11.178 | 0.55 | 1.57 |

**ResNet-18 (fine-tuned) – test confusion matrix** (rows = true, columns = predicted):

| true \ pred | Application Form | Invoice | Receipt |
|---|---|---|---|
| Application Form | 72 | 3 | 0 |
| Invoice | 7 | 44 | 0 |
| Receipt | 1 | 0 | 99 |

![confusion](../outputs/classification/resnet18_confusion.png)
![loss curves](../outputs/classification/resnet18_loss.png)
![accuracy curves](../outputs/classification/resnet18_acc.png)

**Robustness (ResNet-18 FT, test split, accuracy under perturbation):**

| clean | gaussian_blur | gaussian_noise | rotation_5deg | jpeg_q15 | low_contrast |
|---|---|---|---|---|---|
| 95.1% | 93.8% | 95.6% | 94.7% | 95.6% | 93.4% |

**Error analysis:** 11 test errors. Examples:

| file | true | pred | conf |
|---|---|---|---|
| funsd_83594639.png | Application Form | Invoice | 0.50 |
| rvl_test_26.png | Application Form | Invoice | 0.79 |
| rvl_test_40.png | Application Form | Invoice | 0.61 |
| rvl_test_276.png | Invoice | Application Form | 0.73 |
| rvl_test_278.png | Invoice | Application Form | 0.88 |
| rvl_test_283.png | Invoice | Application Form | 0.75 |
| rvl_test_287.png | Invoice | Application Form | 0.67 |
| rvl_test_288.png | Invoice | Application Form | 0.95 |
| rvl_test_291.png | Invoice | Application Form | 0.88 |
| rvl_test_299.png | Invoice | Application Form | 0.61 |

**Deployed classifier checkpoint:** `resnet18_plus_synth` – Chosen by a validation-only rule fixed in advance: mean over 4 seeds of 0.5*real-validation accuracy + 0.5*synthetic-validation accuracy (12 separately generated digital documents). Scores: resnet18 0.689, resnet18_plus_synth 0.960. Test data was not used for the choice.

**Model selection (validation data only):**

| variant | seeds | mean real-val acc | mean synthetic-val acc | selection score |
|---|---|---|---|---|
| resnet18 | 4 | 92.0% | 45.8% | 0.689 |
| resnet18_plus_synth | 4 | 92.0% | 100.0% | 0.960 |

**Per-source test accuracy (dataset-bias check, seed-42 models):** a class that comes from a single source can be recognised by its *source style*; accuracy per source shows where the model is reliable.

| class / source | n | resnet18 | resnet18_plus_synth |
|---|---|---|---|
| Application Form / FUNSD | 50 | 98.0% | 94.0% |
| Application Form / RVL-CDIP | 25 | 92.0% | 88.0% |
| Invoice / RVL-CDIP | 25 | 72.0% | 68.0% |
| Invoice / katanaml-invoices | 26 | 100.0% | 100.0% |
| Receipt / CORD-v2 | 100 | 99.0% | 100.0% |

**Deployed model (`resnet18_plus_synth`) – test confusion matrix:**

| true / pred | Application Form | Invoice | Receipt |
|---|---|---|---|
| Application Form | 69 | 6 | 0 |
| Invoice | 8 | 43 | 0 |
| Receipt | 0 | 0 | 100 |

Robustness of the deployed model:

| clean | gaussian_blur | gaussian_noise | rotation_5deg | jpeg_q15 | low_contrast |
|---|---|---|---|---|---|
| 93.8% | 95.1% | 94.2% | 93.8% | 95.1% | 94.7% |

**2D convolution visualisation** (`experiments/visualize_conv.py`):

![conv1 filters](../outputs/conv_visualization/conv1_filters.png)
![feature maps](../outputs/conv_visualization/feature_maps.png)
![NumPy 2D convolution](../outputs/conv_visualization/numpy_conv2d_sobel.png)

## 3. Layout detection (FUNSD, 50 test forms)

Metrics: COCO mAP@[.5:.95] (localisation quality averaged over IoU thresholds), mAP@0.5, mean IoU of matched boxes (IoU ≥ 0.5, score ≥ 0.5) and latency.

| model | mAP | mAP50 | mAP75 | mAR@100 | mean IoU | AP header | AP question | AP answer | AP other | ms/img | train min | GPU MB | params M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fasterrcnn | 0.320 | 0.551 | 0.346 | 0.473 | 0.810 | 0.229 | 0.384 | 0.366 | 0.300 | 128 | 18.28 | 2679.2 | 43.27 |
| retinanet | 0.092 | 0.197 | 0.070 | 0.323 | 0.808 | 0.043 | 0.205 | 0.090 | 0.030 | 103 | Not Measured | Not Measured | 36.41 |

![val mAP](../outputs/detection/fasterrcnn_val_map.png)
![loss](../outputs/detection/fasterrcnn_loss.png)
![matched-box confusion](../outputs/detection/fasterrcnn_confusion.png)
![example](../outputs/detection/fasterrcnn_example_0.png)

## 4. Semantic segmentation – U-Net (from scratch) vs classical baseline

IoU is computed per test image and then averaged (images where a class is absent are skipped); mIoU averages the 4 region classes. With only 20 validation forms, validation mIoU (best epoch) is noisy.

| class | IoU (test) |
|---|---|
| header | 0.245 |
| question | 0.407 |
| answer | 0.376 |
| other | 0.271 |
| **mIoU (4 classes)** | 0.325 |
| pixel accuracy | 0.899 |
| text-vs-background IoU – U-Net | 0.757 |
| text-vs-background IoU – Otsu + dilation baseline | 0.516 |

Best epoch 33 (val mIoU 0.400), 1.942 M params, 11.77 min, peak GPU 2955.4 MB.

![loss](../outputs/segmentation/unet_loss.png)
![input | ground truth | prediction](../outputs/segmentation/unet_example_0.png)

## 5. Reading order – Transformer vs heuristic

| test set | method | exact sequence acc | position acc | Kendall τ |
|---|---|---|---|---|
| synthetic layouts (1,000 held-out, SYNTHETIC) | Transformer | 71.1% | 98.2% | 0.9990 |
| synthetic layouts (1,000 held-out, SYNTHETIC) | line heuristic | 3.8% | 64.0% | 0.9583 |
| CORD-v2 real receipts (test) | Transformer | 98.0% | 99.4% | 0.9986 |
| CORD-v2 real receipts (test) | line heuristic | 96.0% | 99.1% | 0.9973 |

Interpretation: on receipts (single column) the simple heuristic is already near-perfect, so the Transformer can only match it. On multi-column / sidebar / key–value layouts the heuristic interleaves columns, while the Transformer, which attends to all boxes at once, learns column structure. The synthetic result is a controlled experiment, **not** real-world performance.

![example](../outputs/reading_order/ro_example.png)
![validation](../outputs/reading_order/ro_val.png)

## 6. VAE (generative augmentation)

Latent dim 16, best val negative-ELBO 1749.6 per image, 0.25 min.

**Augmentation experiment** (tiny CNN, 64×64, low-data subset; generated images come only from the training subset):

| setting | subset size | generated | test acc per seed | mean |
|---|---|---|---|---|
| without VAE augmentation | 42 | 0 | 0.757, 0.761, 0.761 | 76.0% |
| with VAE augmentation | 42 | 126 | 0.761, 0.748, 0.761 | 75.7% |

![original vs SYNTHETIC](../outputs/vae/vae_augmentation_original_vs_SYNTHETIC.png)
![latent t-SNE](../outputs/vae/vae_latent_tsne.png)
![latent PCA](../outputs/vae/vae_latent_pca.png)
![reconstructions](../outputs/vae/vae_reconstructions.png)

## 7. End-to-end pipeline (OCR + extraction) on held-out documents

Field-level precision/recall/F1 with normalised exact match (amounts compared on digits; text lower-cased alphanumerics). Extraction is scored with the true category (classification errors are reported separately). Line items are matched on their price.

**invoices** (n = 26 documents)

| field | precision | recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Invoice Number | 1.000 | 1.000 | 1.000 | 26 | 0 | 0 |
| Customer Name | 0.885 | 0.885 | 0.885 | 23 | 3 | 3 |
| Date | 1.000 | 1.000 | 1.000 | 26 | 0 | 0 |
| Total Amount | 0.962 | 0.962 | 0.962 | 25 | 1 | 1 |
| ALL (micro) | 0.962 | 0.962 | 0.962 | 100 | 4 | 4 |

Line items: P 0.579 · R 1.000 · F1 0.734 (TP 106, pred 183, GT 106)

**cord** (n = 50 documents)

| field | precision | recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Total Amount | 0.950 | 0.808 | 0.874 | 38 | 2 | 9 |
| ALL (micro) | 0.950 | 0.808 | 0.874 | 38 | 2 | 9 |

Line items: P 0.575 · R 0.794 · F1 0.667 (TP 100, pred 174, GT 126)

**synthetic_Application Form** (n = 3 documents)

| field | precision | recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Name | 0.667 | 0.667 | 0.667 | 2 | 1 | 1 |
| Email | 1.000 | 1.000 | 1.000 | 3 | 0 | 0 |
| Phone Number | 1.000 | 1.000 | 1.000 | 3 | 0 | 0 |
| Address | 1.000 | 1.000 | 1.000 | 3 | 0 | 0 |
| ALL (micro) | 0.917 | 0.917 | 0.917 | 11 | 1 | 1 |

**synthetic_Invoice** (n = 3 documents)

| field | precision | recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Invoice Number | 1.000 | 0.667 | 0.800 | 2 | 0 | 1 |
| Customer Name | 1.000 | 1.000 | 1.000 | 3 | 0 | 0 |
| Date | 1.000 | 1.000 | 1.000 | 3 | 0 | 0 |
| Total Amount | 1.000 | 1.000 | 1.000 | 3 | 0 | 0 |
| ALL (micro) | 1.000 | 0.917 | 0.957 | 11 | 0 | 1 |

Line items: P 0.636 · R 1.000 · F1 0.778 (TP 14, pred 22, GT 14)

**synthetic_Receipt** (n = 4 documents)

| field | precision | recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Shop Name | 1.000 | 1.000 | 1.000 | 4 | 0 | 0 |
| Date | 1.000 | 1.000 | 1.000 | 4 | 0 | 0 |
| Total Amount | 1.000 | 1.000 | 1.000 | 4 | 0 | 0 |
| ALL (micro) | 1.000 | 1.000 | 1.000 | 12 | 0 | 0 |

Line items: P 0.690 · R 1.000 · F1 0.816 (TP 20, pred 29, GT 20)

**Classifier accuracy inside the pipeline:** cord: 100.0%, invoices: 100.0%, synthetic_Application Form: 100.0%, synthetic_Invoice: 100.0%, synthetic_Receipt: 100.0%

**Mean runtime per document (s)** on cuda:

| load | preprocess | classify | layout | segment | ocr | reading_order | extract | total |
|---|---|---|---|---|---|---|---|---|
| 0.026 | 0.757 | 0.054 | 0.326 | 0.057 | 3.127 | 0.009 | 0.079 | 4.439 |

Peak GPU memory during inference: 972.7 MB. Reading-order method: transformer.

### Final document testing (edge cases)

| file | outcome | pages | predicted category | fields correct | note |
|---|---|---|---|---|---|
| clear_invoice.png | processed | 1 | Invoice | 4/4 |  |
| corrupted.pdf | friendly error | - | - | - | This PDF appears to be corrupted and could not be opened. |
| empty.png | friendly error | - | - | - | The file is empty or missing. Please upload a valid document. |
| low_quality_scan.jpg | processed | 1 | Application Form | 3/4 |  |
| missing_fields_form.png | processed | 1 | Application Form | 2/2 |  |
| multipage.pdf | processed | 3 | Application Form | 4/4 |  |
| rotated_receipt.png | processed | 1 | Receipt | 3/3 |  |
| sample.docx | friendly error | - | - | - | Unsupported file format '.docx'. Please upload a PDF, JPG, JPEG or PNG file. |
| sample.txt | friendly error | - | - | - | Unsupported file format '.txt'. Please upload a PDF, JPG, JPEG or PNG file. |

### 7c. Unbiased extraction estimate – validation documents never inspected while writing the rules

**invoices (validation)** (n = 7 documents)

| field | precision | recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Invoice Number | 1.000 | 1.000 | 1.000 | 7 | 0 | 0 |
| Customer Name | 1.000 | 1.000 | 1.000 | 7 | 0 | 0 |
| Date | 1.000 | 1.000 | 1.000 | 7 | 0 | 0 |
| Total Amount | 1.000 | 1.000 | 1.000 | 7 | 0 | 0 |
| ALL (micro) | 1.000 | 1.000 | 1.000 | 28 | 0 | 0 |

Line items: P 0.708 · R 1.000 · F1 0.829

**cord (validation)** (n = 97 documents)

| field | precision | recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Total Amount | 0.876 | 0.821 | 0.848 | 78 | 11 | 17 |
| ALL (micro) | 0.876 | 0.821 | 0.848 | 78 | 11 | 17 |

Line items: P 0.515 · R 0.719 · F1 0.600

## 7b. Run-to-run variance (repeated training with different random seeds)

Experiments were repeated with seeds 1, 2, 3 in addition to the original seed 42 (same data, same hyper-parameters; the seed changes weight initialisation of new layers, data order and augmentation). Values are mean ± sample standard deviation over the runs that **completed** (n). Repeats that were killed by Windows out-of-memory errors (other applications) were simply re-run until they completed; no run was discarded for its result. cuDNN is not run in deterministic mode, so runs are not bit-exact. Deployed models are the seed-42 runs.

| model | metric | mean ± std | n runs |
|---|---|---|---|
| ResNet-18 FT (public data) | test accuracy | 0.9369 ± 0.0122 | 4 |
| ResNet-18 FT (public data) | test macro-F1 | 0.9231 ± 0.0152 | 4 |
| ResNet-18 FT (public data) | synthetic test accuracy (OOD only without synthetic training) | 0.3500 ± 0.0577 | 4 |
| ResNet-18 FT + synthetic docs | test accuracy | 0.9480 ± 0.0076 | 4 |
| ResNet-18 FT + synthetic docs | test macro-F1 | 0.9352 ± 0.0093 | 4 |
| ResNet-18 FT + synthetic docs | synthetic test accuracy (OOD only without synthetic training) | 1.0000 ± 0.0000 | 4 |
| U-Net | test mIoU | 0.3262 ± 0.0253 | 4 |
| U-Net | text-vs-background IoU | 0.7566 ± 0.0081 | 4 |
| Reading-order Transformer | exact sequence acc (synthetic) | 0.7220 ± 0.0156 | 4 |
| Reading-order Transformer | exact sequence acc (CORD real) | 0.9625 ± 0.0310 | 4 |

## 8. Neural-network fundamentals (NumPy, separate module)

Full measured tables: `outputs/fundamentals/results.md` (embedded below). Java baseline run log: `outputs/fundamentals/java_baseline_run.txt`.


Generated by `python -m modules.neural_fundamentals.experiments` (total runtime 171.4 s). All numbers below are produced by that run with fixed seeds.

### 1. Tensor maths

- Broadcasting vs explicit loops, max |diff|: 0
- `A @ B` vs triple-loop matmul, max |diff|: 0
- Reshape [2, 4, 5] -> [2, 20] -> back, exact: True
- Gradient check of f(W)=sum(tanh(XW)): relative error 4.81e-11

### SVD low-rank compression of a synthetic [64, 96] document image

| rank | relative_error | theory_error | storage_fraction |
|---|---|---|---|
| 1 | 0.325 | 0.325 | 0.0262 |
| 2 | 0.2739 | 0.2739 | 0.05241 |
| 4 | 0.2004 | 0.2004 | 0.1048 |
| 8 | 0.02295 | 0.02295 | 0.2096 |
| 16 | 0.0178 | 0.0178 | 0.4193 |
| 32 | 0.01035 | 0.01035 | 0.8385 |
| 64 | 2.48e-15 | 0 | 1.677 |

`theory_error` = sqrt(sum of discarded sigma^2)/||A|| (Eckart-Young). Plot: `svd_document_compression.png`

### 2. McCulloch-Pitts neurons

- AND: [0, 0]->0, [0, 1]->0, [1, 0]->0, [1, 1]->1
- OR: [0, 0]->0, [0, 1]->1, [1, 0]->1, [1, 1]->1
- NOT: [0]->1, [1]->0
- XOR: 325 (w1, w2, theta) grid configurations tried, 0 implement XOR.

### 3. MLP gradient check (backprop vs central differences, float64)

Network [4, 6, 5, 3], eps=1e-05

| loss | activation | l2 | max_relative_error | passed_1e-5 |
|---|---|---|---|---|
| ce | tanh | 0 | 1.50e-10 | True |
| ce | sigmoid | 0 | 2.14e-09 | True |
| ce | relu | 0 | 1.17e-10 | True |
| mse | tanh | 0 | 1.17e-10 | True |
| ce | tanh | 0.01 | 2.04e-10 | True |

### 4. Activation functions

MLP 2-8-2, Xavier, batch GD lr=0.5, 500 epochs, 2-moons (400 train/200 val)

| activation | final_train_loss | final_train_acc | final_val_acc | hidden_grad_norm_at_end |
|---|---|---|---|---|
| step | 0.4083 | 0.83 | 0.825 | 0 |
| sigmoid | 0.305 | 0.8725 | 0.815 | 0.001326 |
| tanh | 0.2731 | 0.8975 | 0.83 | 0.02546 |

XOR with a 2-4-2 MLP (batch GD lr 0.5, 2000 epochs):

| activation | final_loss | accuracy | epochs_to_loss_below_0.1 |
|---|---|---|---|
| sigmoid | 0.00707 | 1 | 655 |
| tanh | 0.001249 | 1 | 139 |

### 5. Optimisers

MLP 2-16-2 tanh, Xavier seed 0, lr=0.1, 100 epochs, 2-moons

| optimizer | updates | final_train_loss | final_val_acc | epochs_to_loss_below_0.3 | seconds |
|---|---|---|---|---|---|
| Batch GD | 100 | 0.3151 | 0.825 | - | 0.4191 |
| Mini-batch SGD (32) | 1300 | 0.2425 | 0.845 | 50 | 0.9178 |
| Stochastic GD (1) | 40000 | 0.1604 | 0.9 | 4 | 17.68 |
| Momentum 0.9 | 100 | 0.3034 | 0.82 | - | 0.4125 |
| Nesterov 0.9 | 100 | 0.3027 | 0.82 | - | 0.5144 |

### 6. Weight initialisation

MLP 2-32-32-32-32-2, batch GD lr=0.1, 300 epochs, 2-moons

| activation | init | initial_grad_norm_W1 | final_train_loss | final_val_acc |
|---|---|---|---|---|
| tanh | zeros | 0 | 0.6931 | 0.5 |
| tanh | small | 3.23e-06 | 0.6931 | 0.62 |
| tanh | xavier | 0.3368 | 0.3032 | 0.82 |
| tanh | he | 0.2858 | 0.1183 | 0.915 |
| relu | zeros | 0 | 0.6931 | 0.5 |
| relu | small | 6.61e-07 | 0.6931 | 0.81 |
| relu | xavier | 0.0911 | 0.1407 | 0.905 |
| relu | he | 0.3661 | 0.1141 | 0.91 |

### 7. Input standardisation

MLP 2-16-2 tanh, batch GD lr=0.1, 300 epochs; feature 2 = 100*x2+500

| standardize | final_train_loss | final_train_acc | final_val_acc |
|---|---|---|---|
| False | 0.6931 | 0.6275 | 0.605 |
| True | 0.2977 | 0.88 | 0.82 |

### 8. Regularisation (overfitting demo)

30 noisy training points (2-moons, noise 0.3), 500 validation points; MLP 2-64-64-2 tanh; Momentum lr=0.05 mu=0.9, full batch, 1000 epochs

| regularization | final_train_loss | final_val_loss | final_train_acc | final_val_acc | generalization_gap_acc | best_val_acc | best_epoch |
|---|---|---|---|---|---|---|---|
| none | 0.006501 | 1.196 | 1 | 0.884 | 0.116 | 0.886 | 659 |
| L2 1e-3 | 0.01471 | 0.8945 | 1 | 0.884 | 0.116 | 0.886 | 929 |
| L2 1e-2 | 0.1754 | 0.4395 | 0.9333 | 0.824 | 0.1093 | 0.838 | 27 |
| dropout 0.5 | 0.1739 | 0.4957 | 0.9333 | 0.824 | 0.1093 | 0.832 | 3 |

### 9. Data augmentation

30 noisy training points (2-moons, noise 0.3), 500 validation points; MLP 2-64-64-2 tanh; Momentum lr=0.05 mu=0.9, full batch, 1000 epochs; augmentation regenerated every epoch

| augmentation | final_train_loss | final_val_loss | final_train_acc | final_val_acc | generalization_gap_acc | best_val_acc | best_epoch |
|---|---|---|---|---|---|---|---|
| none | 0.006501 | 1.196 | 1 | 0.884 | 0.116 | 0.886 | 659 |
| gaussian jitter x5 (sigma=0.15) | 0.04513 | 0.4562 | 1 | 0.882 | 0.118 | 0.892 | 929 |

### 10. Hyperparameter grid (validation accuracy)

MLP 2-H-2 tanh, batch GD, 200 epochs; selected on validation, reported on held-out test

| lr \ hidden | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| 0.01 | 0.680 | 0.595 | 0.800 | 0.795 | 0.805 |
| 0.03 | 0.780 | 0.770 | 0.825 | 0.820 | 0.820 |
| 0.1 | 0.820 | 0.820 | 0.825 | 0.825 | 0.825 |
| 0.3 | 0.820 | 0.820 | 0.820 | 0.820 | 0.820 |
| 1.0 | 0.820 | 0.820 | 0.825 | 0.895 | 0.910 |

Best: lr=1.0, hidden=32, val acc 0.910, held-out test acc 0.955

### 11. Document-flavoured glyph classification

8x8 synthetic layout glyphs (text/table/figure), +-1 px shift, 12% pixel flips; 300 samples split 180/60/60; MLP 64-32-3 tanh, Momentum lr=0.05, batch 16, 60 epochs

- train acc 1, val acc 0.9167, test acc 0.95, parameters 2179
- test confusion matrix (rows = true ['text', 'table', 'figure']): [[19, 1, 1], [0, 23, 0], [1, 0, 15]]

### 12. Learning rules

- Oja's rule: |cos(w, PC1 from SVD)| = 0.9999, ||w|| = 1
- Plain Hebbian: ||w|| per epoch = [1.73, 442.75, 113686.22, 29183242.18, 7493055134.47] (unbounded growth), |cos with PC1| = 1
- Competitive learning (3 blobs): purity 0.9933, max prototype-to-centre distance 0.09397
- Perceptron (2 separable blobs): 3 epochs to zero errors, accuracy 1; on XOR still 4 errors in epoch 50
- Delta rule (LMS): MSE 0.252 -> 0.09055, accuracy 1

Hopfield network (25 neurons, patterns ['T', 'L', 'X']), 10 random corruptions per pattern:

| bits_flipped_of_25 | trials | exact_recall | energy_non_increasing |
|---|---|---|---|
| 2 | 30 | 30 | True |
| 4 | 30 | 30 | True |
| 6 | 30 | 29 | True |
| 8 | 30 | 21 | True |

Example recall energy: -5.76 -> -11.2 (stored pattern energies [-11.2, -11.2, -11.04])

RBM (25 visible / 12 hidden, CD-1, lr 0.1, 300 epochs, 120 noisy copies (5% flips) of T/L/X):

- reconstruction MSE of the clean glyphs: 0.2498 before training -> 8.91e-04 after
- training reconstruction MSE: epoch 1 0.2155 -> epoch 300 0.0418
- denoising 10% flipped glyphs: input MSE 0.02667 -> reconstruction MSE 0.0023; wrong pixels after thresholding: 0 / 75

### Timings (s)

| experiment | seconds |
|---|---|
| tensors_svd | 0.7406 |
| mp_neurons | 0.002515 |
| gradient_check | 0.07489 |
| activations | 7.184 |
| optimizers | 20.69 |
| initialization | 36.92 |
| normalization | 3.54 |
| regularization | 45.3 |
| augmentation | 30.46 |
| hyperparameters | 20.46 |
| doc_glyphs | 1.282 |
| learning_rules | 4.716 |


## 9. Discussion: generalisation, overfitting, failure cases, honesty notes

### 9.1 Classification
* **Full fine-tuning is what helps:** fine-tuned ResNet-18 beats the from-scratch SimpleCNN on the real test split (§2).
  ResNet-18 used as a *frozen* feature extractor is actually slightly *worse* than the small CNN trained from scratch, so
  frozen ImageNet features alone do not transfer well to document pages – the deeper layers must be adapted. GoogLeNet,
  fine-tuned the same way, comes close with half the parameters but slower inference here. Differences of 1–2 points are
  within run-to-run noise (§7b; the test split has 226 images, so 1 point ≈ 2 images).
* **Overfitting check:** the training curves (`outputs/classification/*_loss.png`) show training loss falling while
  validation loss flattens after a few epochs. The best epoch is picked on validation, so the test split is used once.
* **Generalisation failure found:** all models trained only on public data scored 30–50 % on our clean, digitally
  generated documents (out-of-distribution test, n = 10); fine-tuned ResNet-18 predicted almost everything as
  "Application Form". **Cause:** source bias – every receipt is a CORD photograph and most invoices come from one template
  generator, so a "clean white digital page" never appears for invoices/receipts in training. The per-source accuracy
  table (§2) shows how much of the real-test accuracy is tied to a single source.
* **Ablation – adding 20 synthetic training documents (×5):** on the real test split the effect is within seed noise
  (§7b shows mean ± std over seeds for both variants); on the synthetic test documents it fixes the failure, but those
  documents come from the same generator as the added training documents, so this is *in-generator* evidence only.
* **Deployment choice:** made by a rule fixed in advance that uses **validation data only** – the mean over seeds of
  real-validation accuracy and accuracy on a separately generated synthetic *validation* split
  (`experiments/select_classifier.py`, `outputs/classification/model_selection.json`, `models/classification/DEPLOYED.json`).
  The synthetic and real *test* splits were not used for the choice.
* **Robustness:** accuracy stays within a few points under blur, Gaussian noise, 5° rotation, JPEG quality 15 and low
  contrast (§2), so the augmentation choices (blur, rotation, contrast jitter) were sensible.
* **Typical errors:** the confusion matrix shows the errors are form ↔ invoice (both are scanned office paper from
  RVL-CDIP); receipts are almost never confused.

### 9.2 Layout detection
* Faster R-CNN reaches a moderate mAP on FUNSD (typical for this small, noisy dataset); matched boxes overlap ground truth
  well (mean IoU ≈ 0.8), so most errors are **missed or mislabelled boxes** rather than poor localisation.
* `header` has the lowest AP: it is the rarest class (381 training boxes) and looks like bold "other" text.
* question ↔ answer confusions appear in the matched-box confusion matrix: visually a key and a value are both short text
  fragments, and the distinction is semantic (which needs language features, e.g. LayoutLM – future work).
* Validation mAP plateaus after ~10 epochs while training loss keeps falling, which is the onset of overfitting on 129
  images; the checkpoint with the best validation mAP is kept.
* RetinaNet vs Faster R-CNN: see §3. **Read with care:** the RetinaNet run (planned 12 epochs,
  lr 0.005) was killed by a Windows out-of-memory error after epoch 7 (other applications held most of the system
  commit), so the best saved checkpoint (epoch 7) was evaluated with `--eval_only`. Its validation mAP was still rising
  (0.017 → 0.125 over 7 epochs), whereas Faster R-CNN had already reached 0.31 by epoch 3. A second, full 12-epoch run was
  attempted afterwards (§3 shows whichever run is reported, with its note). *Hypothesis (not tested):* the one-stage
  detector converges more slowly on 129 images because its dense focal-loss classification of tens of thousands of
  anchors gets no proposal filtering. The gap should not be read as RetinaNet's ceiling.

### 9.3 Segmentation
* The from-scratch U-Net clearly beats classical Otsu thresholding at separating text regions from background
  (foreground IoU, §4): thresholding marks every dark pixel (lines, stamps, noise) as text, while the U-Net learns
  region shape and context.
* Per-class IoU is much lower than foreground IoU: masks rasterised from boxes are coarse, and the 4-way semantic
  distinction is hard from pixels alone at 512×512.

### 9.4 Reading order
* On the held-out synthetic layouts (a mix of paragraphs, two-column blocks, sidebars, key–value rows and tables) the
  Transformer's exact sequence accuracy far exceeds the line heuristic, whose Kendall τ stays high but which interleaves
  columns (one wrong jump ruins the exact sequence). A per-layout-type breakdown was not measured.
* On real receipts both methods are near-perfect. This test is close to trivial (lines grouped by annotated row, ground
  truth = row order, which a y-sort nearly reproduces), so it only shows that synthetic training did not *break* the
  simple real case – it is not strong evidence of transfer to real multi-column documents.
* Limitation: synthetic geometry only, no text features; real multi-column documents with reading-order labels were not
  available for evaluation.

### 9.5 VAE
* The VAE learns a smooth latent space; the PCA/t-SNE plots show receipts (tall, narrow) separating from forms and invoices.
* **Augmentation experiment:** the augmenting VAE is a *separate* VAE trained only on the 10 % subset (so it has seen
  no image the small classifier could not see). See §6 for the measured effect over 3 seeds; in the first run (with a VAE
  trained on all training data) augmentation did not help either. 64×64 reconstructions are blurry and lose the fine text strokes that distinguish forms from invoices,
  so the generated samples add little information. This is reported rather than hidden.

### 9.6 End-to-end extraction
* **Honesty note – test-set tuning:** after the first end-to-end run, two extraction-rule bugs were found by inspecting
  errors on the evaluation documents and then fixed: (1) the amount regex missed space thousands separators
  ("48 801,10") and amounts where OCR read "£" as a letter; (2) invoice item rows starting with a row number ("1.") were
  discarded. Scores **before** the fixes (same documents): invoice Total Amount F1 0.423, invoice micro-F1 0.856,
  invoice line-item F1 0.000, CORD Total Amount F1 0.796, synthetic-receipt Total Amount F1 0.250. The tables in §7 are
  **after** the fixes and are therefore optimistic for these exact documents; a fresh, untouched test set would be
  needed for an unbiased estimate.
* **Unbiased check (§7c):** on 97 CORD validation receipts that were never inspected while writing the rules, Total Amount F1 is 0.848
  (0.874 on the test receipts), so the tuning did not inflate the receipt result much. Only 7 validation invoices survive
  de-duplication, so that sub-result (7/7 perfect) is anecdotal. The customer-name rule is now strict (whole-word match
  up to the address): invoice Customer Name F1 is 0.885 instead of the earlier 1.000.
* Line-item precision is lower than recall: summary rows (VAT breakdown, "Gross worth" lines) that contain amounts but no
  "total" keyword are counted as items. A layout-aware item region (the detector's table/answer regions) would fix this.
* CORD failures: totals printed without a "TOTAL" keyword, or OCR misreads in Indonesian thousands formats.
* The pipeline classifier identified the category correctly for every real evaluation document (§7).
* Runtime: 1.6 s per single-page document in the first evaluation and 4.4 s (test) / 3.2 s (validation) in the final one, when other applications were using most of the PC's memory and CPU; OCR on the CPU is the main cost; the models use < 1 GB
  of GPU memory at inference.

* **Test-split reuse:** besides final reporting, the test splits were also used for ablations, seed repeats and – for
  extraction – rule debugging. The deployment choice itself uses validation data only, and §7c reports extraction on
  validation documents that were never inspected.

### 9.7 Final document testing
All unsupported/corrupted/empty inputs return friendly errors (no crash). Clear, low-quality, rotated (deskewed),
multi-page and missing-field documents are processed; missing fields come back as "Not Found" (never invented). The
low-quality scan loses one field to OCR errors.

### 9.8 Deployment recommendation (go / no-go)
* **Go** for *assisted* data entry on a single workstation: local, fast (≈ 2–4 s/page on this laptop), every field editable before export,
  and confidence values plus "Not Found" make gaps visible.
* **No-go** for unattended automation (e.g. auto-paying invoices): extraction is rule-dependent, the classifier was
  trained on biased small data, and layout detection is FUNSD-specific. Next steps: more real invoices and receipts, a
  table class (DocLayNet subset), multimodal layout-language models, and logging user corrections for active learning.
