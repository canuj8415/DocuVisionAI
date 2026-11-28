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
