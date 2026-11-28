# DocuVision AI – Explained in Plain Language

*A guide for presenting and defending the project, written for someone new to deep learning.
All numbers are measured results from `documentation/EXPERIMENT_REPORT.md`.*

---

## 1. The project in one paragraph
Offices receive piles of **application forms, invoices and receipts** as scans, photos or PDFs, and someone has to type
names, totals and dates into a computer by hand. **DocuVision AI is a "digital office assistant" that reads these
documents for you.** You drop in a file; it works out what kind of document it is, finds the important regions on the
page, reads the text, puts the text in the right reading order and fills in a neat table (name, e-mail, invoice number,
total…). You check the table, correct anything that's wrong and download it as Excel or PDF. Everything runs on your own
laptop, so private documents never leave the computer.

![How it works](diagrams/how_it_works_simple.png)

---

## 2. The journey of one document – 8 stations
Think of a factory assembly line: each station does one job and passes its result to the next.

| # | Station | What happens (plain words) | Technology | Did we train it? |
|---|---|---|---|---|
| 1 | **Open** | A PDF is turned into one picture per page. Broken or wrong files get a friendly error. | PyMuPDF, OpenCV | – (no AI) |
| 2 | **Clean** | Like ironing and brightening a crumpled sheet: resize, grey-scale, remove speckles, boost faded ink, straighten tilted pages. | OpenCV | – (no AI) |
| 3 | **Recognise the type** | Decides *form*, *invoice* or *receipt*, with a confidence for each. | **ResNet-18** (CNN) | ✔ fine-tuned |
| 4 | **Find the parts** | Draws boxes around headings, form labels ("Name:"), form values ("Riya") and other text. | **Faster R-CNN** | ✔ fine-tuned |
| 5 | **Colour the pixels** | Paints every pixel by its role – a colouring book instead of boxes. | **U-Net** | ✔ built & trained from scratch |
| 6 | **Read the text** | Turns the letters in the picture into real text. | **PaddleOCR** | ✘ used as is (pretrained) |
| 7 | **Put text in order** | Decides which line comes first (important for two-column pages). | **Transformer** | ✔ built & trained from scratch |
| 8 | **Fill the form** | Finds the values for each field: label rules ("Total: …"), text patterns (e-mails, dates, money) and a language model for names. | rules + regex + **BERT NER** | ✘ BERT used as is |

Finally the **dashboard** shows every step and lets you correct and export the results.

---

## 3. Each AI model explained simply

### 3.1 ResNet-18 – the "what is it?" expert (classification)
* **What a CNN does:** a convolutional neural network slides thousands of tiny pattern detectors (*filters*) over the
  image. The first layers notice simple things (edges, lines), the middle layers notice shapes (text blocks, table
  grids), and the last layer makes the decision. A tall narrow strip with a price column looks like a receipt; a grid of
  "label: blank" pairs looks like a form.
* **"Residual" (the Res in ResNet):** every block adds its input back to its output (*y = F(x) + x*). This shortcut lets
  the learning signal reach the early layers, so deep networks train well instead of getting stuck.
* **Transfer learning:** ResNet-18 had already learned to "see" from 1.2 million everyday photos (ImageNet). We replaced
  its final layer with 3 outputs and **fine-tuned** it on 441 document images. It's like a trained photographer learning
  a new topic quickly instead of starting from zero.
* **Result:** about 94–95 % correct on unseen test images (4 repeated trainings: 94.8 ± 0.8 % for the deployed version,
  93.7 ± 1.2 % without our synthetic documents). A simple network trained from scratch only reached 88.9 %, and a
  *frozen* ResNet only 87.6 % – so it is the fine-tuning that helps.

### 3.2 Faster R-CNN – the "where is it?" expert (object detection)
* The same family of models self-driving cars use to find pedestrians. Three steps:
  1. **Backbone (ResNet-50 + FPN):** turns the page into feature maps at several zoom levels (big headings and tiny labels).
  2. **Region Proposal Network:** suggests "something interesting might be here" boxes, starting from template boxes called *anchors*.
  3. **Head:** looks closely at each suggestion, says *what* it is (heading / label / value / other) and fine-tunes the box edges.
* **Trained on** FUNSD: 199 real scanned forms where people drew the boxes by hand.
* **Result:** mAP 0.32 (mAP@0.5 = 0.55). When it finds a region, its box overlaps the true box by about 81 %.
  We also tried **RetinaNet** (a one-step detector) for comparison; it learned more slowly.

### 3.3 U-Net – the "colouring" expert (semantic segmentation) – *our own build*
* Shaped like the letter **U**: the left side shrinks the image to understand *what* is there; the right side grows it
  back to say exactly *where*. **Skip connections** copy fine details across the U so thin text edges aren't lost.
* **Result:** separates text from background with 0.757 overlap (IoU), against 0.516 for a classic non-AI method (Otsu
  thresholding). So deep learning clearly beats the traditional approach here.

### 3.4 PaddleOCR – the "reader"
* A ready-made OCR engine: one network finds text lines, another reads the characters. It runs on the CPU in about
  1 second per page. If it can't read something, the system says so rather than guessing.

### 3.5 The reading-order Transformer – the "which comes first?" expert – *our own build*
* **Problem:** OCR returns a pile of text boxes. On a two-column page, a simple "top-to-bottom, left-to-right" rule mixes
  the columns together.
* **Transformer** = the building block behind ChatGPT. Its key idea is **self-attention**: every box looks at every other
  box and asks "who is related to me?", so it can work out "I'm in the right column, so I come after the left column".
* Each box is described by 10 numbers (position and size). The model gives each box a score; reading order = sorted scores.
* **Trained on** 20,000 computer-generated page layouts (clearly labelled synthetic).
* **Result:** whole-page order exactly right 71 % of the time, against 3.8 % for the simple rule. On real receipts both
  are about 97 % (receipts are a single column, so they're easy).

### 3.6 BERT NER – the "name spotter"
* A pretrained language model that recognises person, company and place names in text. It's used only as a backup
  when the simple label rules don't find a name.

### 3.7 VAE – the "imagination" model (data augmentation)
* Squeezes each document picture into just **16 numbers** (the *latent space*) and rebuilds the picture from them.
  Nudging those numbers creates *new, fake* document pictures, which are always stamped **SYNTHETIC**.
* Plots of the 16-number space show forms, invoices and receipts forming separate clusters, so the model learned
  meaningful structure.
* **Honest result:** adding the fake pictures did **not** improve accuracy (76.0 % → 74.8 %). Reporting a failed idea is part of good science.

### 3.8 The "fundamentals" module – the maths behind it all, written by hand
Using only NumPy (no deep-learning library), the project re-implements from scratch: single neurons
(McCulloch-Pitts, sigmoid), a full multi-layer network with **backpropagation**, the optimisers (gradient descent, SGD,
Momentum, Nesterov), experiments on activation functions, initialisation, normalisation, regularisation and overfitting,
and classic learning rules (Hebbian, Oja, competitive learning, Hopfield networks, Boltzmann machines). A small **Java**
version of the network is also included.

---

## 4. How a neural network learns (the core idea)
![Training loop](diagrams/training_loop.png)

1. **Guess** – the network looks at a training image and predicts (e.g. "70 % invoice").
2. **Measure the error** – a *loss function* gives a number for how wrong it was (e.g. cross-entropy).
3. **Blame** – *backpropagation* uses the chain rule from calculus to work out how much each weight contributed to the error.
4. **Adjust** – the *optimiser* nudges every weight a tiny step in the direction that reduces the error
   (*w ← w − learning-rate × gradient*).
5. Repeat for every batch. **One pass over all training images = one epoch.**
6. Keep a **validation set** (images never trained on) to choose the best epoch, and a **test set** used only once at the
   end for honest scores.

**Overfitting** = memorising the training images instead of learning general rules (like a student who memorises past
papers). You can spot it when training error keeps falling but validation error stops improving. That's why we don't
train "1000 times": the scores stop improving after about 10–30 epochs, and more training makes the model worse on new documents.
Instead, we **repeated training with several random seeds** to show the results are stable and not luck
(experiment report §7b).

---

## 5. The data
| Data | What it is | Used for |
|---|---|---|
| FUNSD | 199 scanned forms with hand-drawn boxes | layout boxes, U-Net, "form" class |
| CORD-v2 | photos of real receipts | "receipt" class, testing receipt totals |
| katanaml invoices | 501 invoices | "invoice" class, testing invoice fields |
| RVL-CDIP subset | real scanned forms and invoices | more variety |
| Our synthetic documents | 30 generated documents + 9 tricky edge cases | testing on clean digital documents and error handling |

The data is split into **train / validation / test**. **459 near-duplicate images were removed** so that no test image
has a twin in training (otherwise the test would be like an exam with leaked questions).

---

## 6. Weaknesses – say them before the examiner does
* **Small data and "source bias":** all receipts come from one dataset, so the classifier partly learned that dataset's
  *style*. We discovered this (it got only 3 of 10 clean digital documents right) and fixed it by adding synthetic training
  examples. On the real test set the fix makes no meaningful difference (within random run-to-run noise).
* **Hardest case:** invoices that come from the RVL-CDIP scans are only about 70 % correct, while receipts (99–100 %) and
  the template invoices (100 %) are easy – evidence that the model partly recognises a dataset's *style*.
* **Extraction rules** were improved after looking at mistakes on the test documents, so those scores are a bit optimistic (we report the before and after numbers).
* **RetinaNet**'s first training run was interrupted by lack of memory.
* **Layout classes** come from FUNSD (heading / label / value / other); there's no "table" class.
* **Language:** the course compendium asks for C/C++/Java; the project uses Python (a Java baseline is included).

---

## 7. Glossary
| Term | Meaning in one line |
|---|---|
| **Neural network** | A big adjustable maths function made of layers of "neurons" that learns from examples. |
| **Neuron** | Computes a weighted sum of its inputs and passes it through an activation function. |
| **Weight / parameter** | A number inside the network that is learned during training. |
| **Hyperparameter** | A setting *we* choose (learning rate, epochs, batch size) – not learned. |
| **Activation function** | Adds non-linearity (sigmoid, tanh, ReLU); without it the network could only draw straight lines. |
| **Loss function** | Measures how wrong the prediction is (cross-entropy for classes, Dice for masks). |
| **Gradient** | Direction and size of the change that would increase the loss; we step the opposite way. |
| **Backpropagation** | The chain rule applied backwards through the layers to get every weight's gradient. |
| **Optimiser** | The rule for updating weights (SGD, Momentum, Nesterov, Adam/AdamW). |
| **Learning rate (η)** | How big each update step is. |
| **Epoch** | One full pass over the training data. |
| **Batch** | A small group of images processed together before one update. |
| **Overfitting** | Memorising training data; good training score, poor score on new data. |
| **Regularisation** | Techniques that fight overfitting (weight decay/L2, dropout, augmentation). |
| **Data augmentation** | Making extra training examples by slightly changing images (blur, rotate, contrast). |
| **Train / validation / test split** | Learn on train, choose settings on validation, report once on test. |
| **Data leakage** | Test information sneaking into training – it makes scores falsely high. |
| **CNN (convolution)** | Slides small filters over an image to detect patterns. |
| **Transfer learning / fine-tuning** | Start from a model pre-trained on a big dataset and adapt it to our task. |
| **ResNet / residual connection** | A CNN whose blocks add their input to their output (y = F(x) + x). |
| **GoogLeNet** | A CNN with "Inception" blocks (parallel filters of different sizes); a comparison model. |
| **Object detection** | Finding *where* objects are (boxes) and *what* they are. |
| **Anchor** | A template box the detector starts from and adjusts. |
| **R-CNN / Faster R-CNN** | Two-stage detector: propose regions, then classify and refine them. |
| **RetinaNet / focal loss** | One-stage detector; focal loss down-weights the many easy background boxes. |
| **Semantic segmentation** | A label for every pixel. |
| **U-Net / skip connection** | U-shaped segmentation network; skips copy fine detail from encoder to decoder. |
| **OCR** | Optical Character Recognition – turning pixels into text. |
| **Transformer / self-attention** | Each element looks at all the others to decide what matters; used for reading order. |
| **NER** | Named-Entity Recognition – finding names of people, companies and places in text. |
| **BERT** | A pretrained Transformer language model. |
| **VAE / latent space** | Compresses data to a few numbers (latent space) and can generate new samples. |
| **KL divergence** | Measures how far the VAE's latent distribution is from a standard normal; part of the VAE loss. |
| **Regex** | A text pattern, e.g. for e-mail addresses or dates. |
| **Accuracy** | Fraction of correct predictions. |
| **Precision / recall** | Of what I predicted, how much was right / of what exists, how much I found. |
| **F1 score** | Harmonic mean of precision and recall (one balanced number). |
| **Macro-F1** | F1 averaged equally over classes (so small classes count as much as big ones). |
| **Confusion matrix** | A table of true vs predicted classes that shows which classes get confused. |
| **IoU** | Intersection over Union – how much two boxes or masks overlap (1 = perfect). |
| **mAP** | Mean Average Precision – the standard detection score over classes and IoU thresholds. |
| **Kendall τ** | How similar two orderings are (1 = identical, −1 = reversed). |
| **Baseline** | A simple method to compare against, to prove the deep model is worth it. |
| **Seed** | The starting value for randomness; different seeds show how much results vary by chance. |
| **Synthetic data** | Computer-generated data; always labelled, never claimed as real-world performance. |
| **GPU / CUDA** | Graphics card and its programming platform; makes training much faster. |

---

## 8. A suggested 8-minute presentation
| Time | What to show | What to say |
|---|---|---|
| 0:00–0:45 | Title + problem slide | Manual data entry is slow; goal: read forms, invoices and receipts automatically and locally. |
| 0:45–1:45 | Architecture diagram | The 8 stations; which models are pretrained and which we built or trained. |
| 1:45–4:45 | **Live demo** (`run.bat` → upload `data\synthetic\test\invoice_06.png`) | Walk through the tabs: preprocessed → layout boxes → segmentation → fields; correct a value and export to Excel. |
| 4:45–6:45 | Results slide | Transfer learning beats the scratch CNN; U-Net beats thresholding; Transformer beats the simple rule on columns; field F1. |
| 6:45–8:00 | Limitations slide | Source bias and its fix, the negative VAE result, test-set tuning disclosure, Python vs C/C++/Java. |

**Backup:** if the live demo fails, play `presentation\DocuVision_AI_demo.mp4`.
