# DocuVision AI – User Guide

## 1. Start the application
1. Open the folder `DocuVisionAI`.
2. Double-click **`run.bat`** (or run `.\run.bat` in PowerShell).
3. A browser tab opens at **http://localhost:8501**. Keep the black console window open while you use the app;
   closing it stops the app.

You'll know it started when the console shows `You can now view your Streamlit app in your browser`.

## 2. Pages (left sidebar)

| Page | What you do there |
|---|---|
| **Dashboard** | Welcome screen, the "Upload Document" button and statistics for this session only (documents, pages, last category, average time). |
| **Upload Document** | Drag and drop **one** PDF, JPG, JPEG or PNG file (max 25 MB; multi-page PDFs are fine), then click **Analyse document**. A progress bar shows each stage. |
| **Document Analysis** | Two columns. **Left:** page selector and tabs: *Original*, *Preprocessed*, *Detected Layout* (coloured boxes: red = heading, blue = form key, green = form value, yellow = text region), *Segmented Regions* (U-Net mask overlay) and *Extracted Fields* (blue boxes around each value found). **Right:** predicted category with probabilities, a box to **correct the category**, editable fields and line items, **Save** / **Reset**, and export buttons. |
| **Extracted Data** | Full OCR text per page in reading order, an OCR table with confidence values, the final fields, and runtime/memory per stage. |
| **Export Reports** | Download the (corrected) information as **Excel (.xlsx)** or **PDF**. |
| **Settings** | Device (GPU/CPU), whether each model checkpoint is present, the layout-detection confidence threshold, **Clear session data**, and an About section. |

## 3. Correcting results
* **Wrong category?** Choose the right one in the category box. The document is processed again with the field set for
  that category.
* **Wrong or missing value?** Edit the text field. Missing values show as **"Not Found"**: the system never invents values.
* Click **Save** to keep your corrections (exports use the saved values). **Reset** restores the model's original output.

## 4. Privacy
* Documents are processed **locally**. Nothing is uploaded to a cloud service.
* The uploaded file is written to a temporary file only while it is analysed, then deleted. Leftover temporary files are
  also removed when the app closes.
* There is no login and no permanent history. Closing the browser tab or clicking *Clear session data* forgets everything.

## 5. Error messages you may see
| Message | Meaning / what to do |
|---|---|
| *Unsupported file format* | Only PDF, JPG, JPEG and PNG are accepted. Convert the file first. |
| *The file is empty or missing* / *could not be decoded* / *PDF appears to be corrupted* | The file is damaged. Re-scan or re-export it. |
| *Page N: no readable text detected* | The page is blank or too blurry. Try a sharper scan. |
| *… model not loaded* | A model checkpoint is missing from `models/`. Re-run the training script listed in the README. |

## 6. Tips for best results
* Scan at 150–300 DPI, upright, with good contrast. Small skews (≤ 15°) are corrected automatically.
* Receipts: photograph flat, with the whole receipt in the frame.
* Layout detection was trained on scanned forms (FUNSD), so boxes on receipts and invoices are less reliable than on forms.
