# How the DocuVision AI slides and demo video were made – and a reusable prompt for any topic

---

## Part A – How it was done in this project

### A1. The presentation (`DocuVision_AI_Presentation.pptx` / `.pdf`)
1. **Content came from real results, not typed by hand.** Every number on the slides is read from the result files
   (`outputs/**/*.json`) by a Python script: `scripts/build_presentation.py`.
2. **The script builds the slides with `python-pptx`**: 16:9 size (13.333 × 7.5 in), dark theme (background `#0B1220`,
   cards `#17243A`, accent `#3B82F6`, text `#F8FAFC` / `#94A3B8`), title + accent bar on each slide, tables for metrics,
   images for diagrams and charts, and a footer with name and ID.
3. **Diagrams** were drawn as PNG images with Matplotlib (`scripts/make_diagrams.py`) in the same colours, then inserted.
4. **Structure (8 slides, as the evaluation guidelines recommend 5–8):** title → problem, input/output, why deep learning →
   data, splits, leakage → architecture diagram → models, losses, training setup → results vs baselines →
   end-to-end results, robustness, failure analysis → limitations, honesty notes, next steps.
5. **Visual check:** PowerPoint (via its automation interface) exported every slide to PNG, and each image was inspected
   for overlapping or cut-off text. Problems were fixed in the script, and the deck was rebuilt and exported to PDF.

### A2. The demo video (`DocuVision_AI_demo.mp4`, ~4 min, 1440×900)
It is a **real screen recording of the running app** – nothing is mocked up. The script `scripts/record_demo.py`:
1. starts the Streamlit app in the background on a free port and waits until it answers;
2. opens the locally installed **Microsoft Edge** through **Playwright** (headless browser automation) with
   `record_video_dir=...`, so the browser viewport is recorded to a `.webm` file;
3. performs the demo like a user: Dashboard → Upload → selects a held-out test file → "Analyse document" → waits for
   the result → clicks every tab (Preprocessed, Detected Layout, Segmented Regions, Extracted Fields) → Extracted Data →
   second document (3-page PDF) → Export → Settings, pausing 2.5–3.5 s on each view;
4. injects a **caption banner** into the page with JavaScript at each step (e.g. "Processing: ResNet-18 → Faster R-CNN …");
5. takes a PNG screenshot at every step (`presentation/screenshots/`) – these are also usable on slides;
6. converts the `.webm` to **H.264 MP4** with ffmpeg (bundled by the `imageio-ffmpeg` package) and stops the server.
Tools needed: `pip install playwright imageio-ffmpeg`, then `python -m playwright install ffmpeg` (video encoder only;
it uses the Edge already installed).

---

## Part B – Reusable master prompt (copy everything inside the box into an AI coding assistant)

Replace every `<…>` placeholder. Delete the video option you don't need (4A = screen recording of software,
4B = narrated slide video for a theory / non-software topic).

```text
You are an expert researcher, presentation designer and Python automation engineer working on my Windows PC.
Build a complete, evaluation-ready presentation package on the topic below. Work step by step, verify every output
yourself, and do not stop until everything is finished. Ask me at most ONE question, only if essential info is missing.

=== 1. TOPIC AND CONTEXT ===
Topic: <topic, e.g. "Graph Neural Networks for fraud detection">
Audience: <e.g. university panel, Deep Learning course, Semester V>
Purpose: <e.g. 8-minute project demo + 4-minute viva>
Presenter: <name, ID/roll number>    Date: <date>
Slide count: <5–8>    Video length: <2–5 minutes>
Output folder: <e.g. E:\MyProject\presentation>
My material (read all of it first): <paths to my report/code/notes/PDFs/results, or "none – research it">

=== 2. STUDY / RESEARCH PHASE (do this before writing any slide) ===
1. Read all of my material. Summarise in a file STUDY_NOTES.md: problem, method, data, results, limitations.
2. If facts are missing, research reliable sources (textbooks, original papers, official docs). For each fact keep the
   source (author, year, title/URL) in STUDY_NOTES.md. Never invent citations, numbers or results.
3. Extract the key concepts a beginner and an examiner would need: definitions, the core maths (written simply, e.g.
   forward pass, loss, gradient, update rule), how it works step by step, strengths, weaknesses, real-world uses.
4. Write a GLOSSARY (20–40 terms, one line each) and 8–10 likely examiner questions WITH short honest answers in
   STUDY_NOTES.md (for my preparation, not for the slides).
5. If I gave you experiment results, use ONLY those numbers. If something was not measured, write "Not Measured".

=== 3. SLIDE DECK (PowerPoint .pptx + PDF) ===
Build the deck with a Python script (python-pptx) saved as build_presentation.py, so it can be regenerated.
- Size 16:9 (13.333 x 7.5 in). Theme: <dark: background #0B1220, cards #17243A, accent #3B82F6, text #F8FAFC,
  secondary text #94A3B8 | or my brand colours>. One font family, title 28–32 pt, body 14–16 pt, tables 10–12 pt.
- Every slide: clear title, a short accent bar, at most 5–6 bullets or one table/diagram + 2–3 bullets, footer with
  presenter name/ID. No paragraphs of text. No clip-art.
- Recommended structure (adapt to the topic):
  1. Title (topic, one-line tagline, name, ID, course, date)
  2. Problem / motivation – why it matters, input → output, objective
  3. Background / key concepts (with one simple diagram)
  4. Method / architecture (diagram drawn with matplotlib in the same colours, inserted as PNG)
  5. Data / setup (sources, size, splits, preprocessing) – or "How it works step by step" for theory topics
  6. Results (tables/charts from real numbers; compare against a baseline or alternative)
  7. Analysis: what works, failure cases, limitations, honesty notes
  8. Conclusion + future work (+ references in small text, or a references slide if allowed)
- Charts: create with matplotlib (same palette, readable labels, no 3-D), save PNG at 150 dpi, insert.
- Put the full talking points for each slide in the slide NOTES (speaker notes), 80–120 words per slide.
- VERIFY: open the deck with PowerPoint automation (Windows COM: PowerPoint.Application), export every slide to
  PNG, LOOK at each image, and fix any overlapping, cut-off or tiny text; rebuild until clean. Then export to PDF.

=== 4A. VIDEO OPTION – screen recording of my software/app (use if the topic has a running program) ===
Write record_demo.py that:
1. starts my app (<command, e.g. "streamlit run app.py --server.port 8517">) in the background and waits until the
   URL answers;
2. uses Playwright with my installed browser (channel="msedge" or "chrome", headless=True) and
   record_video_dir + record_video_size {width:1440, height:900};
3. performs this demo script like a real user, waiting for real results (never fake output):
   <step 1: open dashboard, pause 3 s> <step 2: upload sample file X> <step 3: click Analyse, wait for result> …;
4. shows a caption banner for each step by injecting a fixed-position div with JavaScript (blue background, white
   18 px text, bottom centre);
5. saves a screenshot per step to screenshots/;
6. converts the .webm to H.264 MP4 with ffmpeg from the imageio-ffmpeg package (-c:v libx264 -pix_fmt yuv420p -crf 23)
   and stops the app. Install: pip install playwright imageio-ffmpeg ; python -m playwright install ffmpeg.
If a step fails, save an ERROR screenshot, read the error shown in the app, fix the cause, and re-record.

=== 4B. VIDEO OPTION – narrated slide video (use for theory / non-software topics) ===
1. Use the speaker notes as the narration script (edit them to sound natural; ~130 words per minute).
2. Generate narration audio offline with Windows text-to-speech (pyttsx3 or System.Speech via PowerShell),
   one WAV per slide – or tell me if I should record my own voice instead.
3. Export each slide to a 1920x1080 PNG via PowerPoint automation.
4. Build the video with ffmpeg: each slide image shown for the length of its audio (+0.5 s), short crossfades,
   final MP4 H.264 + AAC. (Alternative: PowerPoint's own "Save as video" via COM: Presentation.CreateVideo.)
5. Add a title card and an end card with name and ID.

=== 5. QUALITY AND HONESTY RULES ===
- Every number on slides must trace to my results or a cited source; list the sources in STUDY_NOTES.md.
- Clearly label anything synthetic, simulated, estimated or not measured.
- Disclose AI assistance and any pretrained models/third-party material on the last slide or in notes.
- Do not copy text from sources; summarise in your own words.
- Check spelling, consistent units, consistent terminology across slides, notes and video captions.

=== 6. DELIVERABLES (all in the output folder) ===
STUDY_NOTES.md (+ .pdf) – summary, concepts, maths, glossary, Q&A, sources
<name>_Presentation.pptx and .pdf – verified slides with speaker notes
<name>_demo.mp4 – the video;  screenshots/ – step images
build_presentation.py, record_demo.py (or make_slide_video.py) – so everything can be regenerated
When finished, report: what was created (paths), what was verified (slide images inspected, video length/resolution
checked with ffmpeg), and anything that could not be done.
```

---

## Part C – Tips
* Generate slides from data with a script: when results change, rerun the script instead of editing slides by hand.
* Always render slides to images and look at them. Overlaps are the most common problem with generated decks.
* Keep a backup of the video for live demos; record it when the computer is not busy (close heavy apps first).
* For a live demo, rehearse with the exact sample file you'll use, and keep the slides' PDF version as a fallback.
