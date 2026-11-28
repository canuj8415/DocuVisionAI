"""Record a real screen video of the running DocuVision AI app (no mock-ups).

Starts Streamlit, drives it with Playwright using the locally installed Microsoft Edge,
uploads held-out documents, walks through every page, records the browser viewport, and
converts the recording to MP4 with ffmpeg (imageio-ffmpeg).
Usage: venv\\Scripts\\python scripts\\record_demo.py
Output: presentation/DocuVision_AI_demo.mp4 (+ screenshots in presentation/screenshots/)
"""
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import imageio_ffmpeg  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

PORT = 8517
OUT = ROOT / "presentation"
SHOTS = OUT / "screenshots"
VID_TMP = OUT / "_video_tmp"
DOCS = [ROOT / "data" / "synthetic" / "test" / "invoice_06.png",
        ROOT / "data" / "synthetic" / "edge_cases" / "multipage.pdf"]


def caption(page, text):
    page.evaluate("""t => { let d = document.getElementById('dv-cap');
        if (!d) { d = document.createElement('div'); d.id = 'dv-cap';
          d.style.cssText = 'position:fixed;bottom:18px;left:50%;transform:translateX(-50%);z-index:99999;' +
            'background:rgba(59,130,246,.95);color:#fff;padding:10px 22px;border-radius:10px;font:600 18px Segoe UI;';
          document.body.appendChild(d); }
        d.textContent = t; }""", text)


def nav(page, name):
    page.locator("section[data-testid='stSidebar']").get_by_text(name, exact=True).click()
    page.wait_for_timeout(2500)


def shot(page, name):
    page.screenshot(path=str(SHOTS / f"{name}.png"))


def main():
    SHOTS.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(VID_TMP, ignore_errors=True)
    server = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
                               "--server.port", str(PORT), "--browser.gatherUsageStats", "false"], cwd=ROOT,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://localhost:{PORT}", timeout=2); break
            except Exception:
                time.sleep(1)
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, record_video_dir=str(VID_TMP),
                                      record_video_size={"width": 1440, "height": 900})
            page = ctx.new_page()
            page.goto(f"http://localhost:{PORT}", wait_until="networkidle")
            page.get_by_text("Welcome to DocuVision AI").wait_for(timeout=180000)
            caption(page, "DocuVision AI – local document intelligence (Dashboard)"); page.wait_for_timeout(3500); shot(page, "01_dashboard")
            for k, doc in enumerate(DOCS):
                nav(page, "Upload Document")
                caption(page, f"Upload: {doc.name} (held-out test document)")
                page.locator("input[type='file']").set_input_files(str(doc))
                page.get_by_role("button", name="Analyse document").wait_for(timeout=60000)
                page.wait_for_timeout(1500); shot(page, f"0{2 + 5 * k}_upload")
                page.get_by_role("button", name="Analyse document").click()
                caption(page, "Processing: preprocessing → ResNet-18 → Faster R-CNN → U-Net → PaddleOCR → Transformer → extraction")
                page.get_by_text("Document Analysis").first.wait_for(timeout=60000)
                try:
                    page.locator("[data-testid='stTab']").first.wait_for(timeout=300000)
                except Exception:
                    shot(page, f"ERROR_doc{k}")
                    raise
                page.wait_for_timeout(2500)
                caption(page, "Classification result with probabilities and editable fields"); shot(page, f"0{3 + 5 * k}_analysis")
                page.wait_for_timeout(2500)
                for tab in ["Preprocessed", "Detected Layout", "Segmented Regions", "Extracted Fields"]:
                    page.get_by_role("tab", name=tab).click()
                    caption(page, f"{tab}")
                    page.wait_for_timeout(3000)
                    if k == 0:
                        shot(page, f"04_{tab.replace(' ', '_').lower()}")
                nav(page, "Extracted Data")
                caption(page, "Extracted text in reading order, OCR confidences, runtime per stage")
                page.mouse.wheel(0, 600); page.wait_for_timeout(3000); shot(page, f"0{5 + 5 * k}_extracted")
                page.mouse.wheel(0, 1600); page.wait_for_timeout(2500)
            nav(page, "Export Reports")
            caption(page, "Export the corrected information to Excel or PDF"); page.wait_for_timeout(3500); shot(page, "11_export")
            nav(page, "Settings")
            caption(page, "Settings: device, model checkpoints, detection threshold"); page.wait_for_timeout(3500); shot(page, "12_settings")
            nav(page, "Dashboard")
            caption(page, "Session statistics (not stored permanently)"); page.wait_for_timeout(3000)
            ctx.close(); browser.close()
        webm = next(VID_TMP.glob("*.webm"))
        mp4 = OUT / "DocuVision_AI_demo.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(webm), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "23", str(mp4)], check=True, capture_output=True)
        shutil.rmtree(VID_TMP, ignore_errors=True)
        print("saved", mp4, round(mp4.stat().st_size / 1e6, 1), "MB")
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
