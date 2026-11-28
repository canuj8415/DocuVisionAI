"""DocuVision AI - Streamlit web interface ("Making Documents Intelligent.").

Displays only real output of modules.pipeline.DocumentPipeline. Documents are processed from
temporary files that are deleted immediately; nothing is stored permanently.
"""
import html
import traceback

import pandas as pd
import streamlit as st

from config import settings
from ui import helpers, styles

try:
    from modules.pipeline import DocumentError
except Exception:  # pipeline not importable yet: errors surface through get_pipeline()
    class DocumentError(Exception):
        pass

PAGES = ["Dashboard", "Upload Document", "Document Analysis", "Extracted Data", "Export Reports", "Settings"]

st.set_page_config(page_title="DocuVision AI", layout="wide", initial_sidebar_state="expanded")
st.markdown(styles.CSS, unsafe_allow_html=True)

ss = st.session_state
for k, v in {"result": None, "file_bytes": None, "file_name": None, "fields": {}, "line_items": [],
             "edit_ver": 0, "stats": [], "det_thresh": float(settings.DET_SCORE_THRESH)}.items():
    ss.setdefault(k, v)


@st.cache_resource(show_spinner="Loading AI models (first run only)...")
def get_pipeline():
    from modules.pipeline import DocumentPipeline
    return DocumentPipeline(device="auto")


def goto(page):
    ss["_goto"] = page


def img(arr, caption=None):
    st.image(arr, caption=caption, width="stretch")


def set_result(res):
    for pg in res["pages"]:  # arrays the UI never displays: free memory
        for k in ("analysis", "binary", "seg_mask"):
            pg.pop(k, None)
    ss.result = res
    ss.fields = dict(res["fields"])
    ss.line_items = [dict(i) for i in res["items"]]
    ss.edit_ver += 1


def run_processing(data, name, category_override=None):
    """Run the real pipeline with a live progress bar; returns the result or None after showing an error."""
    bar = st.progress(0.0, text="Starting...")

    def progress(frac, msg):
        bar.progress(min(max(float(frac), 0.0), 1.0), text=str(msg))

    try:
        res = helpers.process_bytes(get_pipeline(), data, name, progress, category_override, ss.det_thresh)
    except DocumentError as exc:
        bar.empty()
        st.error(str(exc))
        return None
    except Exception:
        bar.empty()
        st.error("Sorry, something went wrong while analysing this document. "
                 "Please try another file or check that the AI models are installed (see Settings).")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())
        return None
    bar.progress(1.0, text="Processing complete")
    return res


def clear_document():
    for k in ("result", "file_bytes", "file_name"):
        ss[k] = None
    ss.fields, ss.line_items = {}, []
    ss.edit_ver += 1


# ---------- sidebar / routing ----------
if "_goto" in ss:
    ss.nav = ss.pop("_goto")
with st.sidebar:
    st.markdown(styles.LOGO, unsafe_allow_html=True)
    page = st.radio("Navigation", PAGES, key="nav", label_visibility="collapsed")
    st.markdown("---")
    if ss.result:
        st.caption(f"Current document: `{ss.result['filename']}`")
    st.caption("All processing runs locally. No login, no stored history.")


def need_result():
    if ss.result:
        return False
    st.info("No document analysed yet. Upload a document to get started.")
    st.button("Upload Document", type="primary", on_click=goto, args=("Upload Document",))
    return True


def export_buttons(key):
    record = helpers.build_record(ss.result, ss.fields, ss.line_items)
    stem = ss.result["filename"].rsplit(".", 1)[0]
    try:
        from modules.export.exporter import to_excel_bytes, to_pdf_bytes
        xlsx, pdf = to_excel_bytes(record), to_pdf_bytes(record)
    except Exception:
        st.error("Report export is currently unavailable.")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())
        return
    c1, c2 = st.columns(2)
    c1.download_button("Download Excel (.xlsx)", xlsx, f"{stem}_docuvision.xlsx", key=f"x_{key}",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       width="stretch")
    c2.download_button("Download PDF report", pdf, f"{stem}_docuvision.pdf", mime="application/pdf",
                       key=f"p_{key}", width="stretch")


# ---------- pages ----------
def page_dashboard():
    st.title("Welcome to DocuVision AI")
    st.markdown('<p class="dv-muted" style="font-size:1.1rem">Transform your documents into structured intelligence.</p>',
                unsafe_allow_html=True)
    st.button("Upload Document", type="primary", on_click=goto, args=("Upload Document",))
    st.subheader("This session")
    s = ss.stats
    avg = f"{sum(x['time'] for x in s) / len(s):.2f} s" if s else "-"
    cols = st.columns(4)
    for col, (label, val) in zip(cols, [("Documents processed", len(s)), ("Pages processed", sum(x["pages"] for x in s)),
                                        ("Last category", s[-1]["category"] if s else "-"),
                                        ("Average processing time", avg)]):
        col.markdown(styles.stat(label, val), unsafe_allow_html=True)
    st.caption("Statistics cover the current browser session only and are not saved.")


def page_upload():
    st.title("Upload Document")
    st.markdown(f'<div class="dv-card"><b>Supported formats:</b> PDF, PNG, JPG, JPEG &nbsp;|&nbsp; '
                f'<b>Maximum size:</b> {settings.MAX_UPLOAD_MB} MB &nbsp;|&nbsp; one file at a time<br>'
                f'<span class="dv-muted">Supported document types: {", ".join(settings.CATEGORIES)}. '
                f'Files are processed locally from a temporary copy that is deleted right after analysis.</span></div>',
                unsafe_allow_html=True)
    up = st.file_uploader("Drag and drop a document here", type=[e.lstrip(".") for e in settings.ALLOWED_EXT],
                          accept_multiple_files=False)
    if up is None:
        st.caption("Status: waiting for a file.")
        return
    data = up.getvalue()
    err = helpers.validate_upload(up.name, len(data))
    if err:
        st.error(err)
        return
    st.success(f"Uploaded **{up.name}** ({len(data) / 1024:.1f} KB). Ready to analyse.")
    if st.button("Analyse document", type="primary"):
        clear_document()
        res = run_processing(data, up.name)
        if res:
            ss.file_bytes, ss.file_name = data, up.name
            set_result(res)
            ss.stats.append({"pages": res["num_pages"], "category": res["category"],
                             "time": float(res["runtime"].get("total", 0.0))})
            goto("Document Analysis")
            st.rerun()


def on_category_change():
    ss["_override"] = ss[f"cat_{ss.edit_ver}"]


def page_analysis():
    st.title("Document Analysis")
    if need_result():
        return
    if "_override" in ss:  # manual category correction: re-run with override on a fresh temp copy
        new = ss.pop("_override")
        if new != ss.result["category"]:
            st.caption(f"Re-running extraction as **{new}**...")
            res = run_processing(ss.file_bytes, ss.file_name, category_override=new)
            if res:
                set_result(res)
                st.rerun()
            else:
                ss.edit_ver += 1  # reset the category selectbox to the category actually shown
    r = ss.result
    st.caption(f"{r['filename']} - {r['num_pages']} page(s) - processed in {r['runtime'].get('total', 0):.2f} s")
    if r.get("reading_order_method"):
        st.caption(f"Reading order method: {r['reading_order_method']}")
    for w in r.get("warnings", []):
        st.warning(w)

    left, right = st.columns([3, 2], gap="large")
    with left:
        n = r["num_pages"]
        idx = st.selectbox("Page", range(n), format_func=lambda i: f"Page {i + 1} of {n}") if n > 1 else 0
        p = r["pages"][idx]
        t = st.tabs(["Original", "Preprocessed", "Detected Layout", "Segmented Regions", "Extracted Fields"])
        with t[0]:
            img(p["original"])
        with t[1]:
            img(p["preprocessed"], f"Deskewed by {p.get('skew_angle', 0.0):.1f} degrees"
                if abs(p.get("skew_angle", 0.0)) >= 0.25 else "No skew correction needed")
        with t[2]:
            st.markdown(styles.legend(settings.LAYOUT_DISPLAY, settings.LAYOUT_COLORS), unsafe_allow_html=True)
            img(p["layout_vis"], f"{len(p['layout'])} regions detected")
        with t[3]:
            st.markdown(styles.legend(settings.LAYOUT_DISPLAY, settings.LAYOUT_COLORS), unsafe_allow_html=True)
            img(p["seg_vis"])
        with t[4]:
            img(p["fields_vis"])

    with right:
        st.subheader("Classification")
        bars = "".join(styles.prob_bar(c, float(r["category_probs"].get(c, 0.0))) for c in settings.CATEGORIES)
        pred = r["predicted_category"]
        overridden = pred is not None and r["category"] != pred
        pred_txt = f"{pred} ({r['category_confidence'] * 100:.1f}% confidence)" if pred else "unavailable"
        st.markdown(f'<div class="dv-card"><span class="dv-badge">{r["category"]}</span>'
                    f'<p class="dv-muted" style="margin:.6rem 0">Model prediction: {pred_txt}'
                    f'{" - corrected manually" if overridden else ""}</p>{bars}</div>', unsafe_allow_html=True)
        st.selectbox("Correct the category if needed", settings.CATEGORIES,
                     index=settings.CATEGORIES.index(r["category"]), key=f"cat_{ss.edit_ver}",
                     on_change=on_category_change)

        st.subheader("Extracted information")
        src = r.get("field_sources", {})
        fdf = pd.DataFrame([{"Field": k, "Value": v,
                             "Source": (f"{src[k].get('method') or ''}, page {src[k]['page'] + 1}"
                                        if (src.get(k) or {}).get("page") is not None else "")}
                            for k, v in ss.fields.items()])
        fed = st.data_editor(fdf, key=f"fields_{ss.edit_ver}", hide_index=True, width="stretch",
                             disabled=["Field", "Source"])
        ied = None
        if r["category"] in ("Invoice", "Receipt"):
            st.markdown("**Line items**")
            idf = pd.DataFrame(ss.line_items, columns=["description", "quantity", "price"])
            ied = st.data_editor(idf, key=f"items_{ss.edit_ver}", num_rows="dynamic", hide_index=True,
                                 width="stretch", column_config={"description": "Description",
                                                                 "quantity": "Quantity", "price": "Price"})
        c1, c2 = st.columns(2)
        if c1.button("Save corrections", type="primary", width="stretch"):
            ss.fields = {row["Field"]: str(row["Value"] or "") for row in fed.to_dict("records")}
            if ied is not None:
                ss.line_items = helpers.items_from_df(ied)
            st.success("Corrections saved. Exports will use these values.")
        if c2.button("Reset to model output", width="stretch"):
            set_result(r)
            st.rerun()

        st.subheader("Export")
        pending = {row["Field"]: str(row["Value"] or "") for row in fed.to_dict("records")}
        pending_items = helpers.items_from_df(ied) if ied is not None else ss.line_items
        if pending != ss.fields or pending_items != ss.line_items:
            st.warning("You have unsaved corrections. Click 'Save corrections' first - exports use saved values.")
        export_buttons("analysis")


def page_extracted():
    st.title("Extracted Data")
    if need_result():
        return
    r = ss.result
    n = r["num_pages"]
    idx = st.selectbox("Page", range(n), format_func=lambda i: f"Page {i + 1} of {n}", key="ed_page") if n > 1 else 0
    p = r["pages"][idx]
    st.subheader("Extracted text (reading order)")
    st.text_area("Page text", p.get("text", ""), height=220, disabled=True, label_visibility="collapsed")
    st.subheader("OCR results")
    ocr = pd.DataFrame([{"Order": (o.get("order") or 0) + 1, "Text": o.get("text"), "Confidence": round(float(o.get("conf") or 0), 3),
                         "Box": ", ".join(str(int(b)) for b in o.get("bbox", []))} for o in p.get("ocr", [])])
    if ocr.empty:
        st.caption("No text detected on this page.")
    else:
        st.dataframe(ocr, hide_index=True, width="stretch")

    st.subheader("Final extracted information")
    st.caption("Includes your saved corrections.")
    st.dataframe(pd.DataFrame(list(ss.fields.items()), columns=["Field", "Value"]), hide_index=True,
                 width="stretch")
    if ss.line_items:
        st.dataframe(pd.DataFrame(ss.line_items).rename(columns=str.title), hide_index=True, width="stretch")

    st.subheader("Performance")
    rt = r.get("runtime", {})
    c1, c2 = st.columns([3, 2])
    stages = {k: v for k, v in rt.items() if k != "total"}
    if stages:
        c1.bar_chart(pd.Series(stages, name="seconds"), color=styles.ACCENT)
    c2.dataframe(pd.DataFrame([{"Stage": k, "Seconds": round(float(v), 3)} for k, v in rt.items()]),
                 hide_index=True, width="stretch")
    mem = r.get("memory", {})
    m1, m2 = st.columns(2)
    m1.metric("Process memory (RSS)", f"{mem['rss_mb']:.0f} MB" if mem.get("rss_mb") is not None else "-")
    m2.metric("GPU peak memory", f"{mem['gpu_peak_mb']:.0f} MB" if mem.get("gpu_peak_mb") is not None else "Not used")


def page_export():
    st.title("Export Reports")
    if need_result():
        return
    r = ss.result
    st.markdown(f'<div class="dv-card"><b>{html.escape(r["filename"])}</b> - {r["category"]} - {r["num_pages"]} page(s)<br>'
                f'<span class="dv-muted">Reports contain the extracted information including your saved corrections.'
                f'</span></div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(list(ss.fields.items()), columns=["Field", "Value"]), hide_index=True,
                 width="stretch")
    if ss.line_items:
        st.dataframe(pd.DataFrame(ss.line_items).rename(columns=str.title), hide_index=True, width="stretch")
    export_buttons("export")


def page_settings():
    st.title("Settings")
    st.subheader("System")
    st.markdown(f'<div class="dv-card"><b>Compute device:</b> {helpers.device_info()}</div>', unsafe_allow_html=True)
    st.markdown("**Model checkpoints**")
    st.dataframe(pd.DataFrame(helpers.checkpoint_status()), hide_index=True, width="stretch")
    st.subheader("Detection")
    ss.det_thresh = st.slider("Layout detection score threshold", 0.05, 0.95, ss.det_thresh, 0.05,
                              help="Minimum confidence for a detected layout region. Applies to the next analysis or category re-run.")
    st.subheader("Session")
    def _clear_all():
        clear_document()
        ss.stats = []
        ss["_cleared"] = True
    st.button("Clear session data", on_click=_clear_all)
    if ss.pop("_cleared", False):
        st.success("Session data cleared.")
    st.subheader("About")
    st.markdown(ABOUT)


ABOUT = f"""
**DocuVision AI** - Making Documents Intelligent. A university Deep Learning project by Anuj Chouhan ().

- All processing happens locally on this computer; documents are never uploaded to external services.
- No login and no history: uploaded files exist only as temporary copies during analysis and are deleted
  immediately afterwards. Session data disappears when the browser tab is closed.
- Supported document types: {", ".join(settings.CATEGORIES)}.

**Models** (as described in the project's model code)
- Document classification: ResNet-18 pretrained on ImageNet, fine-tuned on the project's document classes (transfer learning).
- Layout detection: Faster R-CNN starting from COCO-pretrained weights, class head replaced and fine-tuned on FUNSD region classes.
- Region segmentation: U-Net implemented and trained from scratch.
- OCR: PaddleOCR (pretrained text detection + recognition), run locally.
- Reading order: Transformer encoder trained in this project; falls back to a line-sorting heuristic if its checkpoint is missing.
- Information extraction: rules + regular expressions + pretrained Transformer NER ({settings.NER_MODEL}, not fine-tuned here).
- Convolutional VAE: used only for training-data augmentation, not for analysing your documents.

If a checkpoint is missing, that stage is skipped and a warning is shown; the app never shows placeholder predictions.
"""

{"Dashboard": page_dashboard, "Upload Document": page_upload, "Document Analysis": page_analysis,
 "Extracted Data": page_extracted, "Export Reports": page_export, "Settings": page_settings}[page]()
