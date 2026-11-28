"""Injected CSS and small HTML snippets (palette from the master spec)."""
import html

BG, BG2, CARD, ACCENT, TEXT, MUTED = "#0B1220", "#111C2E", "#17243A", "#3B82F6", "#F8FAFC", "#94A3B8"

CSS = f"""
<style>
html, body, [class*="css"] {{ font-family: "Inter", "Segoe UI", system-ui, sans-serif; }}
.stApp {{ background: {BG}; color: {TEXT}; }}
section[data-testid="stSidebar"] {{ background: {BG2}; border-right: 1px solid #1E2D47; }}
.block-container {{ padding-top: 2rem; max-width: 1300px; }}
h1, h2, h3 {{ color: {TEXT}; letter-spacing: -0.01em; }}
.dv-muted {{ color: {MUTED}; }}
.dv-card {{ background: {CARD}; border: 1px solid #22324F; border-radius: 12px;
           padding: 1.1rem 1.25rem; margin-bottom: 1rem; }}
.dv-stat {{ background: {CARD}; border: 1px solid #22324F; border-radius: 12px; padding: 1rem 1.2rem; }}
.dv-stat .v {{ font-size: 1.6rem; font-weight: 700; color: {TEXT}; }}
.dv-stat .l {{ font-size: .85rem; color: {MUTED}; }}
.dv-logo {{ display: flex; align-items: center; gap: .6rem; margin: .2rem 0 1.2rem; }}
.dv-logo .name {{ font-size: 1.25rem; font-weight: 700; color: {TEXT}; }}
.dv-logo .tag {{ font-size: .75rem; color: {MUTED}; }}
.dv-bar {{ background: {BG2}; border-radius: 6px; height: 10px; overflow: hidden; margin: .2rem 0 .6rem; }}
.dv-bar > div {{ background: {ACCENT}; height: 100%; }}
.dv-badge {{ display: inline-block; background: {ACCENT}; color: white; border-radius: 999px;
            padding: .2rem .8rem; font-weight: 600; }}
.dv-legend span {{ display: inline-flex; align-items: center; margin-right: 1rem; color: {MUTED}; font-size: .85rem; }}
.dv-legend i {{ width: 12px; height: 12px; border-radius: 3px; margin-right: .35rem; display: inline-block; }}
.stButton > button, .stDownloadButton > button {{ border-radius: 8px; font-weight: 600;
            border: 1px solid {ACCENT}; transition: background .15s ease; }}
.stButton > button[kind="primary"], .stDownloadButton > button {{ background: {ACCENT}; color: white; }}
[data-testid="stFileUploaderDropzone"] {{ background: {CARD}; border: 1.5px dashed {ACCENT}; border-radius: 12px; }}
@media (max-width: 768px) {{ .block-container {{ padding: 1rem .8rem; }} .dv-stat .v {{ font-size: 1.3rem; }} }}
</style>
"""

LOGO = f"""
<div class="dv-logo">
  <svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">
    <rect x="5" y="3" width="20" height="26" rx="3" fill="none" stroke="{ACCENT}" stroke-width="2.2"/>
    <line x1="10" y1="10" x2="20" y2="10" stroke="{TEXT}" stroke-width="2"/>
    <line x1="10" y1="15" x2="20" y2="15" stroke="{MUTED}" stroke-width="2"/>
    <line x1="10" y1="20" x2="16" y2="20" stroke="{MUTED}" stroke-width="2"/>
    <circle cx="24" cy="24" r="5.5" fill="{BG2}" stroke="{ACCENT}" stroke-width="2.2"/>
    <line x1="28" y1="28" x2="31" y2="31" stroke="{ACCENT}" stroke-width="2.4" stroke-linecap="round"/>
  </svg>
  <div><div class="name">DocuVision AI</div><div class="tag">Making Documents Intelligent.</div></div>
</div>
"""


def stat(label, value):
    return f'<div class="dv-stat"><div class="v">{html.escape(str(value))}</div><div class="l">{html.escape(label)}</div></div>'


def prob_bar(label, p):
    return (f'<div style="display:flex;justify-content:space-between"><span>{html.escape(label)}</span>'
            f'<span class="dv-muted">{p * 100:.1f}%</span></div>'
            f'<div class="dv-bar"><div style="width:{p * 100:.1f}%"></div></div>')


def legend(display, colors):
    items = "".join(f'<span><i style="background:rgb{tuple(colors[k])}"></i>{html.escape(v)}</span>'
                    for k, v in display.items())
    return f'<div class="dv-legend">{items}</div>'
