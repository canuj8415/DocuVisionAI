"""Export a (user-corrected) extraction record to Excel or PDF bytes.

record = {"filename", "category", "fields": {...}, "items": [...], "num_pages", "generated_at"}
"""
import io
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from config.settings import FIELDS, NOT_FOUND

TITLE = "DocuVision AI – Extraction Report"
TAGLINE = "Making Documents Intelligent."
FOOTER = "Generated locally by DocuVision AI. Values may include user corrections."
HEADER_HEX = "17243A"



def _safe(v):
    """Store text starting with = + - @ as a literal string so Excel never executes it as a formula
    (OCR text or user input like '=HYPERLINK(...)' would otherwise run - CSV/formula injection)."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@") and not v[1:2].isdigit():
        return "'" + v
    return v

def _val(v):
    s = "" if v is None else str(v).strip()
    return s or NOT_FOUND


def _fields(record):
    """Expected fields for the category first (so missing ones show 'Not Found'), then any extras."""
    fields = record.get("fields") or {}
    keys = list(FIELDS.get(record.get("category"), []))
    keys += [k for k in fields if k not in keys]
    return [(k, _val(fields.get(k))) for k in keys]


def _items(record):
    return [(str(i.get("description", "") or ""), str(i.get("quantity", "") or ""), str(i.get("price", "") or ""))
            for i in (record.get("items") or [])]


def _meta(record):
    gen = record.get("generated_at") or datetime.now()
    if isinstance(gen, datetime):
        gen = gen.strftime("%Y-%m-%d %H:%M:%S")
    return [("File name", _val(record.get("filename"))), ("Category", _val(record.get("category"))),
            ("Pages", _val(record.get("num_pages"))), ("Generated", str(gen))]


# ----------------------------------------------------------------------------- Excel
def to_excel_bytes(record: dict) -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    thin = Side(style="thin", color="B0B7C3")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    hfill, hfont = PatternFill("solid", fgColor=HEADER_HEX), Font(bold=True, color="FFFFFF")
    wrap = Alignment(wrap_text=True, vertical="top")

    def table(sheet, start_row, header, rows):
        for c, h in enumerate(header, 1):
            cell = sheet.cell(start_row, c, h)
            cell.fill, cell.font, cell.border = hfill, hfont, border
        for r, row in enumerate(rows, start_row + 1):
            for c, v in enumerate(row, 1):
                cell = sheet.cell(r, c, _safe(v))
                cell.border, cell.alignment = border, wrap

    ws["A1"] = TITLE
    ws["A1"].font = Font(bold=True, size=14, color=HEADER_HEX)
    ws["A2"] = TAGLINE
    ws["A2"].font = Font(italic=True, color="666666")
    for r, (k, v) in enumerate(_meta(record), 4):
        ws.cell(r, 1, k).font = Font(bold=True)
        ws.cell(r, 2, _safe(v))
    table(ws, 9, ["Field", "Value"], _fields(record))
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 60

    items = _items(record)
    if items:
        wi = wb.create_sheet("Items")
        table(wi, 1, ["Description", "Quantity", "Price"], items)
        for col, w in zip("ABC", (50, 12, 16)):
            wi.column_dimensions[col].width = w

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ----------------------------------------------------------------------------- PDF
def _pdf_fonts():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    reg, bold = Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")
    try:
        if "DVArial" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("DVArial", str(reg)))
            pdfmetrics.registerFont(TTFont("DVArial-Bold", str(bold if bold.exists() else reg)))
        return "DVArial", "DVArial-Bold"
    except Exception:  # no TTF available (non-Windows): built-in fonts, latin-1 only
        return "Helvetica", "Helvetica-Bold"


def to_pdf_bytes(record: dict) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    reg, bold = _pdf_fonts()
    navy = colors.HexColor("#" + HEADER_HEX)
    body = ParagraphStyle("body", fontName=reg, fontSize=9.5, leading=12)
    head = ParagraphStyle("head", parent=body, fontName=bold, textColor=colors.white)
    h2 = ParagraphStyle("h2", fontName=bold, fontSize=13, leading=16, textColor=navy, spaceBefore=10, spaceAfter=6)
    P = lambda s, st=body: Paragraph(escape(str(s)), st)  # noqa: E731

    def table(header, rows, widths):
        t = Table([[P(h, head) for h in header]] + [[P(c) for c in row] for row in rows],
                  colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), navy),
                               ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B0B7C3")),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F4F8")]),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return t

    W = A4[0] - 36 * mm
    story = [P(TITLE, ParagraphStyle("t", fontName=bold, fontSize=18, leading=22, textColor=navy)),
             P(TAGLINE, ParagraphStyle("tag", fontName=reg, fontSize=10, textColor=colors.grey)),
             Spacer(1, 10), P("Document", h2), table(["Property", "Value"], _meta(record), [W * 0.3, W * 0.7]),
             P("Extracted Fields", h2), table(["Field", "Value"], _fields(record), [W * 0.3, W * 0.7])]
    items = _items(record)
    story.append(P("Line Items", h2))
    story.append(table(["Description", "Quantity", "Price"], items, [W * 0.6, W * 0.15, W * 0.25]) if items
                 else P("No line items."))
    story += [Spacer(1, 18), P(FOOTER, ParagraphStyle("f", fontName=reg, fontSize=8, textColor=colors.grey))]

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                      bottomMargin=16 * mm, title=TITLE, author="DocuVision AI").build(story)
    return buf.getvalue()
