"""Minimal Markdown -> .docx converter (headings, paragraphs, bullets, tables, images, **bold**, `code`)
for the project reports. Run: venv\\Scripts\\python scripts\\md_to_docx.py documentation\\TECHNICAL_REPORT.md ...
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt


def add_runs(par, text):
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if part.startswith("**") and part.endswith("**"):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith("`") and part.endswith("`"):
            r = par.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9)
        elif part:
            par.add_run(part)


def convert(md_path: Path):
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"; doc.styles["Normal"].font.size = Pt(10.5)
    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-:|]+\|$", lines[i + 1]):
            rows = [ln]
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i]); i += 1
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
            n = max(len(r) for r in cells)
            t = doc.add_table(rows=len(cells), cols=n); t.style = "Light Grid Accent 1"
            for r, row in enumerate(cells):
                for c in range(min(n, len(row))):
                    p = t.cell(r, c).paragraphs[0]
                    add_runs(p, row[c])
                    for run in p.runs:
                        run.font.size = Pt(8.5)
            doc.add_paragraph(); continue
        m = re.match(r"^(#{1,4})\s+(.*)", ln)
        img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)", ln.strip())
        if m:
            doc.add_heading(m.group(2), level=min(len(m.group(1)), 3))
        elif img:
            path = (md_path.parent / img.group(2)).resolve()
            if path.exists():
                doc.add_picture(str(path), width=Inches(6.0))
                doc.add_paragraph(img.group(1))
        elif re.match(r"^\s*[\*\-]\s+", ln):
            add_runs(doc.add_paragraph(style="List Bullet"), re.sub(r"^\s*[\*\-]\s+", "", ln))
        elif ln.startswith("```"):
            i += 1
            block = []
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i]); i += 1
            r = doc.add_paragraph().add_run("\n".join(block)); r.font.name = "Consolas"; r.font.size = Pt(8.5)
        elif ln.strip() not in ("---", ""):
            add_runs(doc.add_paragraph(), ln.lstrip("> "))
        i += 1
    out = md_path.with_suffix(".docx")
    doc.save(out)
    print("saved", out)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        convert(Path(a))
