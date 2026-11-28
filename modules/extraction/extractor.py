"""Intelligent information extraction = rules + regular expressions + a pretrained
Transformer NER model (dslim/bert-base-NER, BERT fine-tuned on CoNLL-2003: PER/ORG/LOC/MISC).

Strategy per field (first that succeeds wins, and the method is recorded):
  1. label rule  : find a key such as "Invoice No:" / "Bill To" and take the value on the
                   same row (after the label) or on the next row;
  2. regex       : pattern-typed values (email, phone, date, money, invoice number);
  3. NER         : person / organisation / location entities from the Transformer.
Values are ONLY ever copied from OCR text; if nothing matches the field is "Not Found".
"""
from __future__ import annotations

import re

import numpy as np

from config.settings import FIELDS, NOT_FOUND

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s\-.]?)?(?:\(\d{2,5}\)[\s\-.]?)?\d{2,5}[\s\-.]?\d{2,5}[\s\-.]?\d{2,6}")
MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
DATE_RE = re.compile(
    r"\b(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}|"
    r"\d{1,2}\s+" + MONTHS + r",?\s+\d{2,4}|" + MONTHS + r"\s+\d{1,2},?\s+\d{2,4})\b", re.I)
# Amounts: "1,234.50", "1.234,50", "48 801,10" (space thousands only when decimals follow), "17.05", "45000".
# Lookbehinds: never start inside a number ("47.20" must not yield "20") or a date ("12/03").
MONEY_RE = re.compile(r"(?<![\d/])(?<!\d[.,])[\$€£₹]?\s?(?:\d{1,3}(?: \d{3})+[.,]\d{2}|\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d+[.,]\d{2}|(?<![A-Za-z])\d+)(?![\w/\"'%]|[.,]\d)")
INVNO_RE = re.compile(r"invoice\s*(?:no\.?|nr\.?|number|num\.?|#|id)?\s*[:#.\-]?\s*([A-Z0-9][A-Z0-9\-/]{2,})", re.I)

LABELS = {
    "Name": r"(?:full\s*name|applicant(?:'s)?\s*name|name\s*of\s*applicant|candidate\s*name|^name)",
    "Email": r"(?:e-?mail(?:\s*address|\s*id)?)",
    "Phone Number": r"(?:phone(?:\s*number|\s*no\.?)?|mobile(?:\s*no\.?|\s*number)?|tel(?:ephone)?\.?|contact\s*(?:no\.?|number))",
    "Address": r"(?:(?:residential|postal|permanent|mailing|home)?\s*address)",
    "Customer Name": r"(?:bill(?:ed)?\s*to|sold\s*to|customer(?:\s*name)?|client(?:\s*name)?|ship\s*to)",
    "Date": r"(?:invoice\s*date|date\s*of\s*issue|issue\s*date|date)",
}
TOTAL_KEYS = re.compile(r"(grand\s*total|total\s*due|amount\s*due|balance\s*due|total\s*amount|\btotal\b)", re.I)
NOT_TOTAL = re.compile(r"(sub\s*-?\s*total|total\s*(qty|quantity|items?|item\s*count|discount|tax|vat))", re.I)
NOT_ITEM = re.compile(r"\b(?:total|sub-?\s*total|tax|vat|gst|cash|change|balance|discount|payment|card|invoice|date|"
                      r"phone|tel|due|amount|receipt|qty|quantity|description|price|bill\s*to|gross|net\s*worth)\b"
                      r"|thank|www|@", re.I)


def group_rows(lines: list[dict]) -> list[dict]:
    """Merge OCR boxes on the same visual row (vertical-centre overlap) into row records."""
    rows = []
    for ln in sorted(lines, key=lambda d: (d.get("page", 0), (d["bbox"][1] + d["bbox"][3]) / 2)):
        cy = (ln["bbox"][1] + ln["bbox"][3]) / 2
        if rows and rows[-1]["page"] == ln.get("page", 0) and rows[-1]["y0"] <= cy <= rows[-1]["y1"]:
            rows[-1]["parts"].append(ln)
        else:
            rows.append({"page": ln.get("page", 0), "y0": ln["bbox"][1], "y1": ln["bbox"][3], "parts": [ln]})
    for r in rows:
        r["parts"].sort(key=lambda d: d["bbox"][0])
        r["text"] = " ".join(p["text"] for p in r["parts"])
        b = np.array([p["bbox"] for p in r["parts"]])
        r["bbox"] = [float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max())]
    return rows


class FieldExtractor:
    def __init__(self, use_ner: bool = True, device: int = -1):
        self.ner = None
        self.ner_error = None
        if use_ner:
            try:
                from transformers import pipeline
                from config.settings import NER_MODEL
                self.ner = pipeline("ner", model=NER_MODEL, aggregation_strategy="simple", device=device)
            except Exception as e:  # offline without cached weights -> rules/regex only
                self.ner_error = str(e)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _src(row, method):
        return {"page": row["page"], "bbox": row["bbox"], "method": method}

    @staticmethod
    def _below(rows, i, part):
        """First OCR box in the next rows that horizontally overlaps `part` (column-aware)."""
        x0, x1 = part["bbox"][0], part["bbox"][2]
        h = part["bbox"][3] - part["bbox"][1]
        for r in rows[i + 1:i + 4]:
            if r["page"] != rows[i]["page"] or r["bbox"][1] - part["bbox"][3] > 3 * max(h, 1):
                break
            for p in r["parts"]:
                if p["bbox"][0] < x1 + 40 and p["bbox"][2] > x0:
                    return p, r
        return None, None

    def _label_value(self, rows, field, validator=None):
        """Key-value rule. The label is searched inside individual OCR boxes so that two
        side-by-side blocks (e.g. 'Seller:' | 'Client:') are not mixed. The value is the
        text after the label, else the box to its right (if it is not another label),
        else the box directly below it."""
        pat = re.compile(r"(?<![A-Za-z])(?:" + LABELS[field] + r")(?![A-Za-z])\s*[:\-#.]*\s*(.*)$", re.I)
        for i, r in enumerate(rows):
            for part in r["parts"]:
                m = pat.search(part["text"])
                if not m:
                    continue
                val, src = m.group(1).strip(" :-"), {**r, "bbox": part["bbox"]}
                if not val:
                    right = [p for p in r["parts"] if p["bbox"][0] >= part["bbox"][2] - 2]
                    lab_h = part["bbox"][3] - part["bbox"][1]
                    near = right and right[0]["bbox"][0] - part["bbox"][2] <= max(150, 5 * lab_h)
                    is_label = right and (right[0]["text"].rstrip().endswith((":", "#"))
                                          or any(re.search(p_ + r"\s*[:#]?\s*$", right[0]["text"], re.I) for p_ in LABELS.values()))
                    if near and not is_label:
                        val, src = right[0]["text"].strip(" :-"), {**r, "bbox": right[0]["bbox"]}
                    else:
                        p, rr = self._below(rows, i, part)
                        if p is not None:
                            val, src = p["text"].strip(" :-"), {**rr, "bbox": p["bbox"]}
                if val and (validator is None or validator(val)):
                    return val, self._src(src, "rule")
        return None, None

    def _entities(self, text):
        if self.ner is None or not text.strip():
            return []
        try:
            return self.ner(text[:2000])
        except Exception:
            return []

    @staticmethod
    def _first_regex(rows, regex, prefer=None):
        cands = []
        for r in rows:
            for m in regex.finditer(r["text"]):
                score = 1 if prefer and re.search(prefer, r["text"], re.I) else 0
                cands.append((score, m.group(0).strip(), r))
        if not cands:
            return None, None
        cands.sort(key=lambda c: -c[0])
        return cands[0][1], cands[0][2]

    # ------------------------------------------------------------------ fields
    def _email(self, rows):
        v, r = self._first_regex(rows, EMAIL_RE)
        return (v, self._src(r, "regex")) if v else (None, None)

    def _phone(self, rows):
        v, s = self._label_value(rows, "Phone Number", lambda t: PHONE_RE.search(t) is not None)
        if v:
            return PHONE_RE.search(v).group(0).strip(), s
        for r in rows:
            for m in PHONE_RE.finditer(r["text"]):
                digits = re.sub(r"\D", "", m.group(0))
                if 8 <= len(digits) <= 15 and not DATE_RE.search(m.group(0)):
                    return m.group(0).strip(), self._src(r, "regex")
        return None, None

    def _date(self, rows):
        for r in rows:  # prefer a date on a row that mentions "date"
            if re.search(r"\bdate\b", r["text"], re.I) and DATE_RE.search(r["text"]):
                return DATE_RE.search(r["text"]).group(0), self._src(r, "regex")
        v, r = self._first_regex(rows, DATE_RE)
        return (v, self._src(r, "regex")) if v else (None, None)

    def _total(self, rows):
        best = None
        for i, r in enumerate(rows):
            if TOTAL_KEYS.search(r["text"]) and not NOT_TOTAL.search(r["text"]):
                after = r["text"][TOTAL_KEYS.search(r["text"]).end():]
                nums = MONEY_RE.findall(after)
                src = r
                if not nums and i + 1 < len(rows):
                    nums, src = MONEY_RE.findall(rows[i + 1]["text"]), rows[i + 1]
                nums = [n.strip() for n in nums if re.search(r"\d", n)]
                if nums:
                    t_ = r["text"]
                    strong = (2 if re.search(r"grand|total\s*(due|amount)|amount\s*due", t_, re.I)
                              else 0 if re.search(r"balance", t_, re.I) else 1)
                    cand = (strong, i, nums[-1], src)
                    if best is None or cand[:2] > best[:2]:
                        best = cand
        return (best[2], self._src(best[3], "rule")) if best else (None, None)

    def _invoice_no(self, rows):
        for r in rows:
            m = INVNO_RE.search(r["text"])
            if m and re.search(r"\d", m.group(1)):
                return m.group(1), self._src(r, "regex")
        for i, r in enumerate(rows):  # label alone on its row, number on the next
            if re.fullmatch(r"\s*invoice\s*(no\.?|number|#)\s*[:#]?\s*", r["text"], re.I) and i + 1 < len(rows):
                tok = rows[i + 1]["text"].split()
                if tok and re.search(r"\d", tok[0]):
                    return tok[0], self._src(rows[i + 1], "rule")
        return None, None

    def _ner_first(self, rows, groups, skip=()):
        for r in rows:
            for e in self._entities(r["text"]):
                val = r["text"][e["start"]:e["end"]].strip()  # copy the span from the OCR text, not the tokenizer's rebuild
                if e["entity_group"] in groups and len(val) > 2 and val not in skip and "#" not in e["word"]:
                    return val, self._src(r, "ner")
        return None, None

    def _shop_name(self, rows):
        for r in rows[:6]:
            t = r["text"].strip()
            letters = sum(c.isalpha() for c in t)
            if letters >= 3 and not DATE_RE.search(t) and not re.search(r"receipt|invoice|tel|phone|www|\d{4,}", t, re.I):
                return t, self._src(r, "rule")
        return self._ner_first(rows[:10], {"ORG"})

    def _items(self, rows):
        items = []
        for r in rows:
            t = re.sub(r"^\s*\d{1,3}[.)]\s+(?=\S)", "", r["text"])  # drop a leading row number "1." / "2)"
            if NOT_ITEM.search(t):
                continue
            nums = list(MONEY_RE.finditer(t))
            if not nums or sum(c.isalpha() for c in t) < 2:
                continue
            price = nums[-1].group(0).strip()
            qty = ""
            m = re.match(r"^\s*(\d{1,3})\s*(?:x|pcs|@)?\s+(?=[A-Za-z])", t, re.I)
            if m:
                rest = [n for n in nums if n.start() >= m.end()]
                desc = t[m.end():rest[0].start()] if rest else t[m.end():]
                qty = m.group(1)
            else:
                desc = t[:nums[0].start()]
                mid = [n.group(0).strip() for n in nums[:-1]]
                mq = re.search(r"(\d{1,3})\s*[xX]\s*$", desc)
                if mq:
                    qty, desc = mq.group(1), desc[:mq.start()]
                elif mid and re.fullmatch(r"\d{1,3}(?:[.,]0{1,2})?", mid[0]):
                    qty = mid[0]
            desc = desc.strip(" :-x@")
            if sum(c.isalpha() for c in desc) >= 2:
                items.append({"description": desc, "quantity": qty, "price": price})
        return items

    # ------------------------------------------------------------------ main
    def extract(self, lines: list[dict], category: str) -> dict:
        rows = group_rows(lines)
        fields, sources = {}, {}

        def put(name, res):
            v, s = res
            fields[name] = v if v else NOT_FOUND
            sources[name] = s if v else {"page": None, "bbox": None, "method": None}

        if category == "Application Form":
            name = self._label_value(rows, "Name", lambda t: sum(c.isalpha() for c in t) >= 3 and "@" not in t)
            put("Name", name if name[0] else self._ner_first(rows, {"PER"}))
            put("Email", self._email(rows))
            put("Phone Number", self._phone(rows))
            addr = self._label_value(rows, "Address", lambda t: len(t) >= 5 and "@" not in t)
            put("Address", addr if addr[0] else self._ner_first(rows, {"LOC"}))
            items = []
        elif category == "Invoice":
            put("Invoice Number", self._invoice_no(rows))
            cust = self._label_value(rows, "Customer Name", lambda t: sum(c.isalpha() for c in t) >= 3)
            put("Customer Name", cust if cust[0] else self._ner_first(rows[3:], {"PER", "ORG"}))
            put("Date", self._date(rows))
            put("Total Amount", self._total(rows))
            items = self._items(rows)
        else:  # Receipt
            put("Shop Name", self._shop_name(rows))
            put("Date", self._date(rows))
            put("Total Amount", self._total(rows))
            items = self._items(rows)
        assert set(fields) == set(FIELDS[category])
        return {"fields": fields, "sources": sources, "items": items,
                "ner_available": self.ner is not None}
