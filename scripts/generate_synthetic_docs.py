"""Generate synthetic sample documents (Application Form / Invoice / Receipt) for DocuVision AI.

All people, companies, addresses, e-mails and phone numbers are fictitious (example.* domains,
555-01xx phone numbers). Every image carries a small "SYNTHETIC" corner tag.

Usage:  venv\\Scripts\\python scripts\\generate_synthetic_docs.py
Outputs data/synthetic/{train,test,edge_cases}/ + ground_truth.json per folder.
"""
import io
import json
import random
import shutil
import sys
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import DATA, FIELDS, SEED  # noqa: E402

OUT = DATA / "synthetic"
FONT_DIR = Path("C:/Windows/Fonts")
FAMILIES = [("arial", "arialbd"), ("times", "timesbd"), ("verdana", "verdanab"),
            ("georgia", "georgiab"), ("calibri", "calibrib")]
MONO = [("cour", "courbd"), ("consola", "consolab")]
HAND = ["segoesc", "segoepr", "ariali", "timesi"]  # "filled-in" value fonts
PALETTE = [(23, 36, 58), (30, 90, 160), (150, 30, 40), (20, 110, 80), (90, 60, 140), (60, 60, 60)]
INK = (25, 25, 30)
A4 = (1240, 1754)  # A4 at 150 DPI

FIRST = ["Aarav", "Mira", "Jonas", "Elena", "Tomas", "Priya", "Liam", "Sofia", "Kenji", "Amara",
         "Rohan", "Clara", "Mateo", "Isla", "Nikhil", "Freya", "Omar", "Hana", "Victor", "Zara"]
LAST = ["Testwood", "Samplefield", "Mockridge", "Placeton", "Demoford", "Fictor", "Examplar",
        "Dummington", "Notreal", "Templeby", "Stubbins", "Fakhouri", "Pseudova", "Invento"]
STREETS = ["Maple Grove Lane", "Elm Test Street", "Sample Avenue", "Placeholder Road", "Mockingbird Way",
           "Fiction Boulevard", "Lantern Court", "Imaginary Drive", "Harbor View Rd", "Quill Street"]
CITIES = ["Northfield, Westshire", "Lakeview, Eastmoor", "Fairhaven, Southdale", "Brookton, Midland",
          "Riverbend, Highcrest", "Oakhollow, Greenvale"]
COMPANIES = ["Nimbus Example Ltd", "Bluequill Demo Supplies", "Orbitron Sample Co.", "Fictiva Solutions",
             "Lumen & Oak Trading", "Placeholder Systems Inc.", "Acmefake Industrial", "Vertex Mockworks",
             "Silverleaf Test Partners", "Hexagon Imaginary GmbH"]
SHOPS = ["CORNER BEAN CAFE", "FRESHMART (DEMO)", "Sunny Side Bakery", "QUICKSTOP SAMPLE", "Green Leaf Grocers",
         "The Fictional Deli", "PAGE & QUILL BOOKS", "Metro Mock Pharmacy", "Pixel Hardware Store",
         "Noodle Example House"]
INV_ITEMS = ["Website maintenance (monthly)", "Consulting services", "A4 printer paper (box)", "Wireless mouse",
             "Office chair - ergonomic", "Cloud hosting plan", "Graphic design hours", "USB-C cable 2m",
             "Annual software licence", "Installation & setup", "LED desk lamp", "Data backup service",
             "Training workshop (half day)", "Network switch 8-port"]
RCPT_ITEMS = ["Cappuccino", "Croissant", "Milk 1L", "Bread loaf", "Bananas", "Orange juice", "Notebook",
              "Pen set", "Paracetamol", "Screws pack", "Green tea", "Bagel", "Eggs (12)", "Chocolate bar",
              "Water 500ml", "Ramen bowl", "Spring rolls", "Batteries AA"]
FORM_TITLES = ["Membership Application Form", "Scholarship Application", "Job Application Form",
               "Library Card Application", "Volunteer Registration Form", "Course Enrolment Application",
               "Housing Application Form", "Club Registration Form"]
ORGS = ["Riverbend Community Centre", "Fictional University of Examples", "Placeton Public Library",
        "Mockridge Sports Club", "Northfield Volunteer Network", "Sample City Council"]
APP_LABELS = {
    "Name": ["Full Name:", "Name:", "Applicant Name:", "Name of Applicant:"],
    "Email": ["Email:", "E-mail Address:", "Email ID:", "Contact Email:"],
    "Phone Number": ["Phone:", "Mobile No.:", "Phone Number:", "Contact No.:", "Telephone:"],
    "Address": ["Address:", "Residential Address:", "Postal Address:", "Home Address:"],
}
EXTRA_FIELDS = [("Date of Birth:", lambda r: f"{r.randint(1, 28):02d}/{r.randint(1, 12):02d}/{r.randint(1975, 2006)}"),
                ("Nationality:", lambda r: r.choice(["Examplian", "Fictonian", "Mockish"])),
                ("Occupation:", lambda r: r.choice(["Student", "Engineer", "Teacher", "Designer", "Nurse"])),
                ("Gender:", lambda r: r.choice(["Female", "Male", "Prefer not to say"]))]
DATE_FMTS = ["%d/%m/%Y", "%Y-%m-%d", "%d %b %Y", "%B %d, %Y"]
INV_NO_LABELS = ["Invoice No:", "Invoice #", "Invoice Number:", "Inv. No.:"]
BILL_LABELS = ["Bill To:", "Billed To:", "Customer:", "Invoice To:"]
TOTAL_LABELS = ["Total", "TOTAL", "Total Due", "Grand Total", "Amount Due"]
CURRENCIES = ["$", "€", "£", "Rs. ", ""]


@lru_cache(maxsize=None)
def font(name, size):
    for cand in (FONT_DIR / f"{name}.ttf", FONT_DIR / "arial.ttf"):
        if cand.exists():
            return ImageFont.truetype(str(cand), size)
    return ImageFont.load_default(size)


def existing(names):
    found = [n for n in names if (FONT_DIR / f"{n}.ttf").exists()]
    return found or [names[0]]


def person(r):
    first, last = r.choice(FIRST), r.choice(LAST)
    return {"name": f"{first} {last}",
            "email": f"{first.lower()}.{last.lower()}{r.randint(1, 99)}@{r.choice(['example.com', 'example.org', 'example.net'])}",
            "phone": r.choice(["(555) 01{0}-{1:04d}", "+1 555-01{0}-{1:04d}", "555.01{0}.{1:04d}"]).format(
                r.randint(0, 9), r.randint(0, 9999)),
            "address": f"{r.randint(1, 250)} {r.choice(STREETS)}, {r.choice(CITIES)} {r.randint(10000, 99999)}"}


def a_date(r):
    return datetime(2024, 1, 1) + timedelta(days=r.randint(0, 700))


def money(v, cur):
    return f"{cur}{v:,.2f}"


def tag(img):
    """Tiny unobtrusive SYNTHETIC tag in the bottom-right corner."""
    d = ImageDraw.Draw(img)
    d.text((img.width - 8, img.height - 6), "SYNTHETIC", font=font("arial", 11), fill=(170, 170, 170), anchor="rd")
    return img


def logo(d, x, y, s, color, r, text=""):
    kind = r.choice(["circle", "square", "triangle", "diamond"])
    if kind == "circle":
        d.ellipse([x, y, x + s, y + s], fill=color)
    elif kind == "square":
        d.rounded_rectangle([x, y, x + s, y + s], radius=s // 6, fill=color)
    elif kind == "triangle":
        d.polygon([(x + s / 2, y), (x + s, y + s), (x, y + s)], fill=color)
    else:
        d.polygon([(x + s / 2, y), (x + s, y + s / 2), (x + s / 2, y + s), (x, y + s / 2)], fill=color)
    if text:
        d.text((x + s / 2, y + s * 0.6 if kind == "triangle" else y + s / 2), text,
               font=font("arialbd", s // 3), fill="white", anchor="mm")


def paper(size, r):
    return Image.new("RGB", size, tuple(255 - r.randint(0, 6) for _ in range(3)))


# ----------------------------------------------------------------------------- application form
def make_form(r, missing=()):
    img = paper(A4, r)
    d = ImageDraw.Draw(img)
    reg, bold = r.choice([f for f in FAMILIES if (FONT_DIR / f"{f[0]}.ttf").exists()] or FAMILIES)
    hand = r.choice(existing(HAND))
    color = r.choice(PALETTE)
    W, M = A4[0], r.randint(90, 130)
    p = person(r)
    values = {"Name": p["name"], "Email": p["email"], "Phone Number": p["phone"], "Address": p["address"]}
    for k in missing:
        values[k] = ""
    org, title = r.choice(ORGS), r.choice(FORM_TITLES)

    # header
    y = 80
    if r.random() < 0.5:
        d.rectangle([0, 0, W, 170], fill=color)
        d.text((W // 2, 70), org.upper(), font=font(bold, 26), fill="white", anchor="mm")
        d.text((W // 2, 125), title, font=font(bold, 44), fill="white", anchor="mm")
        y = 230
    else:
        logo(d, M, y, 90, color, r, "".join(w[0] for w in org.split()[:2]))
        d.text((M + 115, y + 10), org, font=font(bold, 28), fill=color)
        d.text((M + 115, y + 52), title, font=font(bold, 40), fill=INK)
        y += 140
        d.line([M, y, W - M, y], fill=color, width=4)
        y += 40
    d.text((M, y), f"Ref. No: APP-{r.randint(1000, 9999)}   |   Please complete in BLOCK LETTERS where possible.",
           font=font(reg, 20), fill=(90, 90, 90))
    y += 55
    d.text((M, y), "Section A - Personal Details", font=font(bold, 28), fill=color)
    y += 55

    rows = [(r.choice(APP_LABELS[k]), values[k], True) for k in FIELDS["Application Form"]]
    rows += [(lab, fn(r), False) for lab, fn in r.sample(EXTRA_FIELDS, r.randint(1, 3))]
    head = rows[:4]
    r.shuffle(head)  # vary field order a little
    rows = head + rows[4:]
    style = r.choice(["inline", "boxed", "table"])
    lf, vf = font(reg, 26), font(hand, 28)
    label_w = max(d.textlength(l, font=lf) for l, _, _ in rows) + 25
    for lab, val, _ in rows:
        if style == "inline":
            d.text((M, y), lab, font=lf, fill=INK)
            d.line([M + label_w, y + 34, W - M, y + 34], fill=(120, 120, 120), width=2)
            d.text((M + label_w + 10, y - 2), val, font=vf, fill=(20, 40, 120))
            y += 72
        elif style == "boxed":
            d.text((M, y), lab, font=font(bold, 22), fill=INK)
            d.rectangle([M, y + 32, W - M, y + 88], outline=(110, 110, 110), width=2)
            d.text((M + 14, y + 44), val, font=vf, fill=(20, 40, 120))
            y += 110
        else:
            d.rectangle([M, y, M + label_w + 10, y + 60], fill=(235, 238, 244), outline=(140, 140, 140), width=2)
            d.rectangle([M + label_w + 10, y, W - M, y + 60], outline=(140, 140, 140), width=2)
            d.text((M + 12, y + 16), lab, font=lf, fill=INK)
            d.text((M + label_w + 25, y + 14), val, font=vf, fill=(20, 40, 120))
            y += 60
    y += 50

    d.text((M, y), "Section B - Preferences", font=font(bold, 28), fill=color)
    y += 55
    opts = r.choice([["Full-time", "Part-time", "Weekends only"], ["Email updates", "SMS alerts", "Post"],
                     ["Beginner", "Intermediate", "Advanced"], ["Morning", "Afternoon", "Evening"]])
    x = M
    for o in opts:
        d.rectangle([x, y, x + 28, y + 28], outline=INK, width=2)
        if r.random() < 0.5:
            d.line([x + 5, y + 14, x + 12, y + 23, x + 24, y + 4], fill=(20, 40, 120), width=4)
        d.text((x + 40, y + 1), o, font=font(reg, 24), fill=INK)
        x += 60 + int(d.textlength(o, font=font(reg, 24))) + 50
    y += 80

    d.text((M, y), "Declaration", font=font(bold, 26), fill=INK)
    y += 45
    decl = ("I confirm that the information given in this form is true and complete to the best of my "
            "knowledge. I understand that providing false information may lead to rejection of this "
            "application. This is a synthetic sample document created for testing only.")
    line, df = "", font(reg, 21)
    for w in decl.split():
        if d.textlength(line + " " + w, font=df) > W - 2 * M:
            d.text((M, y), line.strip(), font=df, fill=(60, 60, 60))
            y, line = y + 32, ""
        line += " " + w
    d.text((M, y), line.strip(), font=df, fill=(60, 60, 60))
    y = max(y + 120, A4[1] - 300)
    d.line([M, y, M + 400, y], fill=INK, width=2)
    d.line([W - M - 300, y, W - M, y], fill=INK, width=2)
    if values["Name"]:
        d.text((M + 20, y - 50), values["Name"].split()[0], font=font(hand, 34), fill=(20, 40, 120))
    d.text((M, y + 10), "Signature of Applicant", font=font(reg, 20), fill=(80, 80, 80))
    d.text((W - M - 300, y - 40), a_date(r).strftime("%d/%m/%Y"), font=vf, fill=(20, 40, 120))
    d.text((W - M - 300, y + 10), "Date", font=font(reg, 20), fill=(80, 80, 80))
    d.text((W // 2, A4[1] - 90), "For office use only:  Received ____  Checked ____  Approved ____",
           font=font(reg, 18), fill=(120, 120, 120), anchor="mm")
    return tag(img), {"fields": values, "items": []}


# ----------------------------------------------------------------------------- invoice
def make_invoice(r):
    img = paper(A4, r)
    d = ImageDraw.Draw(img)
    reg, bold = r.choice(FAMILIES)
    color = r.choice(PALETTE)
    W, M = A4[0], r.randint(80, 120)
    company, cur = r.choice(COMPANIES), r.choice(CURRENCIES)
    cust = person(r)
    customer = cust["name"] if r.random() < 0.6 else r.choice([c for c in COMPANIES if c != company])
    dt = a_date(r)
    date_s = dt.strftime(r.choice(DATE_FMTS))
    n = r.randint(1, 9999)
    inv_no = r.choice([f"INV-{dt.year}-{n:04d}", f"{n:05d}", f"DV/{dt.year}/{n:03d}", f"A-{n}"])

    # header
    y = 70
    comp_addr = f"{r.randint(1, 300)} {r.choice(STREETS)}, {r.choice(CITIES)}"
    contact = f"billing@{company.split()[0].lower()}.example.com  |  (555) 01{r.randint(0, 9)}-{r.randint(0, 9999):04d}"
    if r.random() < 0.5:
        logo(d, M, y, 100, color, r, company[0])
        d.text((M + 125, y + 5), company, font=font(bold, 34), fill=color)
        d.text((M + 125, y + 50), comp_addr, font=font(reg, 19), fill=(80, 80, 80))
        d.text((M + 125, y + 76), contact, font=font(reg, 19), fill=(80, 80, 80))
        d.text((W - M, y + 160), "INVOICE", font=font(bold, 54), fill=INK, anchor="ra")
        y += 250
    else:
        d.rectangle([0, 0, W, 190], fill=color)
        logo(d, W - M - 110, 40, 110, (255, 255, 255), r)
        d.text((M, 40), company, font=font(bold, 38), fill="white")
        d.text((M, 95), comp_addr, font=font(reg, 19), fill=(230, 230, 230))
        d.text((M, 122), contact, font=font(reg, 19), fill=(230, 230, 230))
        d.text((M, 225), "Tax Invoice" if r.random() < 0.4 else "INVOICE", font=font(bold, 50), fill=color)
        y = 320

    # meta block (right) and bill-to (left)
    bl = r.choice(BILL_LABELS)
    d.text((M, y), bl, font=font(bold, 24), fill=color)
    d.text((M, y + 38), customer, font=font(bold, 26), fill=INK)
    d.text((M, y + 75), cust["address"].split(", ")[0], font=font(reg, 21), fill=(70, 70, 70))
    d.text((M, y + 103), ", ".join(cust["address"].split(", ")[1:]), font=font(reg, 21), fill=(70, 70, 70))
    meta = [(r.choice(INV_NO_LABELS), inv_no), (r.choice(["Date:", "Invoice Date:", "Issue Date:"]), date_s),
            ("Due Date:", (dt + timedelta(days=30)).strftime("%d/%m/%Y"))]
    mx = W - M - 420
    for i, (k, v) in enumerate(meta):
        d.text((mx, y + i * 38), k, font=font(bold, 22), fill=INK)
        d.text((W - M, y + i * 38), v, font=font(reg, 22), fill=INK, anchor="ra")
    y += 180

    # items table
    items, gt_items = r.sample(INV_ITEMS, r.randint(2, 6)), []
    cols = [M, M + 560, M + 680, W - M - 200, W - M]  # desc | qty | unit | amount
    style = r.choice(["grid", "header_fill", "lines"])
    hf, cf, rh = font(bold, 22), font(reg, 22), 52
    if style != "lines":
        d.rectangle([M, y, W - M, y + rh], fill=color if style == "header_fill" else (225, 228, 235))
    hc = "white" if style == "header_fill" else INK
    heads = r.choice([("Description", "Qty", "Unit Price", "Amount"), ("Item", "Quantity", "Rate", "Total"),
                      ("Particulars", "Qty", "Price", "Line Total")])
    d.text((cols[0] + 12, y + 14), heads[0], font=hf, fill=hc)
    d.text(((cols[1] + cols[2]) // 2, y + 14), heads[1], font=hf, fill=hc, anchor="ma")
    d.text((cols[3] - 12, y + 14), heads[2], font=hf, fill=hc, anchor="ra")
    d.text((cols[4] - 12, y + 14), heads[3], font=hf, fill=hc, anchor="ra")
    top = y
    y += rh
    subtotal = 0.0
    for it in items:
        q, up = r.randint(1, 10), round(r.uniform(5, 450), 2)
        amt = round(q * up, 2)
        subtotal += amt
        d.text((cols[0] + 12, y + 14), it, font=cf, fill=INK)
        d.text(((cols[1] + cols[2]) // 2, y + 14), str(q), font=cf, fill=INK, anchor="ma")
        d.text((cols[3] - 12, y + 14), money(up, cur), font=cf, fill=INK, anchor="ra")
        d.text((cols[4] - 12, y + 14), money(amt, cur), font=cf, fill=INK, anchor="ra")
        y += rh
        if style != "grid":
            d.line([M, y, W - M, y], fill=(200, 200, 200), width=1)
        gt_items.append({"description": it, "quantity": str(q), "price": money(amt, cur)})
    if style == "grid":
        for yy in range(top, y + 1, rh):
            d.line([M, yy, W - M, yy], fill=(120, 120, 120), width=2)
        for x in [cols[0], cols[1], cols[2], cols[3] + 10, cols[4]]:
            d.line([x, top, x, y], fill=(120, 120, 120), width=2)
    else:
        d.line([M, y, W - M, y], fill=color, width=3)
    y += 30

    rate = r.choice([0, 5, 8, 10, 18])
    tax = round(subtotal * rate / 100, 2)
    total_s = money(subtotal + tax, cur)
    lx = W - M - 470
    for k, v in [("Subtotal", money(subtotal, cur)), (f"Tax ({rate}%)", money(tax, cur))]:
        d.text((lx, y), k, font=font(reg, 23), fill=INK)
        d.text((W - M - 12, y), v, font=font(reg, 23), fill=INK, anchor="ra")
        y += 40
    d.line([lx, y, W - M, y], fill=INK, width=2)
    y += 14
    d.text((lx, y), r.choice(TOTAL_LABELS) + (":" if r.random() < 0.5 else ""), font=font(bold, 28), fill=INK)
    d.text((W - M - 12, y), total_s, font=font(bold, 28), fill=INK, anchor="ra")
    y += 110

    d.text((M, y), "Payment Terms", font=font(bold, 22), fill=color)
    d.text((M, y + 34), r.choice(["Net 30 days. Late payments may incur a fee.", "Due on receipt.",
                                  "Payable within 14 days of the invoice date."]), font=font(reg, 21), fill=(70, 70, 70))
    d.text((M, y + 64), "Bank: Example Bank of Nowhere - Account: SAMPLE-0000-TEST", font=font(reg, 21), fill=(70, 70, 70))
    d.text((W // 2, A4[1] - 110), r.choice(["Thank you for your business!", "We appreciate your prompt payment."]),
           font=font(bold, 24), fill=color, anchor="mm")
    fields = {"Invoice Number": inv_no, "Customer Name": customer, "Date": date_s, "Total Amount": total_s}
    return tag(img), {"fields": fields, "items": gt_items}


# ----------------------------------------------------------------------------- receipt
def make_receipt(r):
    W = r.choice([560, 600, 640])
    img = paper((W, 2200), r)
    d = ImageDraw.Draw(img)
    reg, bold = r.choice(MONO + [("arial", "arialbd")])
    M, cur = 30, r.choice(["$", "€", "£", ""])
    shop = r.choice(SHOPS)
    dt = a_date(r).replace(hour=r.randint(7, 21), minute=r.randint(0, 59), second=r.randint(0, 59))
    date_s = dt.strftime(r.choice(["%d/%m/%Y", "%Y-%m-%d", "%d %b %Y", "%m/%d/%y"]))
    f, fb = font(reg, 22), font(bold, 22)

    y = 40
    if r.random() < 0.4:
        logo(d, W // 2 - 35, y, 70, (40, 40, 40), r)
        y += 90
    d.text((W // 2, y), shop, font=font(bold, 32), fill=INK, anchor="ma")
    y += 50
    for s in [f"{r.randint(1, 200)} {r.choice(STREETS)}", r.choice(CITIES),
              f"Tel: (555) 01{r.randint(0, 9)}-{r.randint(0, 9999):04d}"]:
        d.text((W // 2, y), s, font=font(reg, 19), fill=(60, 60, 60), anchor="ma")
        y += 28
    y += 15

    def sep():
        nonlocal y
        if reg in ("cour", "consola"):
            d.text((M, y), "-" * int((W - 2 * M) / d.textlength("-", font=f)), font=f, fill=(90, 90, 90))
        else:
            d.line([M, y + 10, W - M, y + 10], fill=(90, 90, 90), width=2)
        y += 32

    t = dt.strftime(r.choice(["%H:%M", "%H:%M:%S", "%I:%M %p"]))
    if r.random() < 0.5:
        d.text((M, y), f"Date: {date_s}", font=f, fill=INK)
        d.text((W - M, y), f"Time: {t}", font=f, fill=INK, anchor="ra")
    else:
        d.text((M, y), f"{date_s} {t}", font=f, fill=INK)
        d.text((W - M, y), f"#{r.randint(10000, 99999)}", font=f, fill=INK, anchor="ra")
    y += 32
    d.text((M, y), f"Cashier: {r.choice(FIRST)}   Till: {r.randint(1, 9)}", font=f, fill=INK)
    y += 34
    sep()

    total, gt_items = 0.0, []
    for it in r.sample(RCPT_ITEMS, r.randint(2, 7)):
        q, up = r.choice([1, 1, 1, 2, 3]), round(r.uniform(0.5, 15), 2)
        amt = round(q * up, 2)
        total += amt
        d.text((M, y), it, font=f, fill=INK)
        d.text((W - M, y), f"{amt:.2f}", font=f, fill=INK, anchor="ra")
        y += 30
        if q > 1:
            d.text((M + 30, y), f"{q} x {up:.2f}", font=font(reg, 19), fill=(80, 80, 80))
            y += 28
        gt_items.append({"description": it, "quantity": str(q), "price": f"{amt:.2f}"})
    sep()
    rate = r.choice([0, 5, 7])
    tax = round(total * rate / 100, 2)
    if rate:
        d.text((M, y), "SUBTOTAL", font=f, fill=INK)
        d.text((W - M, y), f"{total:.2f}", font=f, fill=INK, anchor="ra")
        y += 30
        d.text((M, y), f"TAX {rate}%", font=f, fill=INK)
        d.text((W - M, y), f"{tax:.2f}", font=f, fill=INK, anchor="ra")
        y += 34
    total_s = money(total + tax, cur)
    d.text((M, y), r.choice(["TOTAL", "Total", "TOTAL DUE", "AMOUNT"]), font=font(bold, 28), fill=INK)
    d.text((W - M, y), total_s, font=font(bold, 28), fill=INK, anchor="ra")
    y += 46
    d.text((M, y), r.choice(["Paid: CASH", "Paid by card", "Payment: CARD (contactless)"]), font=f, fill=INK)
    y += 40
    sep()
    d.text((W // 2, y), r.choice(["THANK YOU FOR SHOPPING!", "Thank you, come again!", "Thanks for your visit :)"]),
           font=fb, fill=INK, anchor="ma")
    y += 40
    if r.random() < 0.6:  # fake barcode
        x = M + 60
        while x < W - M - 60:
            w = r.choice([2, 3, 5])
            d.rectangle([x, y, x + w, y + 60], fill=INK)
            x += w + r.choice([2, 3, 4])
        y += 70
    img = img.crop((0, 0, W, y + 50))
    fields = {"Shop Name": shop, "Date": date_s, "Total Amount": total_s}
    return tag(img), {"fields": fields, "items": gt_items}


MAKERS = {"Application Form": make_form, "Invoice": make_invoice, "Receipt": make_receipt}
SLUG = {"Application Form": "form", "Invoice": "invoice", "Receipt": "receipt"}
N_TEST = {"Application Form": 3, "Invoice": 3, "Receipt": 4}  # 10 per category -> 20 train / 10 test


def save(img, path):
    img.save(path, dpi=(150, 150))


def degrade(img, r):
    g = img.convert("L").filter(ImageFilter.GaussianBlur(1.6))
    a = np.asarray(g, dtype=np.float32)
    a = 90 + a * 0.55 + np.random.default_rng(r.randint(0, 10**6)).normal(0, 14, a.shape)  # low contrast + noise
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGB")
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=12)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def make_validation(n_per_class=4):
    """Separate synthetic VALIDATION split (seed SEED+2) used only for model selection, so the
    synthetic test split stays untouched. Does not modify train/test/edge_cases."""
    r, V = random.Random(SEED + 2), OUT / "validation"
    shutil.rmtree(V, ignore_errors=True)
    V.mkdir(parents=True)
    recs = []
    for cat, maker in MAKERS.items():
        for i in range(n_per_class):
            img, rec = maker(r)
            name = f"val_{SLUG[cat]}_{i + 1:02d}.png"
            save(img, V / name)
            recs.append({"file": name, "category": cat, **rec})
    (V / "ground_truth.json").write_text(json.dumps(recs, indent=2, ensure_ascii=False), "utf-8")
    print(f"synthetic validation: {len(recs)} docs in {V}")


def main():
    if "--validation-only" in sys.argv:
        make_validation()
        return
    r = random.Random(SEED)
    for split in ("train", "test", "edge_cases"):
        shutil.rmtree(OUT / split, ignore_errors=True)
        (OUT / split).mkdir(parents=True)
    gt = {"train": [], "test": []}
    for cat, maker in MAKERS.items():
        test_idx = set(r.sample(range(10), N_TEST[cat]))
        for i in range(10):
            split = "test" if i in test_idx else "train"
            img, rec = maker(r)
            name = f"{SLUG[cat]}_{i + 1:02d}.png"
            save(img, OUT / split / name)
            gt[split].append({"file": name, "category": cat, **rec})
    for split, recs in gt.items():
        (OUT / split / "ground_truth.json").write_text(json.dumps(recs, indent=2, ensure_ascii=False), "utf-8")

    # ---- edge cases (separate seed so they never duplicate train/test)
    e, E = random.Random(SEED + 1), OUT / "edge_cases"
    egt = []
    img, rec = make_invoice(e)
    save(img, E / "clear_invoice.png")
    egt.append({"file": "clear_invoice.png", "category": "Invoice", **rec, "note": "clean, high quality"})
    img, rec = make_form(e)
    tag(degrade(img, e)).save(E / "low_quality_scan.jpg", quality=30)
    egt.append({"file": "low_quality_scan.jpg", "category": "Application Form", **rec,
                "note": "blur + low contrast + noise + heavy JPEG artifacts"})
    img, rec = make_receipt(e)
    ang = e.choice([-1, 1]) * e.uniform(5, 8)
    tag(img.rotate(ang, expand=True, fillcolor=(255, 255, 255), resample=Image.BICUBIC)).save(E / "rotated_receipt.png")
    egt.append({"file": "rotated_receipt.png", "category": "Receipt", **rec, "note": f"skewed {ang:.1f} degrees"})
    img, rec = make_form(e, missing=("Email", "Phone Number"))
    save(img, E / "missing_fields_form.png")
    egt.append({"file": "missing_fields_form.png", "category": "Application Form", **rec,
                "note": "Email and Phone Number intentionally blank"})
    pages = [make_form(e), make_invoice(e), make_receipt(e)]
    pages[0][0].save(E / "multipage.pdf", save_all=True, append_images=[p[0] for p in pages[1:]], resolution=150)
    egt.append({"file": "multipage.pdf", "category": "Application Form", **pages[0][1],
                "note": "3 pages; record above = page 1, per-page truth in 'pages'",
                "pages": [{"page": i, "category": c, **p[1]} for i, (c, p) in enumerate(zip(MAKERS, pages))]})
    (E / "sample.txt").write_text("Synthetic plain-text file. Unsupported format for DocuVision AI.\n", "utf-8")
    (E / "sample.docx").write_text("Not a real Word document - unsupported format test file (SYNTHETIC).\n", "utf-8")
    full = (E / "multipage.pdf").read_bytes()
    (E / "corrupted.pdf").write_bytes(full[:9] + full[len(full) // 2: len(full) // 2 + 4096])  # PDF header + chunk of image stream, no objects
    (E / "empty.png").write_bytes(b"")
    for f, why in [("sample.txt", "unsupported format"), ("sample.docx", "unsupported format"),
                   ("corrupted.pdf", "corrupted / truncated PDF"), ("empty.png", "zero-byte file")]:
        egt.append({"file": f, "category": None, "fields": {}, "items": [], "expected_error": why})
    (E / "ground_truth.json").write_text(json.dumps(egt, indent=2, ensure_ascii=False), "utf-8")
    print(f"train={len(gt['train'])} test={len(gt['test'])} edge_cases={len(egt)} -> {OUT}")


if __name__ == "__main__":
    main()
