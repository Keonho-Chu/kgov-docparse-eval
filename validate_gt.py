#!/usr/bin/env python3
"""Sanity-check extracted ground truth against the PDF text layer (pypdfium2)
and, as a diff only, against another ground-truth markdown directory.

Character-trigram containment on whole texts after NFKC + lowercase +
keep [0-9a-z가-힣] (so cell/paragraph boundaries contribute ~2 spurious
trigrams each; tables of short numbers therefore read a little low):
  gt_in_pdf  : trigrams of the GT body found in the PDF text layer (~1 expected)
  pdf_in_gt  : trigrams of the PDF text found in GT body+headers+footers
  gt_in_ref / ref_in_gt : same against the reference markdown (if --ref given)
Use diag_gt.py for a line-level view of any outlier.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

import pypdfium2 as pdfium

NOT_TEXT = re.compile(r"[^0-9a-z가-힣]")


def norm(s: str) -> str:
    return NOT_TEXT.sub("", unicodedata.normalize("NFKC", s).lower())


def grams(s: str, n: int = 3) -> Counter:
    s = norm(s)
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def contain(a: Counter, b: Counter) -> float:
    """share of a's trigrams present in b (multiset)."""
    tot = sum(a.values())
    if not tot:
        return float("nan")
    return sum(min(c, b.get(g, 0)) for g, c in a.items()) / tot


def pdf_text(path: Path) -> tuple[str, int]:
    doc = pdfium.PdfDocument(str(path))
    parts = []
    try:
        for i in range(len(doc)):
            page = doc[i]
            tp = page.get_textpage()
            parts.append(tp.get_text_range())
            tp.close()
            page.close()
        return "\n".join(parts), len(doc)
    finally:
        doc.close()


def gt_texts(doc: dict) -> tuple[str, str]:
    body = "\n".join(b.get("text", "") for b in doc["blocks"] if b["type"] != "figure")
    extra = "\n".join(h["text"] for h in doc["headers"] + doc["footers"])
    return body, body + "\n" + extra


def ref_text(md: str) -> str:
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", md)
    md = re.sub(r"<[^>]+>", " ", md)
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gt_dir")
    ap.add_argument("pdf_dir")
    ap.add_argument("--ref", help="directory of reference <stem>.md files (diff only)")
    ap.add_argument("--csv", default="validate.csv")
    args = ap.parse_args()
    rows = []
    for gj in sorted(Path(args.gt_dir).glob("*.gt.json")):
        stem = gj.name[:-len(".gt.json")]
        doc = json.loads(gj.read_text(encoding="utf-8"))
        pdf = Path(args.pdf_dir) / f"{stem}.pdf"
        body, full = gt_texts(doc)
        row = {"stem": stem, "format": doc.get("format"), "gt_chars": len(norm(body)), "blocks": len(doc["blocks"]),
               "warnings": ";".join(f"{k}={v}" for k, v in doc["warnings"].items())}
        if pdf.exists():
            text, pages = pdf_text(pdf)
            gp, gb, gf = grams(text), grams(body), grams(full)
            row.update(pages=pages, pdf_chars=len(norm(text)),
                       gt_in_pdf=round(contain(gb, gp), 4), pdf_in_gt=round(contain(gp, gf), 4))
        if args.ref:
            rf = Path(args.ref) / f"{stem}.md"
            if rf.exists():
                gr = grams(ref_text(rf.read_text(encoding="utf-8")))
                gb = grams(body)
                row.update(ref_chars=sum(gr.values()), gt_in_ref=round(contain(gb, gr), 4),
                           ref_in_gt=round(contain(gr, gb), 4))
        rows.append(row)
    keys = ["stem", "format", "pages", "gt_chars", "pdf_chars", "gt_in_pdf", "pdf_in_gt", "ref_chars", "gt_in_ref", "ref_in_gt", "blocks", "warnings"]
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for m in ["gt_in_pdf", "pdf_in_gt", "gt_in_ref", "ref_in_gt"]:
        vals = [r[m] for r in rows if m in r and r[m] == r[m]]
        if vals:
            print(f"{m:10s} n={len(vals)} mean={statistics.mean(vals):.4f} median={statistics.median(vals):.4f} "
                  f"min={min(vals):.4f}  <0.98: {sum(v < 0.98 for v in vals)}  <0.95: {sum(v < 0.95 for v in vals)}")
    for m in ["gt_in_pdf", "pdf_in_gt", "gt_in_ref", "ref_in_gt"]:
        print(f"--- worst by {m}")
        for r in sorted((r for r in rows if m in r), key=lambda r: r[m])[:6]:
            print(f"  {r[m]:.4f}  pages={r.get('pages','?'):>3} gt={r['gt_chars']:>6} pdf={r.get('pdf_chars','?'):>6}  {r['stem'][:70]}  {r['warnings']}")


if __name__ == "__main__":
    main()
