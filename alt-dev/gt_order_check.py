#!/usr/bin/env python3
"""Sequential (order-sensitive) character NED between extracted HWPX/HWP GT body
and the PDFium text layer (after score.py's header/footer/pagenum stripping),
under validate_gt.py's normalization ([0-9a-z가-힣], NFKC, lowercased), on the
147 TIIS test documents (exclude-tiis.txt).
"""
import json
import statistics
import sys
from pathlib import Path
import pypdfium2 as pdfium
from rapidfuzz.distance import Levenshtein

K = Path("/home/ligs/LAI_ALT/bench-data/kobench")
sys.path.insert(0, str(K))
import score
import validate_gt

excl = {l.strip() for l in (K / "exclude-tiis.txt").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}
stems = [p.name[:-8] for p in sorted((K / "gt").glob("*.gt.json")) if p.name[:-8] not in excl]

vals = []
for stem in stems:
    doc = json.loads((K / "gt" / f"{stem}.gt.json").read_text(encoding="utf-8"))
    pdoc = pdfium.PdfDocument(str(K / "tools/stage-kk-pdf" / f"{stem}.pdf"))
    pages_txt = [pg.get_textpage().get_text_range() for pg in pdoc]
    pdoc.close()
    drop = {score.norm_text(ln) for h in doc.get("headers", []) + doc.get("footers", []) for ln in h["text"].split("\n") if score.norm_text(ln)}
    p_units = score.parse_markdown("\n".join(pages_txt), drop)["units"]
    body_gt = validate_gt.norm("\n".join(b.get("text", "") for b in doc["blocks"] if b["type"] != "figure"))
    body_pdf = validate_gt.norm("\n".join(u["text"] for u in p_units))
    vals.append(Levenshtein.normalized_distance(body_gt, body_pdf))

print(f"documents={len(vals)} mean={statistics.mean(vals):.4f} median={statistics.median(vals):.4f} "
      f"exact_zero={sum(v == 0 for v in vals)} below_0.02={sum(v < 0.02 for v in vals)} below_0.05={sum(v < 0.05 for v in vals)}")
