"""Parse a parser's markdown output into scoring units.

Returns {"units": [{"kind": "text"|"row", "text": str, "table": idx|None}],
         "tables": [{"cells": [...], "rows": n, "cols": m, "html": str}],
         "dropped": {...}}
Handles: ATX headings, list markers, GFM pipe tables (with <br>), HTML
<table> blocks with rowspan/colspan, ALT's `Table:`/`Figure:` caption labels,
image links, HTML inline tags. ALT raw files (with [Page N] markers and
<a name> anchors) are first passed through alt-bench-scripts/clean.py.
"""
from __future__ import annotations

import html as htmlmod
import re
from collections import Counter
import sys
import unicodedata
from pathlib import Path

from lxml import html as lxml_html

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "alt-bench-scripts"))
try:
    from clean import clean as alt_clean  # noqa: E402
except Exception:  # pragma: no cover
    alt_clean = None

PAGE_MARK = re.compile(r"^\s*\[Page \d+[^\]]*\]\s*$", re.M)
IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)")
LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
TAG = re.compile(r"</?(?!table|tr|td|th|br)[a-zA-Z][^>]*>")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")
LIST = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
CAPTION = re.compile(r"^\s*(Table|Figure|Mermaid)\s*:\s*(.*)$")
PAGENUM = re.compile(r"^\s*(?:-\s*)?\d{1,4}\s*(?:-\s*)?$|^\s*-\s*\d{1,4}\s*-\s*$|^\s*\d{1,4}\s*/\s*\d{1,4}\s*$")
FENCE = re.compile(r"^\s*```")


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace(" ", " ").replace("　", " ")
    return re.sub(r"\s+", " ", s).strip()


def strip_inline(s: str) -> str:
    s = IMG.sub(" ", s)
    s = LINK.sub(r"\1", s)
    s = TAG.sub(" ", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"(?<!\w)[*_](\S.*?\S|\S)[*_](?!\w)", r"\1", s)
    s = re.sub(r"`([^`]*)`", r"\1", s)
    return htmlmod.unescape(s)


def strip_line(line: str) -> str:
    line = HEADING.sub("", line)
    line = LIST.sub("", line, count=1)
    return strip_inline(line)


def pipe_cells(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    cells = re.split(r"(?<!\\)\|", s)
    return [norm_text(strip_inline(c.replace("<br>", " ").replace("<br/>", " ").replace("<br />", " "))) for c in cells]


def is_sep(line: str) -> bool:
    return bool(re.match(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$", line))


def grid_to_table(rows: list[list[str]]) -> dict:
    cells = []
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            cells.append({"row": r, "col": c, "rowspan": 1, "colspan": 1, "text": text})
    return finish_table(cells, len(rows))


def finish_table(cells: list[dict], nrows: int) -> dict:
    ncols = max((c["col"] + c["colspan"] for c in cells), default=0)
    html_rows = []
    for r in range(nrows):
        tds = []
        for c in cells:
            if c["row"] != r:
                continue
            attrs = ""
            if c["rowspan"] > 1:
                attrs += f' rowspan="{c["rowspan"]}"'
            if c["colspan"] > 1:
                attrs += f' colspan="{c["colspan"]}"'
            tds.append(f"<td{attrs}>{htmlmod.escape(c['text'], quote=False)}</td>")
        html_rows.append("<tr>" + "".join(tds) + "</tr>")
    return {"cells": cells, "rows": nrows, "cols": ncols, "html": "<table>" + "".join(html_rows) + "</table>"}


def html_table(fragment: str) -> dict:
    root = lxml_html.fromstring(fragment)
    tbl = root if root.tag == "table" else root.xpath(".//table")[0]
    cells, occupied, r = [], set(), -1
    for tr in tbl.xpath("./tr|./thead/tr|./tbody/tr|./tfoot/tr"):
        r += 1
        c = 0
        for td in tr.xpath("./td|./th"):
            while (r, c) in occupied:
                c += 1
            rs = int(td.get("rowspan", "1") or 1)
            cs = int(td.get("colspan", "1") or 1)
            for br in td.xpath(".//br"):
                br.tail = " " + (br.tail or "")
            text = norm_text(td.text_content())
            cells.append({"row": r, "col": c, "rowspan": rs, "colspan": cs, "text": text})
            for dr in range(rs):
                for dc in range(cs):
                    occupied.add((r + dr, c + dc))
            c += cs
    return finish_table(cells, r + 1)


def parse_markdown(md: str, drop_lines: set[str] | None = None) -> dict:
    """drop_lines: normalized texts (e.g. GT running headers) to remove from the prediction."""
    if alt_clean is not None and (PAGE_MARK.search(md) or "<a name=" in md or "<!--" in md):
        md = alt_clean(md, "default")
    units: list[dict] = []
    tables: list[dict] = []
    dropped = {"pagenum": 0, "header_footer": 0, "fence": 0}
    lines = md.splitlines()
    i, n = 0, len(lines)
    in_fence = False
    while i < n:
        line = lines[i]
        if FENCE.match(line):
            in_fence = not in_fence
            dropped["fence"] += 1
            i += 1
            continue
        if in_fence:
            if line.strip():
                units.append({"kind": "text", "text": norm_text(strip_line(line)), "table": None})
            i += 1
            continue
        s = line.strip()
        low = s.lower()
        if low.startswith("<table"):
            buf = [line]
            while "</table>" not in buf[-1].lower() and i + 1 < n:
                i += 1
                buf.append(lines[i])
            i += 1
            try:
                t = html_table("\n".join(buf))
            except Exception:
                continue
            tables.append(t)
            ti = len(tables) - 1
            for r in range(t["rows"]):
                text = norm_text(" ".join(c["text"] for c in t["cells"] if c["row"] == r))
                if text:
                    units.append({"kind": "row", "text": text, "table": ti})
            continue
        if s.startswith("|") and i + 1 < n and is_sep(lines[i + 1]):
            rows = [pipe_cells(line)]
            i += 2
            while i < n and lines[i].strip().startswith("|"):
                rows.append(pipe_cells(lines[i]))
                i += 1
            t = grid_to_table(rows)
            tables.append(t)
            ti = len(tables) - 1
            for r, row in enumerate(rows):
                text = norm_text(" ".join(row))
                if text:
                    units.append({"kind": "row", "text": text, "table": ti})
            continue
        if s.startswith("|") and s.endswith("|") and s.count("|") >= 3:
            # pipe row without separator (broken table) -> treat as a row of a 1-row table
            rows = [pipe_cells(line)]
            i += 1
            while i < n and lines[i].strip().startswith("|") and not is_sep(lines[i]):
                rows.append(pipe_cells(lines[i]))
                i += 1
            t = grid_to_table(rows)
            tables.append(t)
            ti = len(tables) - 1
            for r, row in enumerate(rows):
                text = norm_text(" ".join(row))
                if text:
                    units.append({"kind": "row", "text": text, "table": ti})
            continue
        i += 1
        if not s:
            continue
        m = CAPTION.match(s)
        if m:
            s = m.group(2)
        text = norm_text(strip_line(s))
        if not text:
            continue
        if PAGENUM.match(text):
            dropped["pagenum"] += 1
            continue
        if drop_lines and text in drop_lines:
            dropped["header_footer"] += 1
            continue
        units.append({"kind": "text", "text": text, "table": None})
    return {"units": units, "tables": tables, "dropped": dropped}


def is_data_table(t: dict, min_size: int = 2) -> bool:
    """A grid that actually carries text: >= min_size rows and cols, and at
    least two rows and two columns holding two or more non-empty cells each.
    Decorative boxes (heading boxes, image grids, caption frames) fail this."""
    if t["rows"] < min_size or t["cols"] < min_size:
        return False
    rows = Counter(c["row"] for c in t["cells"] if c["text"])
    cols = Counter(c["col"] for c in t["cells"] if c["text"])
    return sum(1 for v in rows.values() if v >= 2) >= 2 and sum(1 for v in cols.values() if v >= 2) >= 2


def gt_units(doc: dict, view: str = "visual") -> tuple[list[dict], list[dict]]:
    """GT scoring units and tables in document order, same shape as parse_markdown.
    view: "visual" uses border-merged cells (what the page shows) when the
    extractor provides them, "logical" the HWPX cell grid."""
    units: list[dict] = []
    tables: list[dict] = []
    for b in doc["blocks"]:
        if b["type"] == "table":
            src = b["visual"] if (view == "visual" and "visual" in b) else b
            cells = [{"row": c["row"], "col": c["col"], "rowspan": c["rowspan"], "colspan": c["colspan"],
                      "text": norm_text(c["text"])} for c in src["cells"]]
            t = finish_table(cells, src["rows"])
            tables.append(t)
            ti = len(tables) - 1
            for r in range(b["rows"]):
                text = norm_text(" ".join(c["text"] for c in cells if c["row"] == r))
                if text:
                    units.append({"kind": "row", "text": text, "table": ti})
        elif b["type"] in ("paragraph", "caption", "equation"):
            for line in b["text"].split("\n"):
                text = norm_text(strip_line(line))
                if text:
                    units.append({"kind": "text", "text": text, "table": None})
    return units, tables
