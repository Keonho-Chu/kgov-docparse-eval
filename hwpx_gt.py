#!/usr/bin/env python3
"""Ground truth from HWPX (OWPML, KS X 6101) with the standard library only.

Walks every section in spine order and emits document-order blocks:
paragraph / caption / table / figure.  Headers, footers and page-number
controls are collected separately (not part of the body).  Tables keep the
cell grid with rowspan/colspan and are also rendered as one HTML <table>.
Text boxes (drawText inside shapes) are emitted as paragraphs flagged
in_textbox.  Nested tables are flattened into the parent cell text.
Tracked changes: inserted text is kept, deleted text is dropped.
Automatic bullets (paraPr heading type BULLET) are synthesised from the
bullet definition; automatic numbering is not used in the corpus and only
counted as a warning when met.

Usage:  hwpx_gt.py <file.hwpx | dir> --out DIR
Writes <stem>.gt.json and <stem>.gt.md per document.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

NS = {
    "hp": "http://www.hancom.co.kr/hwpml/2011/paragraph",
    "hs": "http://www.hancom.co.kr/hwpml/2011/section",
    "hc": "http://www.hancom.co.kr/hwpml/2011/core",
    "hh": "http://www.hancom.co.kr/hwpml/2011/head",
    "opf": "http://www.idpf.org/2007/opf/",
}


def q(prefix: str, name: str) -> str:
    return "{%s}%s" % (NS[prefix], name)


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


SHAPES = {
    "rect", "ellipse", "polygon", "curve", "arc", "line", "connectLine",
    "textart", "ole", "container", "equation", "video", "chart", "combinedShape",
}
# inline markers inside <hp:t>
INLINE = {
    "tab": "\t", "fwSpace": "　", "nbSpace": " ", "lineBreak": "\n",
    "hyphen": "", "markpenBegin": "", "markpenEnd": "", "titleMark": "",
    "insertBegin": "", "insertEnd": "", "deleteBegin": "", "deleteEnd": "",
    "switch": "", "case": "", "default": "",
}


class Styles:
    def __init__(self, header_xml: bytes | None):
        self.para_heading: dict[str, tuple[str, str, str]] = {}
        self.bullets: dict[str, str] = {}
        self.border_fill: dict[str, dict[str, bool]] = {}
        if not header_xml:
            return
        root = ET.fromstring(header_xml)
        for pp in root.iter(q("hh", "paraPr")):
            h = pp.find(q("hh", "heading"))
            if h is not None:
                self.para_heading[pp.get("id", "")] = (
                    h.get("type", "NONE"), h.get("idRef", "0"), h.get("level", "0"))
        for b in root.iter(q("hh", "bullet")):
            self.bullets[b.get("id", "")] = b.get("char", "")
        for bf in root.iter(q("hh", "borderFill")):
            vis = {}
            for side in ("left", "right", "top", "bottom"):
                el = bf.find(q("hh", side + "Border"))
                vis[side] = bool(el is not None and el.get("type", "NONE") != "NONE")
            self.border_fill[bf.get("id", "")] = vis


class Ctx:
    """Where blocks go (document body, a table cell, a header/footer)."""

    def __init__(self, sink: list, section: int, in_textbox: bool = False):
        self.sink = sink
        self.section = section
        self.in_textbox = in_textbox


class Extractor:
    def __init__(self, styles: Styles):
        self.styles = styles
        self.blocks: list[dict] = []
        self.headers: list[dict] = []
        self.footers: list[dict] = []
        self.page_numbers: list[dict] = []
        self.warnings: Counter = Counter()
        self.deleting = False  # tracked-change deletion state (spans runs/paragraphs)

    # ---------------------------------------------------------------- text
    def text_of_t(self, t: ET.Element) -> str:
        parts = []
        if t.text and not self.deleting:
            parts.append(t.text)
        for child in t:
            name = local(child.tag)
            if name == "deleteBegin":
                self.deleting = True
            elif name == "deleteEnd":
                self.deleting = False
            elif name in INLINE:
                if not self.deleting:
                    parts.append(INLINE[name])
            else:
                self.warnings["inline:" + name] += 1
                if not self.deleting and child.text:
                    parts.append(child.text)
            if child.tail and not self.deleting:
                parts.append(child.tail)
        return "".join(parts)

    # ----------------------------------------------------------- paragraph
    def walk_paragraph(self, p: ET.Element, ctx: Ctx) -> None:
        text_parts: list[str] = []
        objects: list[ET.Element] = []
        for run in p:
            if local(run.tag) != "run":
                continue  # linesegarray etc.
            for el in run:
                name = local(el.tag)
                if name == "t":
                    text_parts.append(self.text_of_t(el))
                elif name == "ctrl":
                    self.walk_ctrl(el, ctx)
                elif name in ("tbl", "pic") or name in SHAPES:
                    objects.append(el)
                elif name in ("secPr", "linesegarray"):
                    pass
                else:
                    self.warnings["run:" + name] += 1
        text = "".join(text_parts)
        if text.strip():
            block = {"type": "paragraph", "text": text, "section": ctx.section}
            bullet = self.bullet_for(p)
            if bullet is not None:
                block["bullet"] = bullet
                block["text"] = f"{bullet} {text}" if bullet else text
            if ctx.in_textbox:
                block["in_textbox"] = True
            ctx.sink.append(block)
        for el in objects:
            name = local(el.tag)
            if name == "tbl":
                self.emit_table(el, ctx)
            elif name == "pic":
                self.emit_figure(el, ctx)
            else:
                self.walk_shape(el, ctx)

    def bullet_for(self, p: ET.Element) -> str | None:
        head = self.styles.para_heading.get(p.get("paraPrIDRef", ""))
        if not head:
            return None
        htype, idref, _level = head
        if htype == "BULLET":
            return self.styles.bullets.get(idref, "")
        if htype in ("NUMBER", "OUTLINE"):
            self.warnings["auto-numbering:" + htype] += 1
            return ""
        return None

    def walk_ctrl(self, ctrl: ET.Element, ctx: Ctx) -> None:
        for el in ctrl:
            name = local(el.tag)
            if name in ("header", "footer"):
                sink: list[dict] = []
                sub = el.find(q("hp", "subList"))
                if sub is not None:
                    self.walk_sublist(sub, Ctx(sink, ctx.section))
                entry = {"applyPageType": el.get("applyPageType"), "section": ctx.section,
                         "blocks": sink, "text": "\n".join(b.get("text", "") for b in sink)}
                (self.headers if name == "header" else self.footers).append(entry)
            elif name == "pageNum":
                self.page_numbers.append({"pos": el.get("pos"), "formatType": el.get("formatType"),
                                          "sideChar": el.get("sideChar"), "section": ctx.section})
            elif name in ("footNote", "endNote"):
                self.warnings["note:" + name] += 1
                sub = el.find(q("hp", "subList"))
                if sub is not None:
                    self.walk_sublist(sub, ctx)
            # colPr, fieldBegin/End, pageHiding, newNum, autoNum, bookmark, ... carry no body text

    def walk_sublist(self, sub: ET.Element, ctx: Ctx) -> None:
        for p in sub.findall(q("hp", "p")):
            self.walk_paragraph(p, ctx)

    # -------------------------------------------------------------- shapes
    def walk_shape(self, el: ET.Element, ctx: Ctx) -> None:
        name = local(el.tag)
        cap = el.find(q("hp", "caption"))
        if cap is not None and cap.get("side", "BOTTOM") == "TOP":
            self.emit_caption(cap, ctx)
        if name == "container":
            for child in el:
                cname = local(child.tag)
                if cname == "pic":
                    self.emit_figure(child, ctx)
                elif cname == "tbl":
                    self.emit_table(child, ctx)
                elif cname in SHAPES:
                    self.walk_shape(child, ctx)
        else:
            dt = el.find(q("hp", "drawText"))
            if dt is not None:
                sub = dt.find(q("hp", "subList"))
                if sub is not None:
                    self.walk_sublist(sub, Ctx(ctx.sink, ctx.section, in_textbox=True))
            if name == "equation":
                script = el.find(q("hp", "script"))
                if script is not None and script.text:
                    ctx.sink.append({"type": "equation", "text": script.text, "section": ctx.section})
        if cap is not None and cap.get("side", "BOTTOM") != "TOP":
            self.emit_caption(cap, ctx)

    def emit_caption(self, cap: ET.Element, ctx: Ctx) -> None:
        sink: list[dict] = []
        sub = cap.find(q("hp", "subList"))
        if sub is not None:
            self.walk_sublist(sub, Ctx(sink, ctx.section))
        text = "\n".join(b["text"] for b in sink if b.get("text"))
        if text.strip():
            ctx.sink.append({"type": "caption", "text": text, "side": cap.get("side", "BOTTOM"),
                             "section": ctx.section})

    def emit_figure(self, pic: ET.Element, ctx: Ctx) -> None:
        img = pic.find(q("hc", "img"))
        ctx.sink.append({"type": "figure", "ref": img.get("binaryItemIDRef") if img is not None else None,
                         "section": ctx.section})

    # -------------------------------------------------------------- tables
    def emit_table(self, tbl: ET.Element, ctx: Ctx) -> None:
        cap = tbl.find(q("hp", "caption"))
        if cap is not None and cap.get("side", "BOTTOM") == "TOP":
            self.emit_caption(cap, ctx)
        nrows = int(tbl.get("rowCnt", "0") or 0)
        ncols = int(tbl.get("colCnt", "0") or 0)
        cells: list[dict] = []
        nested = 0
        for tr in tbl.findall(q("hp", "tr")):
            for tc in tr.findall(q("hp", "tc")):
                addr = tc.find(q("hp", "cellAddr"))
                span = tc.find(q("hp", "cellSpan"))
                sink: list[dict] = []
                sub = tc.find(q("hp", "subList"))
                if sub is not None:
                    self.walk_sublist(sub, Ctx(sink, ctx.section))
                lines: list[str] = []
                for b in sink:
                    if b["type"] == "table":
                        nested += 1
                        lines.extend(c["text"] for c in b["cells"] if c["text"])
                    elif b.get("text"):
                        lines.append(b["text"])
                vis = self.styles.border_fill.get(tc.get("borderFillIDRef", ""), {})
                cells.append({
                    "borders": "".join(k[0].upper() if vis.get(k) else "-" for k in ("left", "right", "top", "bottom")),
                    "row": int(addr.get("rowAddr", "0")) if addr is not None else 0,
                    "col": int(addr.get("colAddr", "0")) if addr is not None else 0,
                    "rowspan": int(span.get("rowSpan", "1")) if span is not None else 1,
                    "colspan": int(span.get("colSpan", "1")) if span is not None else 1,
                    "header": tc.get("header") == "1",
                    "lines": lines,
                    "text": " ".join(norm_ws(l) for l in lines).strip(),
                })
        if nested:
            self.warnings["nested-table"] += nested
        cells.sort(key=lambda c: (c["row"], c["col"]))
        if not nrows:
            nrows = max((c["row"] + c["rowspan"] for c in cells), default=0)
        if not ncols:
            ncols = max((c["col"] + c["colspan"] for c in cells), default=0)
        vcells, vrows, vcols, merges = visual_merge(cells, nrows, ncols)
        block = {
            "type": "table", "rows": nrows, "cols": ncols, "cells": cells,
            "nested_tables": nested, "section": ctx.section,
            "html": table_html(cells, nrows),
            "text": "\n".join(" | ".join(c["text"] for c in cells if c["row"] == r) for r in range(nrows)),
            "visual": {"rows": vrows, "cols": vcols, "cells": vcells, "merges": merges,
                       "html": table_html(vcells, vrows)},
        }
        if merges:
            self.warnings["visual-merges"] += merges
        if ctx.in_textbox:
            block["in_textbox"] = True
        ctx.sink.append(block)
        if cap is not None and cap.get("side", "BOTTOM") != "TOP":
            self.emit_caption(cap, ctx)


def visual_merge(cells: list[dict], nrows: int, ncols: int) -> tuple[list[dict], int, int, int]:
    """Merge neighbouring cells that share an edge on which neither cell draws a
    border (what a reader sees as one box) when at most one of them carries
    text, then drop grid lines no cell edge uses. Returns (cells, rows, cols,
    number_of_merges). Non-rectangular unions are left unmerged."""
    if not cells or any("borders" not in c for c in cells):
        return [dict(c) for c in cells], nrows, ncols, 0
    grid: dict[tuple[int, int], int] = {}
    for i, c in enumerate(cells):
        for dr in range(c["rowspan"]):
            for dc in range(c["colspan"]):
                grid[(c["row"] + dr, c["col"] + dc)] = i
    parent = list(range(len(cells)))
    # a merged box may hold text from at most one cell: tables drawn without
    # vertical rules still read as columns, so text|text edges never merge
    filled = [1 if c["text"] else 0 for c in cells]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb and filled[ra] + filled[rb] <= 1:
            parent[rb] = ra
            filled[ra] += filled[rb]

    for i, c in enumerate(cells):
        b = c["borders"]
        # right neighbour(s)
        if b[1] == "-":
            for dr in range(c["rowspan"]):
                j = grid.get((c["row"] + dr, c["col"] + c["colspan"]))
                if j is not None and cells[j]["borders"][0] == "-":
                    union(i, j)
        # bottom neighbour(s)
        if b[3] == "-":
            for dc in range(c["colspan"]):
                j = grid.get((c["row"] + c["rowspan"], c["col"] + dc))
                if j is not None and cells[j]["borders"][2] == "-":
                    union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(len(cells)):
        groups.setdefault(find(i), []).append(i)
    out: list[dict] = []
    merges = 0
    for members in groups.values():
        ms = [cells[i] for i in sorted(members)]
        r0 = min(c["row"] for c in ms)
        c0 = min(c["col"] for c in ms)
        r1 = max(c["row"] + c["rowspan"] for c in ms)
        c1 = max(c["col"] + c["colspan"] for c in ms)
        area = sum(c["rowspan"] * c["colspan"] for c in ms)
        if len(ms) == 1 or area != (r1 - r0) * (c1 - c0):
            for c in ms:
                out.append({k: v for k, v in c.items() if k != "borders"})
            continue
        merges += len(ms) - 1
        ms.sort(key=lambda c: (c["row"], c["col"]))
        lines = [l for c in ms for l in c["lines"]]
        out.append({"row": r0, "col": c0, "rowspan": r1 - r0, "colspan": c1 - c0,
                    "header": any(c["header"] for c in ms), "lines": lines,
                    "text": " ".join(norm_ws(l) for l in lines).strip(), "merged_from": len(ms)})
    # compress unused grid lines
    row_lines = sorted({c["row"] for c in out} | {c["row"] + c["rowspan"] for c in out})
    col_lines = sorted({c["col"] for c in out} | {c["col"] + c["colspan"] for c in out})
    rmap = {v: i for i, v in enumerate(row_lines)}
    cmap = {v: i for i, v in enumerate(col_lines)}
    for c in out:
        r_end, c_end = rmap[c["row"] + c["rowspan"]], cmap[c["col"] + c["colspan"]]
        c["row"], c["col"] = rmap[c["row"]], cmap[c["col"]]
        c["rowspan"], c["colspan"] = r_end - c["row"], c_end - c["col"]
    out.sort(key=lambda c: (c["row"], c["col"]))
    return out, max(len(row_lines) - 1, 0), max(len(col_lines) - 1, 0), merges


def norm_ws(s: str) -> str:
    return re.sub(r"[ \t　 ]+", " ", s.replace("\n", " "))


def table_html(cells: list[dict], nrows: int) -> str:
    rows = []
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
            tds.append(f"<td{attrs}>{html.escape(c['text'], quote=False)}</td>")
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return "<table>" + "".join(rows) + "</table>"


# ------------------------------------------------------------------ driver
def spine_sections(z: zipfile.ZipFile) -> list[str]:
    try:
        root = ET.fromstring(z.read("Contents/content.hpf"))
    except KeyError:
        return sorted(n for n in z.namelist() if re.match(r"Contents/section\d+\.xml$", n))
    items = {it.get("id"): it.get("href") for it in root.iter(q("opf", "item"))}
    out = []
    for ref in root.iter(q("opf", "itemref")):
        href = items.get(ref.get("idref"), "")
        if re.match(r"Contents/section\d+\.xml$", href):
            out.append(href)
    return out or sorted(n for n in z.namelist() if re.match(r"Contents/section\d+\.xml$", n))


def extract(path: Path) -> dict:
    with zipfile.ZipFile(path) as z:
        styles = Styles(z.read("Contents/header.xml") if "Contents/header.xml" in z.namelist() else None)
        ex = Extractor(styles)
        sections = spine_sections(z)
        for i, name in enumerate(sections):
            root = ET.fromstring(z.read(name))
            for p in root.findall(q("hp", "p")):
                ex.walk_paragraph(p, Ctx(ex.blocks, i))
        title = None
        try:
            hpf = ET.fromstring(z.read("Contents/content.hpf"))
            t = hpf.find(".//" + q("opf", "title"))
            title = t.text if t is not None else None
        except KeyError:
            pass
    for i, b in enumerate(ex.blocks):
        b["id"] = i
    counts = Counter(b["type"] for b in ex.blocks)
    return {
        "source": path.name, "format": "hwpx", "title": title, "sections": len(sections),
        "counts": dict(counts), "warnings": dict(ex.warnings),
        "page_numbers": ex.page_numbers, "headers": ex.headers, "footers": ex.footers,
        "blocks": ex.blocks,
    }


def to_markdown(doc: dict) -> str:
    out = []
    for b in doc["blocks"]:
        if b["type"] in ("paragraph", "caption", "equation"):
            lines = [norm_ws(l).strip() for l in b["text"].split("\n")]
            lines = [l for l in lines if l]
            if lines:
                out.append("\n".join(lines))
        elif b["type"] == "table":
            out.append(b["html"])
    return "\n\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help=".hwpx file or a directory of them")
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args(argv)
    src = Path(args.src)
    files = sorted(src.glob("*.hwpx")) if src.is_dir() else [src]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ok = skipped = 0
    for f in files:
        try:
            doc = extract(f)
        except zipfile.BadZipFile:
            print(f"SKIP (not OWPML zip): {f.name}", file=sys.stderr)
            skipped += 1
            continue
        stem = f.stem
        (out / f"{stem}.gt.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        (out / f"{stem}.gt.md").write_text(to_markdown(doc), encoding="utf-8")
        ok += 1
        w = "" if not doc["warnings"] else f"  warnings={doc['warnings']}"
        print(f"{stem[:60]:60s} sec={doc['sections']} {doc['counts']}{w}")
    print(f"done: {ok} written, {skipped} skipped", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
