#!/usr/bin/env python3
"""Ground truth from binary HWP 5 files through pyhwp's XHTML (hwp5html).

Produces the same block schema as hwpx_gt.py (paragraph / table / figure)
so both feed the same scorer.  hwp5html does not emit headers, footers or
page numbers, so those lists stay empty and a warning is recorded.

Convert first (needs network once for the wheel):
  uv run --no-project --python 3.12 --with pyhwp --with six \
      hwp5html --html FILE.hwp --output FILE.html
Then:
  hwp5_gt.py <file.html | dir> --out DIR
"""
from __future__ import annotations

import argparse
import html as htmlmod
import json
import re
import sys
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

XH = "{http://www.w3.org/1999/xhtml}"


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def classes(el: ET.Element) -> set[str]:
    return set((el.get("class") or "").split())


def norm_ws(s: str) -> str:
    return re.sub(r"[ \t　 \r]+", " ", s.replace("\n", " "))


class Extractor:
    def __init__(self) -> None:
        self.blocks: list[dict] = []
        self.warnings: Counter = Counter()

    # paragraph text: inline spans only; tables / shapes / images are deferred
    def para_text(self, p: ET.Element, objects: list[ET.Element]) -> str:
        parts: list[str] = []
        if p.text:
            parts.append(p.text)
        for child in p:
            name = local(child.tag)
            cls = classes(child)
            if name == "table" or "TableControl" in cls or "GShapeObjectControl" in cls or name == "img":
                objects.append(child)
            elif name == "br":
                parts.append("\n")
            else:
                parts.append(self.para_text(child, objects))
            if child.tail:
                parts.append(child.tail)
        return "".join(parts)

    def walk(self, el: ET.Element, sink: list[dict], in_textbox: bool = False) -> None:
        name = local(el.tag)
        cls = classes(el)
        if name == "p":
            objects: list[ET.Element] = []
            text = self.para_text(el, objects).replace("\r", "")
            if text.strip():
                b = {"type": "paragraph", "text": text, "section": 0}
                if in_textbox:
                    b["in_textbox"] = True
                sink.append(b)
            for obj in objects:
                self.walk_object(obj, sink, in_textbox)
        elif name == "table":
            self.emit_table(el, sink, in_textbox)
        elif name == "img":
            sink.append({"type": "figure", "ref": el.get("src"), "section": 0})
        elif "GShapeObjectControl" in cls or "TableControl" in cls:
            self.walk_object(el, sink, in_textbox)
        else:
            for child in el:
                self.walk(child, sink, in_textbox)

    def walk_object(self, el: ET.Element, sink: list[dict], in_textbox: bool) -> None:
        name = local(el.tag)
        cls = classes(el)
        if name == "table":
            self.emit_table(el, sink, in_textbox)
        elif name == "img":
            sink.append({"type": "figure", "ref": el.get("src"), "section": 0})
        elif "TableControl" in cls:
            for child in el:
                self.walk(child, sink, in_textbox)
        elif "GShapeObjectControl" in cls:
            has_text = any(local(x.tag) == "p" for x in el.iter())
            for child in el:
                self.walk(child, sink, in_textbox or has_text)
        else:
            for child in el:
                self.walk(child, sink, in_textbox)

    def emit_table(self, tbl: ET.Element, sink: list[dict], in_textbox: bool) -> None:
        cells: list[dict] = []
        occupied: set[tuple[int, int]] = set()
        nested = 0
        r = -1
        for tr in tbl.iter(XH + "tr"):
            # only this table's rows (skip rows of nested tables)
            if nearest_table(tr, tbl) is not tbl:
                continue
            r += 1
            c = 0
            for td in tr:
                if local(td.tag) not in ("td", "th"):
                    continue
                while (r, c) in occupied:
                    c += 1
                rs, cs = int(td.get("rowspan", "1") or 1), int(td.get("colspan", "1") or 1)
                inner: list[dict] = []
                for child in td:
                    self.walk(child, inner)
                lines: list[str] = []
                for b in inner:
                    if b["type"] == "table":
                        nested += 1
                        lines.extend(x["text"] for x in b["cells"] if x["text"])
                    elif b.get("text"):
                        lines.append(b["text"])
                cells.append({"row": r, "col": c, "rowspan": rs, "colspan": cs, "header": local(td.tag) == "th",
                              "lines": lines, "text": " ".join(norm_ws(l) for l in lines).strip()})
                for dr in range(rs):
                    for dc in range(cs):
                        occupied.add((r + dr, c + dc))
                c += cs
        nrows = r + 1
        ncols = max((x["col"] + x["colspan"] for x in cells), default=0)
        if nested:
            self.warnings["nested-table"] += nested
        block = {"type": "table", "rows": nrows, "cols": ncols, "cells": cells, "nested_tables": nested,
                 "section": 0, "html": table_html(cells, nrows),
                 "text": "\n".join(" | ".join(x["text"] for x in cells if x["row"] == rr) for rr in range(nrows))}
        if in_textbox:
            block["in_textbox"] = True
        sink.append(block)


_parent_cache: dict[int, ET.Element] = {}


def nearest_table(el: ET.Element, root_tbl: ET.Element) -> ET.Element | None:
    p = _parent_cache.get(id(el))
    while p is not None:
        if local(p.tag) == "table":
            return p
        p = _parent_cache.get(id(p))
    return None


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
            tds.append(f"<td{attrs}>{htmlmod.escape(c['text'], quote=False)}</td>")
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return "<table>" + "".join(rows) + "</table>"


def extract(path: Path) -> dict:
    root = ET.fromstring(path.read_bytes())
    _parent_cache.clear()
    for parent in root.iter():
        for child in parent:
            _parent_cache[id(child)] = parent
    body = root.find(XH + "body")
    ex = Extractor()
    ex.warnings["hwp5:no-header-footer"] += 1
    ex.walk(body if body is not None else root, ex.blocks)
    for i, b in enumerate(ex.blocks):
        b["id"] = i
    return {"source": path.name, "format": "hwp5", "title": None, "sections": 1,
            "counts": dict(Counter(b["type"] for b in ex.blocks)), "warnings": dict(ex.warnings),
            "page_numbers": [], "headers": [], "footers": [], "blocks": ex.blocks}


def to_markdown(doc: dict) -> str:
    out = []
    for b in doc["blocks"]:
        if b["type"] in ("paragraph", "caption"):
            lines = [norm_ws(l).strip() for l in b["text"].split("\n")]
            lines = [l for l in lines if l]
            if lines:
                out.append("\n".join(lines))
        elif b["type"] == "table":
            out.append(b["html"])
    return "\n\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    src = Path(args.src)
    files = sorted(src.glob("*.html")) if src.is_dir() else [src]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        doc = extract(f)
        stem = f.stem
        (out / f"{stem}.gt.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        (out / f"{stem}.gt.md").write_text(to_markdown(doc), encoding="utf-8")
        print(f"{stem[:60]:60s} {doc['counts']} warnings={doc['warnings']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
