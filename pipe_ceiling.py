#!/usr/bin/env python3
"""TEDS ceiling of Markdown pipe tables on the korea.kr ground truth (review 3, 2026-11-01).

A GitHub-flavoured pipe table cannot express merged cells. This scores a perfect pipe-table transcription of every data
table against its ground truth: the grid is copied cell by cell, a merged cell's text goes to its top-left cell and the
cells it covers stay empty, as score.py's parser reads a pipe table (predparse.finish_table). Per-document means follow
Table 3; pooled means weight every table equally. Writes results/tiis/pipe-ceiling.log.
usage: .venv/bin/python -I pipe_ceiling.py
"""
import json
import statistics
import sys
from pathlib import Path

K = Path(__file__).resolve().parent
sys.path.insert(0, str(K))   # -I leaves the script folder off sys.path
from predparse import finish_table, gt_units, is_data_table  # noqa: E402
from teds import TEDS  # noqa: E402


def main():
    excl = {l.strip() for l in (K / "exclude-tiis.txt").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}
    teds, teds_s = TEDS(), TEDS(structure_only=True)
    tables, per_doc, spans = [], [], 0
    for p in sorted((K / "gt").glob("*.gt.json")):
        if p.name[:-len(".gt.json")] in excl:
            continue
        doc = []
        for t in gt_units(json.loads(p.read_text(encoding="utf-8")), "visual")[1]:
            if not is_data_table(t, 2):
                continue
            spans += any(c["rowspan"] > 1 or c["colspan"] > 1 for c in t["cells"])
            grid = {(c["row"], c["col"]): c["text"] for c in t["cells"]}
            pipe = finish_table([{"row": r, "col": c, "rowspan": 1, "colspan": 1, "text": grid.get((r, c), "")}
                                 for r in range(t["rows"]) for c in range(t["cols"])], t["rows"])
            doc.append((teds.evaluate(pipe["html"], t["html"]), teds_s.evaluate(pipe["html"], t["html"])))
        if doc:
            tables += doc
            per_doc.append(tuple(statistics.fmean(x) for x in zip(*doc)))
    mean = lambda rows, i: statistics.fmean(r[i] for r in rows)
    out = (f"korea.kr data tables {len(tables)} in {len(per_doc)} documents, {spans} with a merged cell\n"
           f"perfect pipe table: per-document TEDS {mean(per_doc, 0):.3f} TEDS-S {mean(per_doc, 1):.3f}; "
           f"pooled TEDS {mean(tables, 0):.3f} TEDS-S {mean(tables, 1):.3f}\n")
    (K / "results/tiis/pipe-ceiling.log").write_text(out, encoding="utf-8")
    print(out, end="")


if __name__ == "__main__":
    main()
