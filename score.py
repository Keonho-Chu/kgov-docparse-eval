#!/usr/bin/env python3
"""kobench scorer — Korean document parsing against HWPX-derived ground truth.

Metrics per document (OmniDocBench/MDPBench lineage, document level):
  unit_ned_w  char-weighted normalized edit distance of GT text units (paragraph
              lines, captions, rows of layout tables; data-table rows are left
              to TEDS) against their best-matching predicted unit; unmatched GT
              units count 1.0                                (lower is better)
  order_edit  normalized edit distance between the GT order of matched units and
              the order in which the prediction emits them (lower is better)
  teds        TEDS of GT data tables (>= 2x2) vs matched predicted tables,
              unmatched = 0; teds_s = structure only        (higher is better)
  doc_ned     whole-document normalized edit distance (whitespace removed)
  recall3 / precision3   character-trigram containment (whitespace, punctuation
              ignored): GT covered by prediction / prediction covered by GT,
              over the text units above (data-table rows excluded)
  recall3_all / precision3_all   the same containment over all text, data-table
              rows included (2026-10-29)
  space_f1    multiset F1 of whitespace-separated tokens (spacing-sensitive)

Prediction lines equal to a GT running header/footer or looking like a page
number are dropped first (reported as dropped_*).

Usage:
  score.py --gt gt/ --pred NAME=DIR [--pred NAME=DIR ...] --out results/
           [--exclude exclude.txt] [--min-table 2] [--table-view visual|logical] [--workers 8] [--limit N]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predparse import gt_units, is_data_table, norm_text, parse_markdown  # noqa: E402
from teds import TEDS  # noqa: E402

NOT_TEXT = re.compile(r"[^0-9a-z가-힣]")


def tight(s: str) -> str:
    return NOT_TEXT.sub("", s.lower())


def wsfree(s: str) -> str:
    return re.sub(r"\s+", "", s.lower())


def grams(s: str, n: int = 3) -> Counter:
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def contain(a: Counter, b: Counter) -> float:
    tot = sum(a.values())
    return float("nan") if not tot else sum(min(c, b.get(g, 0)) for g, c in a.items()) / tot


def dice(a: Counter, b: Counter) -> float:
    ta, tb = sum(a.values()), sum(b.values())
    if not ta or not tb:
        return 0.0
    return 2 * sum(min(c, b.get(g, 0)) for g, c in a.items()) / (ta + tb)


def greedy_match(scores: np.ndarray, threshold: float) -> dict[int, int]:
    """one-to-one assignment, highest score first. scores: gt x pred."""
    if scores.size == 0:
        return {}
    pairs = np.argwhere(scores >= threshold)
    order = np.argsort(-scores[pairs[:, 0], pairs[:, 1]], kind="stable")
    used_g, used_p, out = set(), set(), {}
    for k in order:
        g, p = int(pairs[k, 0]), int(pairs[k, 1])
        if g in used_g or p in used_p:
            continue
        used_g.add(g)
        used_p.add(p)
        out[g] = p
    return out


def match_units(g_ws: list[str], p_ws: list[str], min_ratio: float = 40.0, window: int = 3
                ) -> tuple[list[float], list[int | None], int]:
    """Segmentation-tolerant unit matching (in the spirit of OmniDocBench's
    quick_match). 1) greedy one-to-one by fuzz.ratio; 2) a GT unit may instead
    take a run of up to `window` consecutive predicted units (the prediction
    split a paragraph); 3) a predicted unit may cover a run of consecutive GT
    units (the prediction merged paragraphs) — each covered GT unit then gets
    the run's distance. Returns (ned per GT unit, first predicted index per GT
    unit or None, number of merged matches)."""
    n_g, n_p = len(g_ws), len(p_ws)
    neds = [1.0] * n_g
    first: list[int | None] = [None] * n_g
    if not n_g or not n_p:
        return neds, first, 0
    scores = process.cdist(g_ws, p_ws, scorer=fuzz.ratio, workers=1)
    m = greedy_match(scores, min_ratio)
    owner: dict[int, int] = {}  # pred index -> gt index
    for gi, pi in m.items():
        neds[gi] = Levenshtein.normalized_distance(g_ws[gi], p_ws[pi])
        first[gi] = pi
        owner[pi] = gi
    merged = 0

    def free(pi: int, gi: int) -> bool:
        return owner.get(pi, gi) == gi

    # 2) prediction split a GT unit: concatenate consecutive pred units
    for gi in range(n_g):
        if neds[gi] <= 0.15:
            continue
        anchor = first[gi]
        if anchor is None:
            best = int(np.argmax(scores[gi]))
            if scores[gi, best] < 20:
                continue
            anchor = best
        best_ned, best_span = neds[gi], None
        for a in range(0, window):
            for b in range(0, window):
                lo, hi = anchor - a, anchor + b
                if lo < 0 or hi >= n_p or (a == 0 and b == 0):
                    continue
                if not all(free(pi, gi) for pi in range(lo, hi + 1)):
                    continue
                cat = "".join(p_ws[lo:hi + 1])
                d = Levenshtein.normalized_distance(g_ws[gi], cat)
                if d < best_ned - 0.05:
                    best_ned, best_span = d, (lo, hi)
        if best_span:
            lo, hi = best_span
            if first[gi] is not None and not (lo <= first[gi] <= hi):
                owner.pop(first[gi], None)
            for pi in range(lo, hi + 1):
                owner[pi] = gi
            neds[gi], first[gi] = best_ned, lo
            merged += 1

    # 3) prediction merged GT units: one pred unit covers consecutive GT units
    for pi in range(n_p):
        gi0 = owner.get(pi)
        if gi0 is None:
            col = scores[:, pi]
            gi0 = int(np.argmax(col))
            if col[gi0] < 20:
                continue
        if neds[gi0] <= 0.15 and first[gi0] == pi:
            continue
        best_ned, best_span = neds[gi0], None
        for a in range(0, window):
            for b in range(0, window):
                lo, hi = gi0 - a, gi0 + b
                if lo < 0 or hi >= n_g or (a == 0 and b == 0):
                    continue
                if not all(first[g] is None or first[g] == pi for g in range(lo, hi + 1)):
                    continue
                cat = "".join(g_ws[lo:hi + 1])
                d = Levenshtein.normalized_distance(cat, p_ws[pi])
                ref = max(neds[g] for g in range(lo, hi + 1))
                if d < ref - 0.05:
                    best_ned, best_span = d, (lo, hi)
        if best_span:
            lo, hi = best_span
            for g in range(lo, hi + 1):
                neds[g], first[g] = best_ned, pi
            owner[pi] = lo
            merged += 1
    return neds, first, merged


def score_doc(args: tuple) -> dict:
    stem, gt_path, pred_path, min_table, view = args
    doc = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    g_units, g_tables = gt_units(doc, view)
    drop = set()
    for h in doc.get("headers", []) + doc.get("footers", []):
        for line in h["text"].split("\n"):
            t = norm_text(line)
            if t:
                drop.add(t)
    pred = parse_markdown(Path(pred_path).read_text(encoding="utf-8"), drop)
    p_units, p_tables = pred["units"], pred["tables"]
    # rows of data tables are scored by TEDS only (OmniDocBench convention);
    # rows of layout tables (title boxes, header strips) stay text units
    g_units_all, p_units_all = g_units, p_units
    g_units = [u for u in g_units if u["table"] is None or not is_data_table(g_tables[u["table"]], min_table)]
    p_units = [u for u in p_units if u["table"] is None or not is_data_table(p_tables[u["table"]], min_table)]
    row: dict = {"stem": stem, "gt_units": len(g_units), "pred_units": len(p_units),
                 "dropped_pagenum": pred["dropped"]["pagenum"], "dropped_header_footer": pred["dropped"]["header_footer"]}

    # ---- text units
    g_ws = [wsfree(u["text"]) for u in g_units]
    p_ws = [wsfree(u["text"]) for u in p_units]
    neds, first_pred, n_merged = match_units(g_ws, p_ws)
    weights = [max(len(g), 1) for g in g_ws]
    row["matched_units"] = sum(1 for p in first_pred if p is not None)
    row["merged_matches"] = n_merged
    row["unit_ned"] = statistics.fmean(neds) if neds else float("nan")
    row["unit_ned_w"] = float(np.average(neds, weights=weights)) if neds else float("nan")
    pairs = [(p, gi) for gi, p in enumerate(first_pred) if p is not None]
    if pairs:
        seq = [gi for _, gi in sorted(pairs)]
        row["order_edit"] = Levenshtein.normalized_distance(seq, sorted(seq))
    else:
        row["order_edit"] = 1.0

    # ---- whole document
    g_all = wsfree("\n".join(u["text"] for u in g_units))
    p_all = wsfree("\n".join(u["text"] for u in p_units))
    row["doc_ned"] = Levenshtein.normalized_distance(g_all, p_all) if g_all or p_all else float("nan")
    gg, pg = grams(tight(g_all)), grams(tight(p_all))
    row["recall3"] = contain(gg, pg)
    row["precision3"] = contain(pg, gg)
    gt_tok = Counter(t for u in g_units for t in u["text"].lower().split())
    pr_tok = Counter(t for u in p_units for t in u["text"].lower().split())
    inter = sum(min(c, pr_tok.get(t, 0)) for t, c in gt_tok.items())
    row["space_f1"] = (2 * inter / (sum(gt_tok.values()) + sum(pr_tok.values()))) if (gt_tok or pr_tok) else float("nan")
    row["gt_chars"] = len(g_all)
    row["pred_chars"] = len(p_all)
    g_full = wsfree("\n".join(u["text"] for u in g_units_all))
    p_full = wsfree("\n".join(u["text"] for u in p_units_all))
    ga, pa = grams(tight(g_full)), grams(tight(p_full))
    row["recall3_all"] = contain(ga, pa)
    row["precision3_all"] = contain(pa, ga)
    row["gt_chars_all"] = len(g_full)

    # ---- tables
    data_idx = [i for i, t in enumerate(g_tables) if is_data_table(t, min_table)]
    row["gt_tables"] = len(data_idx)
    row["pred_tables"] = len(p_tables)
    teds_vals, teds_s_vals = [], []
    matched_t = 0
    if data_idx and p_tables:
        g_sig = [grams(tight(" ".join(c["text"] for c in g_tables[i]["cells"]))) for i in data_idx]
        p_sig = [grams(tight(" ".join(c["text"] for c in t["cells"]))) for t in p_tables]
        sim = np.array([[dice(a, b) for b in p_sig] for a in g_sig])
        tm = greedy_match(sim, 0.2)
        ev, ev_s = TEDS(), TEDS(structure_only=True)
        for k, gi in enumerate(data_idx):
            if k in tm:
                matched_t += 1
                teds_vals.append(ev.evaluate(p_tables[tm[k]]["html"], g_tables[gi]["html"]))
                teds_s_vals.append(ev_s.evaluate(p_tables[tm[k]]["html"], g_tables[gi]["html"]))
            else:
                teds_vals.append(0.0)
                teds_s_vals.append(0.0)
        row["pred_tables_unmatched"] = sum(1 for j, t in enumerate(p_tables) if j not in tm.values() and is_data_table(t, min_table))
    else:
        teds_vals = [0.0] * len(data_idx)
        teds_s_vals = [0.0] * len(data_idx)
        row["pred_tables_unmatched"] = sum(1 for t in p_tables if is_data_table(t, min_table))
    row["matched_tables"] = matched_t
    row["teds"] = statistics.fmean(teds_vals) if teds_vals else float("nan")
    row["teds_s"] = statistics.fmean(teds_s_vals) if teds_s_vals else float("nan")
    row["_teds_list"] = teds_vals
    row["_teds_s_list"] = teds_s_vals
    return row


METRICS = ["unit_ned_w", "unit_ned", "order_edit", "teds", "teds_s", "doc_ned", "recall3", "precision3", "space_f1",
           "recall3_all", "precision3_all"]
LOWER_BETTER = {"unit_ned_w", "unit_ned", "order_edit", "doc_ned"}


def summarize(rows: list[dict]) -> dict:
    out = {"docs": len(rows)}
    for m in METRICS:
        vals = [r[m] for r in rows if r.get(m) == r.get(m)]
        out[m] = statistics.fmean(vals) if vals else float("nan")
    pooled = [v for r in rows for v in r["_teds_list"]]
    pooled_s = [v for r in rows for v in r["_teds_s_list"]]
    out["teds_pooled"] = statistics.fmean(pooled) if pooled else float("nan")
    out["teds_s_pooled"] = statistics.fmean(pooled_s) if pooled_s else float("nan")
    out["tables"] = len(pooled)
    out["matched_tables"] = sum(r["matched_tables"] for r in rows)
    out["matched_units"] = sum(r["matched_units"] for r in rows)
    out["gt_units"] = sum(r["gt_units"] for r in rows)
    out["dropped_pagenum"] = sum(r["dropped_pagenum"] for r in rows)
    out["dropped_header_footer"] = sum(r["dropped_header_footer"] for r in rows)
    return out


def bootstrap_diff(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    d = np.array(b) - np.array(a)
    d = d[~np.isnan(d)]
    if d.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(d, d.size, replace=True).mean() for _ in range(n)])
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", action="append", required=True, help="NAME=DIR (markdown per <stem>.md)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", help="file with one stem per line")
    ap.add_argument("--min-table", type=int, default=2)
    ap.add_argument("--table-view", choices=["visual", "logical"], default="visual",
                    help="GT table cells: border-merged boxes (visual) or the HWPX grid (logical)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    gt_dir, out = Path(args.gt), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    excluded = set()
    if args.exclude:
        excluded = {l.strip() for l in Path(args.exclude).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}
    stems = [p.name[:-len(".gt.json")] for p in sorted(gt_dir.glob("*.gt.json"))]
    stems = [s for s in stems if s not in excluded]
    if args.limit:
        stems = stems[:args.limit]

    runs: dict[str, list[dict]] = {}
    for spec in args.pred:
        name, pdir = spec.split("=", 1)
        pdir = Path(pdir)
        jobs, missing = [], []
        for s in stems:
            pp = pdir / f"{s}.md"
            if pp.exists():
                jobs.append((s, str(gt_dir / f"{s}.gt.json"), str(pp), args.min_table, args.table_view))
            else:
                missing.append(s)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(score_doc, jobs, chunksize=2))
        runs[name] = rows
        keys = [k for k in rows[0] if not k.startswith("_")] if rows else []
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith("_")})
        s = summarize(rows)
        s["missing"] = len(missing)
        print(f"== {name}: docs={s['docs']} missing={len(missing)} tables={s['tables']} matched_tables={s['matched_tables']} "
              f"units={s['matched_units']}/{s['gt_units']} dropped(pagenum={s['dropped_pagenum']}, hdr/ftr={s['dropped_header_footer']})")
        print("   " + "  ".join(f"{m}={s[m]:.4f}" for m in METRICS) + f"  teds_pooled={s['teds_pooled']:.4f} teds_s_pooled={s['teds_s_pooled']:.4f}")
        (out / f"{name}.summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")

    names = list(runs)
    if len(names) > 1:
        base = names[0]
        print(f"\n== paired bootstrap 95% CI of (run − {base}), per-document")
        for name in names[1:]:
            common = sorted(set(r["stem"] for r in runs[base]) & set(r["stem"] for r in runs[name]))
            A = {r["stem"]: r for r in runs[base]}
            B = {r["stem"]: r for r in runs[name]}
            parts = []
            for m in ["unit_ned_w", "order_edit", "teds", "doc_ned", "recall3", "precision3", "space_f1", "teds_s",
                      "recall3_all", "precision3_all"]:
                d, lo, hi = bootstrap_diff([A[s][m] for s in common], [B[s][m] for s in common])
                star = "*" if (lo > 0 or hi < 0) else " "
                parts.append(f"{m} {d:+.4f} [{lo:+.4f},{hi:+.4f}]{star}")
            print(f"   {name} (n={len(common)}): " + " | ".join(parts))


if __name__ == "__main__":
    main()
