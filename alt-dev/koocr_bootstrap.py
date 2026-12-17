#!/usr/bin/env python3
"""Paired page bootstrap, ALT vs bare model, KoOCR-Bench v2 (v3 weighted total).

Usage: python -I koocr_bootstrap.py ALT_PAGES.jsonl BARE_PAGES.jsonl [--resamples 10000] [--seed 0] [--json OUT.json]

Inputs are the per-page score dumps of score.sh (DUMP=...). Weights and the aggregation
re-implement scorer/koocr_total_v3.py (not imported: the dataset dir is untrusted):
 - a slice metric is the pooled mean of its per-page value lists (the scorer's own slice rows),
 - table slices use `teds`; text slices 1-cer; suneung2026 0.7*(1-cer)+0.3*mark_keep,
 - group = weighted mean of its slices, order = mean of slice `order` weighted by scorer n,
 - total = (sum w*slice + 0.10*order) / (sum w + 0.10).
Resampling: pages are drawn with replacement within each slice (same draws for both engines,
so the delta is paired); every slice metric, group and total is recomputed per resample.
"""
import argparse, collections, json, sys
import numpy as np

T, X = 0.50 / 0.44, 0.20 / 0.36
W = {
    "kostat_wide": (0.14 * T, "teds"),
    "tables": (0.12 * T, "teds"),
    "gwanbo_table": (0.12 * T, "cer"),
    "accounting_table": (0.06 * T, "teds"),
    "suneung2026": (0.10 * X, "cer"),
    "kdi_headings": (0.08 * X, "cer"),
    "user_real": (0.08 * X, "cer"),
    "patent_exp": (0.04 * X, "cer"),
    "drug_label": (0.04 * X, "cer"),
    "medical_form_synth": (0.02 * X, "cer"),
    "handwritten_owner20": (0.10, "cer"),
    "handwritten_rw11": (0.10, "cer"),
}
W_ORDER = 0.10
GROUPS = {
    "tables": ["kostat_wide", "tables", "gwanbo_table", "accounting_table"],
    "text": ["suneung2026", "kdi_headings", "user_real", "patent_exp", "drug_label", "medical_form_synth"],
    "hand": ["handwritten_owner20", "handwritten_rw11"],
}
GRID = ["kostat_wide", "tables", "accounting_table"]
KEYS = ["teds", "form", "content", "cer", "mark_keep", "order", "heading_recall"]
N_KEY = {"kdi_headings": "heading_recall", "suneung2026": "mark_keep"}  # slices whose scorer n counts sub-units


def load(path):
    """slice -> (ids, {key: (sum per page, count per page)})"""
    rows = collections.defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        assert "missing" not in r, f"missing page in {path}: {r.get('id')}"
        rows[r["slice"]].append(r)
    out = {}
    for sl, rs in rows.items():
        rs.sort(key=lambda r: r["id"])
        ids = [r["id"] for r in rs]
        d = {}
        for k in KEYS:
            s = np.array([sum(r.get(k, [])) for r in rs], float)
            c = np.array([len(r.get(k, [])) for r in rs], float)
            if c.sum():
                d[k] = (s, c)
        d["_pages"] = (np.zeros(len(rs)), np.ones(len(rs)))
        out[sl] = (ids, d)
    return out


def metrics(data, idx):
    """data: load() output; idx: slice -> int array (B, n) of page draws. Returns name -> (B,) array."""
    B = next(iter(idx.values())).shape[0]
    sl_val, sl_n, sl_ord, sl_form, sl_content = {}, {}, {}, {}, {}
    res = {}
    for sl, (_, d) in data.items():
        ix = idx[sl]
        mean = lambda k: d[k][0][ix].sum(1) / d[k][1][ix].sum(1)
        cnt = lambda k: d[k][1][ix].sum(1)
        kind = W[sl][1]
        if kind == "teds":
            v = mean("teds")
            sl_form[sl], sl_content[sl] = mean("form"), mean("content")
        elif sl == "suneung2026":
            v = 0.7 * (1 - mean("cer")) + 0.3 * mean("mark_keep")
        else:
            v = 1 - mean("cer")
        sl_val[sl] = v
        sl_n[sl] = cnt(N_KEY[sl]) if sl in N_KEY else cnt("_pages")
        if "order" in d:
            assert (cnt("order") > 0).all()
            sl_ord[sl] = mean("order")
    for sl, v in sl_val.items():
        res[sl] = v
    for g, names in GROUPS.items():
        ws = sum(W[s][0] for s in names)
        res["group:" + g] = sum(W[s][0] * sl_val[s] for s in names) / ws
    nsum = sum(sl_n[s] for s in sl_ord)
    order = sum(sl_n[s] * sl_ord[s] for s in sl_ord) / nsum
    res["group:order"] = order
    wsum = sum(w for w, _ in W.values()) + W_ORDER
    res["total"] = (sum(W[s][0] * sl_val[s] for s in W) + W_ORDER * order) / wsum
    gw = sum(W[s][0] for s in GRID)
    res["tbl_form"] = sum(W[s][0] * sl_form[s] for s in GRID) / gw
    res["tbl_text"] = sum(W[s][0] * sl_content[s] for s in GRID) / gw
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("alt"); ap.add_argument("bare")
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json")
    a = ap.parse_args()
    alt, bare = load(a.alt), load(a.bare)
    assert set(alt) == set(W) == set(bare), (sorted(alt), sorted(bare))
    for sl in W:
        assert alt[sl][0] == bare[sl][0], f"page ids differ in {sl}"
    point_idx = {sl: np.arange(len(alt[sl][0]))[None, :] for sl in W}
    pa, pb = metrics(alt, point_idx), metrics(bare, point_idx)
    rng = np.random.default_rng(a.seed)
    idx = {sl: rng.integers(0, len(alt[sl][0]), (a.resamples, len(alt[sl][0]))) for sl in W}
    ba, bb = metrics(alt, idx), metrics(bare, idx)
    names = list(W) + ["group:tables", "group:text", "group:hand", "group:order", "total", "tbl_form", "tbl_text"]
    out = {}
    for nm in names:
        d = ba[nm] - bb[nm]
        lo, hi = np.percentile(d, [2.5, 97.5])
        out[nm] = dict(
            alt=float(pa[nm][0]), bare=float(pb[nm][0]), delta=float(pa[nm][0] - pb[nm][0]),
            lo=float(lo), hi=float(hi), sig=bool(lo > 0 or hi < 0),
            pages=len(alt[nm][0]) if nm in W else None,
        )
    print("name\tkind\tpages\tALT\tbare\tdelta\tci_lo\tci_hi\tsig")
    for nm in names:
        o = out[nm]
        kind = "slice" if nm in W else ("group" if nm.startswith("group:") else "total" if nm == "total" else "tbl-part")
        print(f"{nm}\t{kind}\t{o['pages'] or ''}\t{o['alt']:.4f}\t{o['bare']:.4f}\t{o['delta']:+.4f}\t{o['lo']:+.4f}\t{o['hi']:+.4f}\t{'*' if o['sig'] else ''}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
