#!/usr/bin/env python3
"""Clustered paired bootstrap for KoOCR-Bench v2, reusing alt-dev/koocr_bootstrap.py aggregation.

Usage: python -I koocr_bootstrap_cluster.py ALT_PAGES.jsonl BARE_PAGES.jsonl MANIFEST.jsonl [--resamples 10000] [--seed 0]

Clusters: a page's cluster is its manifest `source` with a trailing page marker (" pN ...", "_pN") removed,
so pages of one source document are drawn together. Duplicated images (same `image` path in two slices)
share a cluster by construction (union-find on source key and image path).
Strata: each slice is a stratum, except the two handwriting slices, which form one stratum so that the
duplicated handwriting images (rw11 <-> owner20) are drawn together. Within each stratum, clusters are
drawn with replacement (count fixed = number of clusters in the stratum); a page's weight is the number
of times its cluster was drawn. Point estimates are unchanged (all weights 1).
"""
import argparse, json, re, sys
import numpy as np

sys.path.insert(0, "/home/ligs/LAI_ALT/bench-data/kobench/alt-dev")
import koocr_bootstrap as kb  # trusted project code; nothing is imported from the dataset dir


def cluster_key(src):
    s = re.sub(r"\s+p\d+\b.*$", "", src)
    return re.sub(r"_p\d+$", "", s)


def weighted_metrics(data, wts):
    """Same aggregation as kb.metrics, with page weights wts[slice] of shape (B, n) instead of index draws."""
    sl_val, sl_n, sl_ord, sl_form, sl_content = {}, {}, {}, {}, {}
    for sl, (_, d) in data.items():
        w = wts[sl]
        mean = lambda k: (w @ d[k][0]) / (w @ d[k][1])
        cnt = lambda k: w @ d[k][1]
        if kb.W[sl][1] == "teds":
            v = mean("teds"); sl_form[sl], sl_content[sl] = mean("form"), mean("content")
        elif sl == "suneung2026":
            v = 0.7 * (1 - mean("cer")) + 0.3 * mean("mark_keep")
        else:
            v = 1 - mean("cer")
        sl_val[sl] = v
        sl_n[sl] = cnt(kb.N_KEY[sl]) if sl in kb.N_KEY else cnt("_pages")
        if "order" in d:
            sl_ord[sl] = mean("order")
    res = dict(sl_val)
    for g, names in kb.GROUPS.items():
        ws = sum(kb.W[s][0] for s in names)
        res["group:" + g] = sum(kb.W[s][0] * sl_val[s] for s in names) / ws
    nsum = sum(sl_n[s] for s in sl_ord)
    order = sum(sl_n[s] * sl_ord[s] for s in sl_ord) / nsum
    res["group:order"] = order
    wsum = sum(w for w, _ in kb.W.values()) + kb.W_ORDER
    res["total"] = (sum(kb.W[s][0] * sl_val[s] for s in kb.W) + kb.W_ORDER * order) / wsum
    gw = sum(kb.W[s][0] for s in kb.GRID)
    res["tbl_form"] = sum(kb.W[s][0] * sl_form[s] for s in kb.GRID) / gw
    res["tbl_text"] = sum(kb.W[s][0] * sl_content[s] for s in kb.GRID) / gw
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("alt"); ap.add_argument("bare"); ap.add_argument("manifest")
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cluster", action="store_true",
                    help="check mode: every page its own cluster, every slice its own stratum (= koocr_bootstrap.py draws)")
    a = ap.parse_args()
    alt, bare = kb.load(a.alt), kb.load(a.bare)
    for sl in kb.W:
        assert alt[sl][0] == bare[sl][0]
    man = {}
    for line in open(a.manifest):
        r = json.loads(line); man[r["id"]] = r
    # union-find over page ids: same cluster key or same image path
    parent = {}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(x, y):
        parent[find(x)] = find(y)
    by_key = {}
    for sl in kb.W:
        for pid in alt[sl][0]:
            parent[pid] = pid
            r = man[pid]
            for k in (() if a.no_cluster else ("src:" + r["slice"] + ":" + cluster_key(r["source"]), "img:" + r["image"])):
                if k in by_key: union(pid, by_key[k])
                else: by_key[k] = pid
    stratum = lambda sl: "hand" if sl.startswith("handwritten") and not a.no_cluster else sl
    strata = {}
    for sl in kb.W:
        for j, pid in enumerate(alt[sl][0]):
            strata.setdefault(stratum(sl), {}).setdefault(find(pid), []).append((sl, j))
    rng = np.random.default_rng(a.seed)
    B = a.resamples
    wts = {sl: np.zeros((B, len(alt[sl][0]))) for sl in kb.W}
    print("stratum\tclusters\tpages", file=sys.stderr)
    for st, cl in strata.items():
        keys = list(cl)
        print(f"{st}\t{len(keys)}\t{sum(len(v) for v in cl.values())}", file=sys.stderr)
        draws = rng.integers(0, len(keys), (B, len(keys)))
        counts = np.stack([np.bincount(row, minlength=len(keys)) for row in draws])  # (B, K)
        for ci, k in enumerate(keys):
            for sl, j in cl[k]:
                wts[sl][:, j] += counts[:, ci]
    ones = {sl: np.ones((1, len(alt[sl][0]))) for sl in kb.W}
    pa, pb = weighted_metrics(alt, ones), weighted_metrics(bare, ones)
    ba, bb = weighted_metrics(alt, wts), weighted_metrics(bare, wts)
    names = list(kb.W) + ["group:tables", "group:text", "group:hand", "group:order", "total", "tbl_form", "tbl_text"]
    print("name\tALT\tbare\tdelta\tci_lo\tci_hi\tsig")
    for nm in names:
        d = ba[nm] - bb[nm]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        dl = float(pa[nm][0] - pb[nm][0])
        print(f"{nm}\t{pa[nm][0]:.4f}\t{pb[nm][0]:.4f}\t{dl:+.4f}\t{lo:+.4f}\t{hi:+.4f}\t{'*' if lo > 0 or hi < 0 else ''}")


if __name__ == "__main__":
    main()
