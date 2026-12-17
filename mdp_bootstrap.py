#!/usr/bin/env python3
"""Paired bootstrap for MDPBench KO from the official per-page scores (CDM excluded).

The official scorer (tools/calculate_scores.py) gives each page the mean of the tasks present on it
(text block 1 - edit distance, mean table TEDS) and reports KO / Digit. / Photo. as page means. This script
rebuilds those page scores with the scorer's own functions, prints the three numbers so they can be checked
against the official output, and gives 95% CIs of (run - base) by resampling the 40 source documents
(an original and its three photographs are drawn together).

usage: .venv-mdp/bin/python -I mdp_bootstrap.py BASE RUN [RUN ...] [--b 10000] [--seed 0]
       names are evaluator result names: mocr/MDPBench/result/<name>_result
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MDP = Path(__file__).resolve().parents[1] / "mdpbench-ko" / "mocr" / "MDPBench"
sys.path.insert(0, str(MDP / "tools"))
from calculate_scores import (compute_present_tasks_overall, load_formula_scores_and_counts,  # noqa: E402
                              load_table_scores_and_counts, load_text_scores_and_counts)


def page_scores(name: str) -> pd.Series:
    """Per-page overall score of one run, built exactly as calculate_scores.main() does for the All split."""
    folder = MDP / "result" / f"{name}_result"
    if not folder.is_dir():
        sys.exit(f"no evaluator folder {folder}")
    kw = dict(result_folder=folder, ocr_prefix=folder.name, split_tag="All")
    text_s, n_text = load_text_scores_and_counts(**kw)
    formula_s, n_formula = load_formula_scores_and_counts(**kw)
    table_s, n_table = load_table_scores_and_counts(**kw, metric="TEDS")
    pages = pd.DataFrame()
    if not text_s.empty:
        pages = text_s.join(n_text, how="outer")
    if not formula_s.empty:
        pages = pages.join(formula_s, how="outer").join(n_formula, how="outer") if not pages.empty else formula_s.join(n_formula, how="outer")
    if not table_s.empty:
        pages = pages.join(table_s, how="outer").join(n_table, how="outer") if not pages.empty else table_s.join(n_table, how="outer")
    return compute_present_tasks_overall(pages, empty_policy="nan")["overall_i_scheme2"].dropna()


def source_doc(page_id: str) -> str:
    return re.match(r"^(ko_[a-z]+(?:_\d+)?)", page_id).group(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--b", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    scores = {n: page_scores(n) for n in a.names}
    base = a.names[0]
    pages = sorted(set.intersection(*(set(s.index) for s in scores.values())))
    dropped = {n: len(s) - len(pages) for n, s in scores.items() if len(s) != len(pages)}
    docs = sorted({source_doc(p) for p in pages})
    split = {"KO": pages, "Digit.": [p for p in pages if p == source_doc(p)], "Photo.": [p for p in pages if p != source_doc(p)]}
    rng = np.random.default_rng(a.seed)
    draws = rng.integers(0, len(docs), size=(a.b, len(docs)))

    print(f"{len(pages)} pages, {len(docs)} source documents, {a.b} resamples" + (f"; pages missing in some runs: {dropped}" if dropped else ""))
    print("score = official page mean x100 (check against calculate_scores.py); delta = run - " + base + ", 95% CI, * = CI excludes 0")
    for n in a.names:
        s = scores[n]
        cells = [f"{k} {100 * s[split[k]].mean():.1f}" for k in split]
        if n != base:
            for k, ps in split.items():
                d = (s[ps] - scores[base][ps]).groupby([source_doc(p) for p in ps])
                tot, cnt = d.sum().reindex(docs, fill_value=0).to_numpy(), d.size().reindex(docs, fill_value=0).to_numpy()
                boot = tot[draws].sum(1) / np.maximum(cnt[draws].sum(1), 1)
                lo, hi = np.percentile(boot, [2.5, 97.5]) * 100
                mid = 100 * tot.sum() / cnt.sum()
                cells.append(f"d{k} {mid:+.1f} [{lo:+.1f},{hi:+.1f}]" + ("*" if lo > 0 or hi < 0 else ""))
        print(f"{n:28s} " + " | ".join(cells))


if __name__ == "__main__":
    main()
