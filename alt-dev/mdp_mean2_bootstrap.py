#!/usr/bin/env python3
"""MDPBench KO: per-page mean of several runs (arm A) against the per-page mean of several runs (arm B).

Same logic as the score_tiis.sh mdp-alt-mean block (lines 79-104): page scores from mdp_bootstrap.page_scores
(the official calculate_scores.py functions), per-page mean over the runs of an arm, paired bootstrap over the
40 source documents (an original and its photographs are drawn together), 10,000 resamples, seed 0.
The only change is that arm A is also a multi-run mean; each arm-A run is also reported alone against arm B.

usage: .venv-mdp/bin/python -I alt-dev/mdp_mean2_bootstrap.py --a RUN [RUN ...] --b RUN [RUN ...] [--n 10000] [--seed 0]
"""
import argparse
import sys

sys.path.insert(0, "/home/ligs/LAI_ALT/bench-data/kobench")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mdp_bootstrap import page_scores, source_doc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--a", nargs="+", required=True)
ap.add_argument("--b", nargs="+", required=True)
ap.add_argument("--n", type=int, default=10000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

single = {n: page_scores(n) for n in args.a + args.b}
arm_a = pd.concat([single[n] for n in args.a], axis=1, join="inner").mean(axis=1)
arm_b = pd.concat([single[n] for n in args.b], axis=1, join="inner").mean(axis=1)
pages = sorted(set(arm_a.index) & set(arm_b.index))
docs = sorted({source_doc(p) for p in pages})
split = {"KO": pages, "Digit.": [p for p in pages if p == source_doc(p)], "Photo.": [p for p in pages if p != source_doc(p)]}
draws = np.random.default_rng(args.seed).integers(0, len(docs), size=(args.n, len(docs)))

print(f"{len(pages)} pages, {len(docs)} source documents, {args.n} resamples, seed {args.seed}")
print(f"arm A = per-page mean of {', '.join(args.a)}")
print(f"arm B = per-page mean of {', '.join(args.b)}")
print("score = official page mean x100; delta = row - arm B, 95% CI, * = CI excludes 0")


def row(label, s, base):
    cells = [f"{k} {100 * s[v].mean():.1f}" for k, v in split.items()]
    if base is not None:
        for k, ps in split.items():
            d = (s[ps] - base[ps]).groupby([source_doc(p) for p in ps])
            tot, cnt = d.sum().reindex(docs, fill_value=0).to_numpy(), d.size().reindex(docs, fill_value=0).to_numpy()
            boot = tot[draws].sum(1) / np.maximum(cnt[draws].sum(1), 1)
            lo, hi = np.percentile(boot, [2.5, 97.5]) * 100
            cells.append(f"d{k} {100 * tot.sum() / cnt.sum():+.1f} [{lo:+.1f},{hi:+.1f}]" + ("*" if lo > 0 or hi < 0 else ""))
    print(f"{label:28s} " + " | ".join(cells))


print("\n## single runs (no delta for arm B runs)")
for n in args.b:
    row(n, single[n], None)
for n in args.a:
    row(n, single[n], arm_b)
print("\n## means")
row("arm B mean", arm_b, None)
row("arm A mean", arm_a, arm_b)

print("\n## spread between arm A runs (max - min of run scores, x100)")
for k, v in split.items():
    vals = [100 * single[n][v].mean() for n in args.a]
    print(f"{k:7s} " + " / ".join(f"{x:.2f}" for x in vals) + f"  range {max(vals) - min(vals):.2f}  sd {np.std(vals, ddof=1):.2f}")
