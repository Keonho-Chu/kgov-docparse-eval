"""Paired document bootstrap of teds_pooled (table-weighted TEDS) for score.py runs.

score.py bootstraps per-document means only; teds_pooled is a ratio over all matched-or-not GT data tables,
so this resamples documents (with replacement, 2,000 resamples, seed 0, same n and docs as score.py) and
recomputes pooled TEDS for both runs on each resample. Per-document table scores come from score.score_doc,
i.e. the same scoring as score.py.
Usage: python -I kk_pooled_bootstrap.py --gt gt --exclude exclude-tiis.txt --base NAME=DIR --pred NAME=DIR [--workers 16]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/ligs/LAI_ALT/bench-data/kobench")
from score import score_doc  # noqa: E402


def table_scores(gt_dir: Path, pdir: Path, stems: list[str], workers: int) -> dict[str, tuple[list[float], list[float]]]:
    jobs = [(s, str(gt_dir / f"{s}.gt.json"), str(pdir / f"{s}.md"), 2, "visual") for s in stems]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(score_doc, jobs, chunksize=2))
    return {r["stem"]: (r["_teds_list"], r["_teds_s_list"]) for r in rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--exclude")
    ap.add_argument("--base", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--b", type=int, default=2000)
    a = ap.parse_args()
    gt_dir = Path(a.gt)
    excluded = set()
    if a.exclude:
        excluded = {l.strip() for l in Path(a.exclude).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}
    (bn, bdir), (pn, pdir) = a.base.split("=", 1), a.pred.split("=", 1)
    stems = [p.name[:-len(".gt.json")] for p in sorted(gt_dir.glob("*.gt.json"))]
    stems = [s for s in stems if s not in excluded and (Path(bdir) / f"{s}.md").exists() and (Path(pdir) / f"{s}.md").exists()]
    A = table_scores(gt_dir, Path(bdir), stems, a.workers)
    B = table_scores(gt_dir, Path(pdir), stems, a.workers)
    print(f"== paired document bootstrap of pooled TEDS ({pn} - {bn}), n={len(stems)} documents, {a.b} resamples, seed 0")
    for k, label in ((0, "teds_pooled"), (1, "teds_s_pooled")):
        ntab = np.array([len(A[s][k]) for s in stems], dtype=float)
        sa = np.array([sum(A[s][k]) for s in stems])
        sb = np.array([sum(B[s][k]) for s in stems])
        assert (ntab == np.array([len(B[s][k]) for s in stems])).all()
        d = sb.sum() / ntab.sum() - sa.sum() / ntab.sum()
        idx = np.random.default_rng(0).integers(0, len(stems), size=(a.b, len(stems)))
        nt = ntab[idx].sum(axis=1)
        ds = (sb[idx].sum(axis=1) - sa[idx].sum(axis=1)) / nt
        lo, hi = np.percentile(ds, [2.5, 97.5])
        star = "*" if (lo > 0 or hi < 0) else " "
        print(f"   {pn} (tables={int(ntab.sum())}): {label} {sa.sum() / ntab.sum():.4f} -> {sb.sum() / ntab.sum():.4f}  "
              f"{d:+.4f} [{lo:+.4f},{hi:+.4f}]{star}")


if __name__ == "__main__":
    main()
