"""3-run mean comparison on korea.kr: per document, average each metric over a system's three runs, then a paired
document bootstrap of the mean difference (score.bootstrap_diff: 2,000 resamples, seed 0, NaN differences dropped,
as score.py does). Also per-run summary rows (score.summarize) and run-to-run spread (each repeat vs the first run).
Scoring is score.score_doc unchanged; score.py itself is not modified.
Usage (from kobench): python -I alt-dev/kk_mean_bootstrap.py --gt gt --exclude exclude-tiis.txt \
    --a NAME=DIR,DIR,DIR --b NAME=DIR,DIR,DIR [--workers 16]
The first DIR of each system is its "first run" for the spread section.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/ligs/LAI_ALT/bench-data/kobench")
from score import METRICS, bootstrap_diff, score_doc, summarize  # noqa: E402

CMP = ["unit_ned_w", "doc_ned", "teds", "teds_s", "recall3", "precision3", "space_f1"]


def score_dir(gt_dir: Path, pdir: Path, stems: list[str], workers: int) -> dict[str, dict]:
    jobs = [(s, str(gt_dir / f"{s}.gt.json"), str(pdir / f"{s}.md"), 2, "visual") for s in stems]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(score_doc, jobs, chunksize=2))
    return {r["stem"]: r for r in rows}


def doc_mean(runs: list[dict[str, dict]], stems: list[str], m: str) -> list[float]:
    out = []
    for s in stems:
        v = np.array([r[s][m] for r in runs], dtype=float)
        out.append(float(np.nanmean(v)) if (~np.isnan(v)).any() else float("nan"))
    return out


def fmt(name: str, n: int, a: list[float], b: list[float]) -> str:
    parts = []
    for m in CMP:
        d, lo, hi = bootstrap_diff(a[m], b[m])
        star = "*" if (lo > 0 or hi < 0) else " "
        parts.append(f"{m} {d:+.4f} [{lo:+.4f},{hi:+.4f}]{star}")
    return f"   {name} (n={n}): " + " | ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--exclude")
    ap.add_argument("--a", required=True, help="baseline NAME=DIR1,DIR2,DIR3")
    ap.add_argument("--b", required=True, help="system NAME=DIR1,DIR2,DIR3")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    gt_dir = Path(args.gt)
    excluded = set()
    if args.exclude:
        excluded = {l.strip() for l in Path(args.exclude).read_text(encoding="utf-8").splitlines()
                    if l.strip() and not l.startswith("#")}
    systems = []
    for spec in (args.a, args.b):
        name, dirs = spec.split("=", 1)
        systems.append((name, [Path(d) for d in dirs.split(",")]))
    stems = [p.name[:-len(".gt.json")] for p in sorted(gt_dir.glob("*.gt.json"))]
    stems = [s for s in stems if s not in excluded]
    for _, dirs in systems:
        for d in dirs:
            missing = [s for s in stems if not (d / f"{s}.md").exists()]
            assert not missing, f"{d}: missing {missing}"
    n = len(stems)

    scored = {}
    print(f"== per-run rows (score.summarize; n={n} documents each)")
    for name, dirs in systems:
        scored[name] = []
        for i, d in enumerate(dirs, 1):
            r = score_dir(gt_dir, d, stems, args.workers)
            scored[name].append(r)
            s = summarize([r[x] for x in stems])
            print(f"   {name} run{i} (n={s['docs']}) {d}")
            print("      " + "  ".join(f"{m}={s[m]:.4f}" for m in METRICS)
                  + f"  teds_pooled={s['teds_pooled']:.4f} teds_s_pooled={s['teds_s_pooled']:.4f}")

    means = {name: {m: doc_mean(scored[name], stems, m) for m in CMP} for name, _ in systems}
    (an, _), (bn, _) = systems
    print(f"\n== 3-run means (per document mean over 3 runs, then mean over documents; n={n})")
    for name, _ in systems:
        print(f"   {name} (n={n}): " + "  ".join(f"{m}={np.nanmean(means[name][m]):.4f}" for m in CMP))
    print(f"\n== paired document bootstrap 95% CI of 3-run mean difference ({bn} - {an}), 2,000 resamples, seed 0")
    print(fmt(f"{bn} - {an}", n, means[an], means[bn]))

    print("\n== run-to-run spread: each repeat vs the first run of the same system (paired bootstrap, per-document)")
    for name, _ in systems:
        first = {m: [scored[name][0][s][m] for s in stems] for m in CMP}
        for i in range(1, len(scored[name])):
            rep = {m: [scored[name][i][s][m] for s in stems] for m in CMP}
            print(fmt(f"{name} run{i + 1} - run1", n, first, rep))


if __name__ == "__main__":
    main()
