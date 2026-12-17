#!/usr/bin/env python3
"""Throughput and GPU time of the frozen ALT 2.5 runs, estimated from their existing logs (no new model calls).

For each run directory under results/engines/: wall time = last minus first timestamp in vlm.log; pages from
run.stdout line 1; per-item parse_s from runs.jsonl. GPU-hours = wall hours x 2 (Qwen3.8-27B on 2 x A100 80 GB).
The runs shared the server with sibling runs (alt-dev/final-kk.md: 59-65 running / 48-72 waiting requests,
KV cache 99.7%), so the figures are upper bounds on ALT's own cost, not isolated measurements.
usage: .venv/bin/python -I alt-dev/latency_alt25.py > results/tiis/alt25-latency.log
"""
import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

E = Path(__file__).resolve().parent.parent / "results" / "engines"
RUNS = ["alt25-kk", "alt25-kk-rep2", "alt25-kk-rep3", "alt25-kk-scan", "alt25-mdp", "alt25-mdp-rep2", "alt25-mdp-rep3"]
GPUS = 2
TS = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)")


def wall_seconds(log: Path) -> float:
    stamps = [m.group(1) for line in log.read_text(encoding="utf-8", errors="replace").splitlines() if (m := TS.match(line))]
    fmt = "%Y-%m-%d %H:%M:%S.%f"
    return (datetime.strptime(stamps[-1], fmt) - datetime.strptime(stamps[0], fmt)).total_seconds()


def main():
    print("# " + " ".join(sys.argv), "| ALT 2.5 throughput from existing logs (upper bounds: shared, saturated server)")
    print("run\tpages\titem_conc\twall_s\tpages_per_h\tA100_h_per_1000_pages\tmedian_parse_s_per_page\tfailed_pages")
    for name in RUNS:
        d = E / name
        if not (d / "vlm.log").exists():
            print(f"{name}\tmissing")
            continue
        head = json.loads((d / "run.stdout").read_text(encoding="utf-8").splitlines()[0])
        rows = [json.loads(l) for l in (d / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        pages = head["pages"]
        wall = wall_seconds(d / "vlm.log")
        per_page = statistics.median(r["parse_s"] / len(r["pages"]) for r in rows if r.get("pages"))
        failed = sum(len(r.get("failed") or []) for r in rows)
        print(f"{name}\t{pages}\t{head.get('item_conc')}\t{wall:.0f}\t{pages / wall * 3600:.0f}\t"
              f"{wall / 3600 * GPUS / pages * 1000:.2f}\t{per_page:.1f}\t{failed}")


if __name__ == "__main__":
    main()
