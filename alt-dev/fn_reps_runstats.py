"""Per-run failure and thinking-off counts for the Flash-Next repeats (fn-reps.md).

Counts follow final-fn.md: docs/raw files, doc errors and failed pages from runs.jsonl, docs that needed the
document retry pass (retry_passes > 0), vlm.log retry lines (truncation growth, reasoning-leak guard, failed
attempts split into client timeouts and other errors), empty outputs, files changed by padding, raw files with
a backtick page marker. Thinking-off: requests-all.jsonl (one line per chat/completions response, written by
/tmp/alt-fn-reps-wrap.py; absent for the first runs, which only have requests-sample.jsonl).
usage: python3 -I fn_reps_runstats.py RUN [RUN ...]   (RUN = directory name under results/engines)
"""
import json
import re
import sys
from pathlib import Path

E = Path("/home/ligs/LAI_ALT/bench-data/kobench/results/engines")
print("| run | docs / raw files | doc errors | failed pages in final output | docs with retry pass | truncation growth retries "
      "| reasoning-leak guard retries | failed attempts (timeout / other) | empty outputs | changed by padding | raw files with `` `[Page `` |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
think = []
for name in sys.argv[1:]:
    d = E / name
    rows = [json.loads(l) for l in (d / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = {r["id"] for r in rows}
    raw = sorted((d / "raw").glob("*.md"))
    errors = [r["id"] for r in rows if "error" in r]
    failed = [(r["id"], r["failed"]) for r in rows if r.get("failed")]
    retry = [r["id"] for r in rows if r.get("retry_passes")]
    log = (d / "vlm.log").read_text(encoding="utf-8", errors="replace")
    trunc = len(re.findall(r"truncated after .* retrying", log))
    leak = len(re.findall(r"reasoning-leak after .* retrying", log))
    att = re.findall(r"attempt \d+/\d+ failed after [\d.]+s \(type=(\w+)", log)
    tmo = sum(t == "APITimeoutError" for t in att)
    empty = sum(not p.read_text(encoding="utf-8").strip() for p in raw)
    pad = d / "raw-pad"
    changed = sum((pad / p.name).read_text(encoding="utf-8") != p.read_text(encoding="utf-8") for p in raw) if pad.exists() else "n/a"
    tick = sum(any(l.startswith("`[Page") for l in p.read_text(encoding="utf-8").splitlines()) for p in raw)
    print(f"| {name} | {len(ids)}/{len(raw)} | {len(errors)} | {sum(len(f) for _, f in failed)} | {len(retry)} | {trunc} | {leak} "
          f"| {len(att)} ({tmo} / {len(att) - tmo}) | {empty} | {changed} | {tick} |")
    for x in errors + [f"{i}:{f}" for i, f in failed] + [f"retry-pass {i}" for i in retry]:
        print(f"<!-- {name}: {x} -->")
    allp = d / "requests-all.jsonl"
    if allp.exists():
        recs = [json.loads(l) for l in allp.read_text().splitlines() if l.strip()]
        think.append((name, len(recs), sum(r.get("status") == 200 for r in recs),
                      sum(r.get("enable_thinking") is False for r in recs),
                      sum(r.get("reasoning_tokens") == 0 for r in recs),
                      sum(r.get("reasoning_tokens") not in (0, None) for r in recs),
                      sum(bool(r.get("has_reasoning")) for r in recs),
                      max((r.get("completion_tokens") or 0) for r in recs)))
print("\n| run | responses logged | HTTP 200 | sent enable_thinking=false | reasoning_tokens = 0 | reasoning_tokens > 0 "
      "| reasoning text present | max completion tokens |")
print("|---|---|---|---|---|---|---|---|")
for t in think:
    print("| " + " | ".join(str(x) for x in t) + " |")
