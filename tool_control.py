#!/usr/bin/env python3
"""Tool-only control on the MDPBench photographs (codex review 2026-10-29, finding 2).

Three runs per GPT xhigh setting, all on the same 120 photographs:
  no tools    nt-<key>-xhigh-mdp     single call, ALT prompt as instructions, no tools (vlm-cc/nt_run.py)
  tools       tt-<key>-xhigh-mdp     the same call with code mode, shell and view_image on (nt_run.py --tools);
                                     its 40 digital pages are the no-tool files, so dDigit. is 0 by construction
  agent       bs-codex-<key>-xhigh   codex exec agentic run (ALT prompt in the user message, stock tools)
tools - no tools is the effect of offering the tools; agent - tools is what the rest of the agentic setup adds.
Scores are official per-page MDPBench scores x100; CIs resample the 40 source documents (mdp_bootstrap.py).
Tool use and what the model did with the tools come from the tools run's session logs. Sessions that called a local OCR
engine (ocr_audit.py: read = Korean text came back, called = no Korean output found) are counted, and the comparison is
repeated without every photo with an OCR call in either run or without an agent session log.
compare() is also used by make_tables_tiis.py (Table 7).
usage: .venv-mdp/bin/python -I tool_control.py [--b 10000]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I leaves the script folder off sys.path
from mdp_bootstrap import page_scores, source_doc  # noqa: E402
import ocr_audit  # noqa: E402
import rollouts  # noqa: E402

K = Path(__file__).resolve().parent
OUT = K / "vlm-cc" / "out-nt-mdp"
# GPT-5.6 Sol looked up answers when the whole disk and the web were open (leak_audit.py); its image-tool and agent runs
# were repeated in iso.py's sandbox, and those replace the first runs here (review 3, 2026-11-11).
ISOLATED = {"sol": ("tt-sol-xhigh-iso", "bs-codex-sol-xhigh-iso", "xhigh isolated")}
KEYS = [("sol", "gpt-5.6-sol", "GPT-5.6 Sol"), ("sol61", "gpt-6.1-sol", "GPT-6.1 Sol"), ("astra", "gpt-6-astra", "GPT-6 Astra"),
        ("terra", "gpt-6.1-terra", "GPT-6.1 Terra")]
OPS = {"view at original resolution": re.compile(r"view_image\([^)]*detail\s*:\s*['\"]original"),
       "rotate": re.compile(r"\.rotate\(|rot90|ROTATE_(?:90|180|270)|cv2\.rotate", re.I),   # not exif_transpose
       "perspective correction": re.compile(r"warpPerspective|getPerspectiveTransform", re.I),
       "crop": re.compile(r"\.crop\(|\[\s*\d+\s*:\s*\d+\s*,\s*\d+\s*:\s*\d+\s*\]", re.I),
       "contrast or sharpening": re.compile(r"autocontrast|equalize|CLAHE|threshold|sharpen|ImageEnhance|unsharp", re.I)}


def boot(run, base, pages, docs, draws) -> tuple[float, float, float, bool]:
    """Mean difference x100 over pages and its 95% CI from resampling source documents."""
    d = {}
    for p in pages:
        d.setdefault(source_doc(p), []).append(run[p] - base[p])
    tot = np.array([sum(d.get(x, [])) for x in docs]); cnt = np.array([len(d.get(x, [])) for x in docs])
    b = tot[draws].sum(1) / np.maximum(cnt[draws].sum(1), 1)
    lo, hi = np.percentile(b, [2.5, 97.5]) * 100
    return 100 * tot.sum() / max(cnt.sum(), 1), lo, hi, lo > 0 or hi < 0


def fmt(c) -> str:
    return f"{c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}]" + ("*" if c[3] else "")


def session_ops(rollout: Path) -> tuple[int, set]:
    """(tool calls, operations seen) of one tools-run session."""
    n, ops = 0, set()
    for line in rollouts.read_text(rollout).splitlines():
        p = json.loads(line).get("payload") or {}
        if p.get("type") in ("function_call", "custom_tool_call", "local_shell_call"):
            n += 1
            args = str(p.get("arguments") or p.get("input") or p.get("action"))
            ops |= {op for op, rx in OPS.items() if rx.search(args)}
    return n, ops


def compare(key: str, model: str, b: int = 10000, seed: int = 0, agent_ocr: dict | None = None) -> dict | None:
    """No tools vs tools vs agent on the photographs of one GPT xhigh setting; None while a run is missing."""
    tt, agent, agent_key = ISOLATED.get(key, (f"tt-{key}-xhigh", f"bs-codex-{key}-xhigh", "xhigh"))
    names = {"none": f"nt-{key}-xhigh-mdp", "tools": f"{tt}-mdp", "agent": agent}
    try:
        s = {k: page_scores(v) for k, v in names.items()}
    except SystemExit:
        return None
    pages = sorted(set.intersection(*(set(x.index) for x in s.values())))
    photos = [p for p in pages if p != source_doc(p)]
    digital = [p for p in pages if p == source_doc(p)]
    docs = sorted({source_doc(p) for p in pages})
    draws = np.random.default_rng(seed).integers(0, len(docs), size=(b, len(docs)))
    calls, ops, ocr = {}, {}, {}
    for p in photos:
        f = ocr_audit.session_log(json.loads((OUT / tt / f"{p}.json").read_text(encoding="utf-8")).get("thread"))
        calls[p], ops[p] = session_ops(f)
        ocr[p] = ocr_audit.ocr_session(f)
    agent_ocr = ocr_audit.agent_runs() if agent_ocr is None else agent_ocr
    ag = {p: agent_ocr.get((model, agent_key), {}).get(p, "untraced") for p in photos}
    clean = [p for p in photos if ocr[p] == "none" and ag[p] == "none"]
    count = lambda d, k: sum(v == k for v in d.values())
    used = [p for p in photos if calls[p]]
    mean = lambda run, ps: 100 * s[run][ps].mean() if ps else float("nan")
    by_dir = {}
    for p in photos:   # shooting direction from the MDPBench file name; right and down shots show the page turned
        m = re.search(r"_(top|down|left|right|oblique)(?:_|$)", p)
        by_dir.setdefault(m.group(1) if m else "?", []).append(p)
    return {"photos": len(photos), "none": mean("none", photos), "tools": mean("tools", photos), "agent": mean("agent", photos),
            "tools-none": boot(s["tools"], s["none"], photos, docs, draws), "agent-tools": boot(s["agent"], s["tools"], photos, docs, draws),
            "agent-none": boot(s["agent"], s["none"], photos, docs, draws), "digital": boot(s["tools"], s["none"], digital, docs, draws),
            "used": len(used), "calls": sum(calls.values()), "median_calls": int(np.median([calls[p] for p in used])) if used else 0,
            "ops": {op: sum(op in ops[p] for p in photos) for op in OPS},
            "ocr_tools": {k: count(ocr, k) for k in ("read", "called")}, "ocr_agent": {k: count(ag, k) for k in ("read", "called", "untraced")},
            "clean": len(clean), "clean_tools-none": boot(s["tools"], s["none"], clean, docs, draws),
            "clean_agent-tools": boot(s["agent"], s["tools"], clean, docs, draws),
            "unused": {k: mean(k, [p for p in photos if not calls[p]]) for k in names},
            "direction": {d: (len(ps), mean("none", ps), mean("tools", ps), mean("agent", ps)) for d, ps in by_dir.items()},
            "right_down": (len(by_dir.get("right", []) + by_dir.get("down", [])),
                           *(mean(k, by_dir.get("right", []) + by_dir.get("down", [])) for k in ("none", "tools", "agent")))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    agent_ocr = ocr_audit.agent_runs()
    print("MDPBench photographs, GPT xhigh: no tools vs image tools (same single call) vs agent; scores x100,"
          f" 95% CI over the 40 source documents ({a.b} resamples), * = CI excludes 0")
    for key, model, label in KEYS:
        r = compare(key, model, a.b, a.seed, agent_ocr)
        if r is None:
            print(f"\n{label}: not scored yet")
            continue
        print(f"\n{label} xhigh: {r['photos']} photos (digital check: tools - none = {fmt(r['digital'])})")
        print(f"  photos      none {r['none']:.1f} | tools {r['tools']:.1f} | agent {r['agent']:.1f} | tools-none {fmt(r['tools-none'])}"
              f" | agent-tools {fmt(r['agent-tools'])} | agent-none {fmt(r['agent-none'])}")
        print(f"  tool use    {r['used']}/{r['photos']} photos, {r['calls']} calls, median {r['median_calls']} per photo with calls;"
              f" photos without calls: none {r['unused']['none']:.1f} | tools {r['unused']['tools']:.1f} | agent {r['unused']['agent']:.1f}")
        print("  operations  " + "; ".join(f"{op} {n}" for op, n in r["ops"].items()))
        print(f"  local OCR   tools run: read {r['ocr_tools']['read']}, called {r['ocr_tools']['called']} | agent: read {r['ocr_agent']['read']}, "
              f"called {r['ocr_agent']['called']}, untraced {r['ocr_agent']['untraced']} (of {r['photos']} photos)")
        print(f"  without OCR calls or untraced photos, {r['clean']} photos: tools-none {fmt(r['clean_tools-none'])} | agent-tools {fmt(r['clean_agent-tools'])}")
        print("  direction   " + "; ".join(f"{d} {n}: {a:.1f}/{b:.1f}/{c:.1f}" for d, (n, a, b, c) in sorted(r["direction"].items(), key=lambda x: -x[1][0]))
              + f"  (none/tools/agent); right+down {r['right_down'][0]}: {r['right_down'][1]:.1f}/{r['right_down'][2]:.1f}/{r['right_down'][3]:.1f}")


if __name__ == "__main__":
    main()
