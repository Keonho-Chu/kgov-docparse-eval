#!/usr/bin/env python3
"""Resolution control for the image-tools control on the MDPBench photographs (review 4, M04 / D1, 2026-11-23).

The no-tool GPT calls (nt-<key>-xhigh, codex 0.164) attached each photograph at detail "high" (1,824 x 1,368 px of the
24.5 MP original), while the image-tools calls (tt-*) could also open the original file and view crops of it at detail
"original". tools - no tools therefore mixes the tools with the resolution the model can reach. The new arm is the
same no-tool single call with the photograph attached at detail "original" (nt_run.py --iso --orig, codex 0.170, about
10 MP: codex caps "original" at 3,669 x 2,752 px for these photographs), inside iso.py's sandbox:
  no tools    nt-<key>-xhigh-mdp        single call, image at "high"
  original    nt-<key>-xhigh-orig-mdp   single call, image at "original" (its 40 digital pages are the no-tool files)
  tools       tt-* (tool_control.py)    single call with image tools, image at "high", the original file in the sandbox
  agent       bs-codex-<key>-xhigh*     codex exec agentic run
original - no tools is what the extra resolution gives without tools; tools - original is what the tools add beyond a
full-detail view. Scores are official per-page MDPBench scores x100 on the 120 photographs; CIs resample the 40 source
documents with the same draws as tool_control.py (same seed and document list). The leak check reads every session of
the new arm: tool calls (none were offered), paths outside /work and /out named in any call, and the leak_audit.py kinds.
usage: .venv-mdp/bin/python -I mdp_resolution_control.py [--b 10000] [--seed 0]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I leaves the script folder off sys.path
import leak_audit  # noqa: E402
import ocr_audit  # noqa: E402
import rollouts  # noqa: E402
from mdp_bootstrap import page_scores, source_doc  # noqa: E402
from tool_control import ISOLATED, KEYS, OUT, boot, compare, fmt  # noqa: E402

PATH = re.compile(r"(?<![\w.])/(?!work\b|out\b)[A-Za-z][\w.-]*(?:/[\w.-]+)*")


def orig_audit(key: str, photos: list) -> dict:
    """Session-log checks of the new arm on the given photographs."""
    run = f"nt-{key}-xhigh-orig"
    att, calls, outside, kinds, missing, offered = [], 0, 0, {}, 0, set()
    for p in photos:
        m = json.loads((OUT / run / f"{p}.json").read_text(encoding="utf-8"))
        att += m.get("attached") or []
        offered |= set(m.get("offered_tools") or [])
        f = ocr_audit.session_log(m.get("thread"))
        if f is None:
            missing += 1
            continue
        text = rollouts.read_text(f)
        calls += leak_audit.n_tool_calls(text)
        outside += sum(bool(PATH.search(a)) for a, _ in leak_audit.calls(text))
        for k in leak_audit.kinds(text, p, True):
            kinds[k] = kinds.get(k, 0) + 1
    px = sorted(w * h for _, w, h in att)
    return {"attached": len(att), "original": sum(d == "original" for d, _, _ in att), "mp_median": px[len(px) // 2] / 1e6 if px else 0,
            "mp_max": px[-1] / 1e6 if px else 0, "calls": calls, "outside": outside, "kinds": kinds, "missing": missing,
            "offered": sorted(offered)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    agent_ocr = ocr_audit.agent_runs()
    print("MDPBench photographs, GPT xhigh: no tools (image at detail high, ~2.5 MP) vs no tools with the image at detail original"
          " (~10 MP, nt_run.py --iso --orig) vs image tools vs agent;\nscores x100, 95% CI over the 40 source documents"
          f" ({a.b} resamples, same draws as tool_control.py), * = CI excludes 0")
    for key, model, label in KEYS:
        r = compare(key, model, a.b, a.seed, agent_ocr)
        try:
            s = {"none": page_scores(f"nt-{key}-xhigh-mdp"), "orig": page_scores(f"nt-{key}-xhigh-orig-mdp")}
        except SystemExit:
            r = None
        if r is None:
            print(f"\n{label}: not scored yet")
            continue
        tt, agent_run, _ = ISOLATED.get(key, (f"tt-{key}-xhigh", f"bs-codex-{key}-xhigh", "xhigh"))
        tools, agent = page_scores(f"{tt}-mdp"), page_scores(agent_run)
        pages = sorted(set(s["none"].index) & set(s["orig"].index) & set(tools.index) & set(agent.index))
        photos = [p for p in pages if p != source_doc(p)]
        digital = [p for p in pages if p == source_doc(p)]
        docs = sorted({source_doc(p) for p in pages})
        draws = np.random.default_rng(a.seed).integers(0, len(docs), size=(a.b, len(docs)))
        mean = lambda x: 100 * x[photos].mean()
        au = orig_audit(key, photos)
        print(f"\n{label} xhigh: {len(photos)} photos (digital check: original - none = {fmt(boot(s['orig'], s['none'], digital, docs, draws))})")
        print(f"  photos      none {mean(s['none']):.1f} | original {mean(s['orig']):.1f} | tools {mean(tools):.1f} | agent {mean(agent):.1f}")
        print(f"  deltas      original-none {fmt(boot(s['orig'], s['none'], photos, docs, draws))}"
              f" | tools-original {fmt(boot(tools, s['orig'], photos, docs, draws))}"
              f" | tools-none {fmt(boot(tools, s['none'], photos, docs, draws))}"
              f" | agent-original {fmt(boot(agent, s['orig'], photos, docs, draws))}")
        print(f"  tool use    original arm: offered {au['offered'] or 'none'}, {au['calls']} calls | tools arm: {r['used']}/{r['photos']} photos,"
              f" {r['calls']} calls, median {r['median_calls']} per photo with calls")
        print(f"  attachment  original arm: {au['original']}/{au['attached']} images sent at detail original, median {au['mp_median']:.1f} MP,"
              f" max {au['mp_max']:.1f} MP")
        print(f"  leak check  original arm: {au['missing']} photos without a session log, {au['outside']} calls naming a path outside"
              f" /work and /out, leak_audit kinds {au['kinds'] or 'none'}")


if __name__ == "__main__":
    main()
