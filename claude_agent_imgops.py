#!/usr/bin/env python3
"""Shell image operations and OCR engines in the Claude agent sessions on MDPBench (Claude Code transcripts).

A session is a transcript that wrote MDPBench transcriptions into one run's output root (scratchpad mdp-out*/<model>/).
Per run it counts Bash calls, calls that rotate, crop or resize an image (PIL, OpenCV, ImageMagick; review 3, 2026-11-11:
opening or inspecting an image no longer counts) and calls that name an OCR engine. Writes results/tiis/claude-agent-imgops.log.
The second medium runs (run2med) were requested at xhigh and wrote to mdp-out-xhigh/, renamed run2med only afterwards
(README; vlm-cc/batches-run2med/*/mdp-*.json "out"), so their root is mdp-out-xhigh (review 4, 2026-11-23). Claude Code
deletes transcripts after 30 days; the MDPBench transcripts still present on 2026-11-23 were copied to
results/tiis/claude-transcripts-20261123/, and both places are searched. No transcript file last modified before
2026-10-25 was left then: the first Sonnet medium run is gone, and of Opus high one session at effort high (2026-10-23)
and one batches2 session at effort medium (2026-10-26) are left, so a rerun counts fewer sessions for those two runs than the log of 2026-11-11.
usage: python3 claude_agent_imgops.py [--out LOG]
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

K = Path(__file__).resolve().parent
PROJECTS = Path.home() / ".claude" / "projects" / "-home-ligs-LAI-ALT-LA-ALT-3"
KEPT = K / "results" / "tiis" / "claude-transcripts-20261123"
RUNS = [("sonnet", "mdp-out", "Sonnet medium"), ("sonnet", "mdp-out-xhigh", "Sonnet medium (2nd run)"), ("sonnet", "mdp-out-xhigh2", "Sonnet xhigh"),
        ("opus", "mdp-out-xhigh", "Opus medium"), ("opus", "mdp-out", "Opus high"), ("opus", "mdp-out-xhigh2", "Opus xhigh"),
        ("fable", "mdp-out", "Fable xhigh")]
IMGOP = re.compile(r"\.rotate\(|rot90|ROTATE_(?:90|180|270)|\.crop\(|\.resize\(|cv2\.resize|warpPerspective|-rotate |-crop |-resize ", re.I)
OCR = re.compile(r"tesseract|easyocr|rapidocr|paddleocr", re.I)


def sessions(model: str, root: str) -> list[Path]:
    """Transcripts that wrote into scratchpad <root>/<model>/, one per file name (live copy preferred over the kept copy)."""
    found = {}
    for base in (KEPT, PROJECTS):
        p = subprocess.run(["grep", "-rl", "--include=*.jsonl", "-E", rf"{root}/{model}/", str(base)], capture_output=True, text=True)
        found.update({Path(x).name: Path(x) for x in p.stdout.split() if "2cdcd526" not in x})   # skip the session that wrote this script
    return sorted(found.values(), key=lambda f: f.name)


def audit(path: Path) -> tuple[int, int, int]:
    bash = imgop = ocr = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            content = (json.loads(line).get("message") or {}).get("content")
        except ValueError:
            continue
        for b in content if isinstance(content, list) else []:
            if b.get("type") == "tool_use" and b.get("name") == "Bash":
                cmd = str((b.get("input") or {}).get("command", ""))
                bash += 1
                imgop += bool(IMGOP.search(cmd))
                ocr += bool(OCR.search(cmd))
    return bash, imgop, ocr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(K / "results" / "tiis" / "claude-agent-imgops.log"))
    out = Path(ap.parse_args().out)
    lines = ["Claude agent sessions on MDPBench per run: Bash calls, calls that rotate, crop or resize an image, OCR-engine mentions"]
    for model, root, label in RUNS:
        rows = [audit(p) for p in sessions(model, root)]
        lines.append(f"{label:24s} sessions {len(rows):3d}  with image operations {sum(1 for r in rows if r[1]):3d}  "
                     f"image-op calls {sum(r[1] for r in rows):4d}  bash calls {sum(r[0] for r in rows):4d}  OCR mentions {sum(r[2] for r in rows)}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
