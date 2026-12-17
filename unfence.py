#!/usr/bin/env python3
"""Copy a folder of document Markdown files with every code-fence line removed (content kept), 2026-11-13.

Sensitivity check for the plain-prompt Qwen3.8-27B run (vlm-cc/nt_run.py oss --prompt-file): it wrapped 247 of 614
korea.kr pages in ```html fences, and score.py reads fenced lines as text, so its tables went unparsed. ALT's
post-processing removes such fences too.
usage: .venv/bin/python -I unfence.py SRC_DIR DST_DIR
"""
import re
import sys
from pathlib import Path

FENCE = re.compile(r"^[ \t]*```[\w-]*[ \t]*$\n?", re.M)


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(src.glob("*.md")):
        t = f.read_text(encoding="utf-8")
        u = FENCE.sub("", t)
        n += t != u
        (dst / f.name).write_text(u, encoding="utf-8")
    print(f"{src.name}: fence lines removed in {n} documents -> {dst}")


if __name__ == "__main__":
    main()
