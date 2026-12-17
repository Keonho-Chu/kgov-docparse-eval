"""Benchmark export: strip ALT-only plumbing from result.md, keep document text.

Removed: HTML comments, [Page N] markers, <a name> anchors, Figure/Mermaid
bodies (Path/Bbox, generated Description paragraph + bullets, Tag bullets,
mermaid fence). Kept: headings, paragraphs, tables, table Description
bullets (transcribed text), and the Figure/Mermaid title as a caption line.

A figure body is: head (Path/Bbox/blank) -> optional **Description**: with an
overview paragraph then bullets -> optional **Tag**: bullets. The first plain
line after that structure ends the block (a Tag section is optional).
Usage: python clean.py <raw_dir> <out_dir>
"""
import re
import sys
from pathlib import Path

COMMENT = re.compile(r"<!--.*?-->", re.S)
ANCHOR = re.compile(r"\s*<a name=\"[^\"]*\"></a>")
PAGE = re.compile(r"^\s*\[Page \d+[^\]]*\]\s*$")
HEADER = re.compile(r"^\s*(Table|Figure|Mermaid)\s*:\s*(.*)$")
BREAK = re.compile(r"^\s*(#{1,6}\s|Table\s*:|Figure\s*:|Mermaid\s*:)")
FIG_BULLET = re.compile(r"^\s*[-*+]\s")
META = re.compile(r"^\s*\*\*(Path|Bbox)\*\*\s*:")


def clean(md: str, profile: str = "default") -> str:
    """profile "kordoc": drop `**Printed text**:` lines and the `Table:` label (HWPX GT has neither)."""
    md = COMMENT.sub("", md)
    out: list[str] = []
    # text | f_head | f_over | f_bul | f_tag | m_wait | m_fence
    state = "text"
    over_seen = False
    for line in md.splitlines():
        line = ANCHOR.sub("", line)
        s = line.strip()
        if state == "m_fence":
            if s.startswith("```"):
                state = "f_head"  # a Description/bullets may follow the fence
            continue
        if state != "text" and (BREAK.match(line) or PAGE.match(line)):
            state = "text"
        if state == "m_wait":
            if s.startswith("```"):
                state = "m_fence"
                continue
            if not s:
                continue
            state = "text"
        if state == "f_head":
            if not s or META.match(line):
                continue
            if s.startswith("**Description**"):
                state, over_seen = "f_over", False
                continue
            if s.startswith("**Tag**"):
                state = "f_tag"
                continue
            state = "text"
        if state == "f_over":
            if s.startswith("**Tag**"):
                state = "f_tag"
                continue
            if FIG_BULLET.match(line):
                state = "f_bul"
                continue
            if not s:
                if over_seen:
                    state = "f_bul"  # overview done; bullets (or end) next
                continue
            if over_seen or not s.startswith("**"):
                over_seen = True
                continue
        if state in ("f_bul", "f_tag"):
            if not s or FIG_BULLET.match(line):
                continue
            if s.startswith("**Tag**"):
                state = "f_tag"
                continue
            state = "text"
        if PAGE.match(line):
            continue
        if s.startswith("**Printed text**:"):
            if profile != "kordoc":
                out.append(s[len("**Printed text**:"):].strip())
            continue
        m = HEADER.match(line)
        if m:
            kind, title = m.group(1), m.group(2).strip()
            if title:
                out.append(title if kind != "Table" or profile == "kordoc" else f"Table: {title}")
            state = {"Figure": "f_head", "Mermaid": "m_wait"}.get(kind, "text")
            continue
        if s.startswith("**Description**"):
            continue  # table Description label; its bullets are transcribed text
        out.append(line)
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    profile = sys.argv[3] if len(sys.argv) > 3 else "default"
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.glob("*.md")):
        (dst / p.name).write_text(clean(p.read_text(encoding="utf-8"), profile), encoding="utf-8")
