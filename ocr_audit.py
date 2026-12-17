#!/usr/bin/env python3
"""Sessions in which a GPT model called a local OCR engine, and those in which it read Korean text from its output.

Code-mode tools give the model a shell on the host, and the host has OCR engines: RapidOCR in the user site-packages
(with Korean PP-OCR models in a model cache) and, from 2026-10-28, EasyOCR and RapidOCR in .venv-parsers (installed for the
baseline parsers). A session is "read" when a tool call runs OCR inference (RapidOCR/PaddleOCR call, EasyOCR readtext,
pytesseract or the tesseract CLI) and that call's output holds at least 20 Hangul syllables that are not a character-dictionary
dump; "called" when such a call exists but no such output was found (the result may have arrived in a later poll, held only
digits or failed); "none" otherwise. Agent pages without a session log are "untraced". Claude agent transcripts were checked
separately (claude_agent_imgops.py): no MDPBench page session mentions an OCR engine.
usage: python3 ocr_audit.py            (tools-on runs vlm-cc/out-nt-mdp/tt-*-xhigh and the agentic runs of agentic-tool-use-mdp.csv)
"""
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I leaves the script folder off sys.path
import rollouts  # noqa: E402

K = Path(__file__).resolve().parent
H = K / "vlm-cc"
MDP_IMG = Path("/home/ligs/LAI_ALT/bench-data/mdpbench-ko/data/MDPBench_img_public")
INFER = re.compile(r"RapidOCR\(|PaddleOCR\(|\.ocr\(|readtext\(|image_to_string\(|image_to_data\(|\btesseract\s+[^-\s|]", re.I)
HANGUL = re.compile(r"[\uac00-\ud7a3]")


def read_korean(output) -> bool:
    text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
    lines = [l for l in re.split(r"\\n|\n", text) if HANGUL.search(l)]
    single = sum(1 for l in lines if len(HANGUL.findall(l)) == 1 and len(l.strip()) <= 3)
    return len(HANGUL.findall(text)) >= 20 and single < 0.5 * max(len(lines), 1)


def ocr_session(rollout: Path) -> str:
    """'read', 'called' or 'none' for one session log."""
    pending = {}
    for line in rollouts.read_text(rollout).splitlines():
        try:
            p = json.loads(line).get("payload") or {}
        except ValueError:
            continue
        if p.get("type") in ("function_call", "custom_tool_call", "local_shell_call"):
            args = str(p.get("arguments") or p.get("input") or p.get("action"))
            if INFER.search(args):
                pending[p.get("call_id")] = True
        elif p.get("type") in ("function_call_output", "custom_tool_call_output") and p.get("call_id") in pending:
            if read_korean(p.get("output")):
                return "read"
    return "called" if pending else "none"


def session_log(thread: str | None) -> Path | None:
    """Session log of a single call or isolated call (nt_run.py, iso.py) by thread id."""
    homes = (H / "nt-codex-home", H / "iso-codex-home")
    return next((f for h in homes for f in rollouts.find(h, f"sessions/*/*/*/rollout-*-{thread}.jsonl")), None) if thread else None


def tools_runs() -> dict:
    """{run name: {stem: OCR status}} for the tools-on single-call runs."""
    out = {}
    for d in sorted((H / "out-nt-mdp").glob("tt-*-xhigh")) + sorted((H / "out-nt-mdp").glob("tt-*-xhigh-iso")):
        rows = {}
        for side in sorted(d.glob("*.json")):
            f = session_log(json.loads(side.read_text(encoding="utf-8")).get("thread"))
            if f is not None:
                rows[side.stem] = ocr_session(f)
        out[d.name] = rows
    return out


def agent_runs() -> dict:
    """{(model, effort): {stem: OCR status}} for the agentic codex runs (latest session per page); pages of the MDPBench set
    without a traced session are 'untraced'."""
    index = {rollouts.name(f): f for f in rollouts.find(Path.home() / ".codex" / "sessions", "2026/10/*/rollout-*.jsonl")}
    pages = {f.stem for f in MDP_IMG.iterdir()}
    out = {}
    for r in csv.DictReader(open(H / "agentic-tool-use-mdp.csv", encoding="utf-8")):
        f = index.get(r["rollout"])
        out.setdefault((r["model"], r["effort"]), {})[r["stem"]] = ocr_session(f) if f is not None else "untraced"
    for d in sorted((H / "out-mdp-codex").glob("*-iso")):   # isolated agent runs (iso_agent.py)
        for side in sorted(d.glob("*.json")):
            m = json.loads(side.read_text(encoding="utf-8"))
            f = session_log(m.get("thread"))
            out.setdefault((m["model"], m["effort"] + " isolated"), {})[side.stem] = ocr_session(f) if f is not None else "untraced"
    for rows in out.values():
        rows.update({p: "untraced" for p in pages - set(rows)})
    return out


def summary(label: str, rows: dict) -> str:
    n = {k: sorted(s for s, v in rows.items() if v == k) for k in ("read", "called", "untraced")}
    return (f"{label:28s} pages {len(rows):3d}  OCR read {len(n['read']):3d}  OCR called, no Korean output found {len(n['called']):3d}  "
            f"untraced {len(n['untraced']):3d}  read={n['read']} called={n['called']} untraced={n['untraced']}")


def main():
    for name, rows in tools_runs().items():
        print(summary(name, rows))
    for (model, effort), rows in sorted(agent_runs().items()):
        print(summary(f"agent {model} {effort}", rows))


if __name__ == "__main__":
    main()
