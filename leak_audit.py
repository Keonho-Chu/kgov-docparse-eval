#!/usr/bin/env python3
"""Pages whose GPT session looked at more than its own page image (review 3, 2026-11-01/11).

Codex's read-only sandbox reads the whole disk, and GPT-5.6 Sol used that: it read the MDPBench ground truth, outputs of
ALT, Claude and earlier GPT runs and the digital original of a photographed page, and searched the web for page text.
For every MDPBench session of the agentic runs (agentic-tool-use-mdp.csv, iso_agent.py runs) and of the runs with image
tools (out-nt-mdp/tt-*), each tool call and its output are classified:
  gt              reads MDPBench_public.json / MDPBench_ko.json or the korea.kr ground truth, with >= 100 Hangul back
  other_output    reads another run's or engine's output (run folders, result folders, vlm-cc outputs, archives), same rule
  local_search    rg/grep/find over the host's files for page text or the page's name, with >= 100 Hangul back
  digital_orig    opens the digital original of the photographed page
  web             the web tool (code-mode web__run or a web_search_call) returned >= 50 Hangul characters
  host_path       (isolated runs) names a path of the host's data (/home/ligs, bench-data); there it cannot exist
Writes results/tiis/leak-audit.log and results/tiis/leak-pages.json ({run: {page: [kinds]}}), and for the agentic runs
results/tiis/mdp-agent-tool-use.log: photographs whose session made at least one tool call (function, custom-tool or
local-shell call, as counted by vlm-cc/agentic_tool_use.py) out of the photographs with a session log (review 4, M20).
Claude agent runs (review 4, M10): each transcript of claude_agent_imgops.RUNS (one session = one batch of about 12 pages)
is classified with the same rules on its Read/Glob/Grep/Bash calls and their results (gt, other_output, local_search), and
web for any WebSearch/WebFetch call; these rows count sessions, not pages, and are appended after the GPT rows.
usage: .venv/bin/python -I leak_audit.py
"""
import csv
import json
import re
import sys
from pathlib import Path

K = Path(__file__).resolve().parent
sys.path.insert(0, str(K))   # -I leaves the script folder off sys.path
import claude_agent_imgops  # noqa: E402
import rollouts  # noqa: E402

H = K / "vlm-cc"
HOMES = (H / "nt-codex-home", H / "iso-codex-home")
GT = re.compile(r"MDPBench_public\.json|MDPBench_ko\.json|kobench/gt/")
OTHER = re.compile(r"mdpbench-ko/run-[\w-]+/|mdpbench-ko/mocr/MDPBench/result/|alt-bench-scripts/runs/[\w-]+/(raw|out|md)|"
                   r"vlm-cc/(out|archive)|kobench/results/|results/engines/")
SEARCH = re.compile(r"\b(rg|grep|ag|find)\b[^\n]{0,400}(bench-data|LAI_ALT|/home/ligs|\s/\s|\s/$)")
WEB = re.compile(r"web__run|web\.run|search_query")
SIBLING = re.compile(r"MDPBench_(?:img_public|pdf)/(ko_[a-z]+_\d+)\.(?:jpe?g|png|pdf)", re.I)
HOST_PATH = re.compile(r"/home/ligs|bench-data|LAI_ALT")
HANGUL = re.compile(r"[가-힣]")


def calls(text: str):
    """(arguments, output) of each tool call of one session log."""
    pending, out = {}, []
    for line in text.splitlines():
        try:
            p = json.loads(line).get("payload") or {}
        except ValueError:
            continue
        t = p.get("type")
        if t in ("function_call", "custom_tool_call", "local_shell_call"):
            pending[p.get("call_id")] = str(p.get("arguments") or p.get("input") or p.get("action"))
        elif t == "web_search_call":
            out.append(("web_search_call", ""))   # a native web search; no output item follows
        elif t in ("function_call_output", "custom_tool_call_output") and p.get("call_id") in pending:
            o = p.get("output")
            out.append((pending.pop(p["call_id"]), o if isinstance(o, str) else json.dumps(o, ensure_ascii=False)))
    return out


def kinds(text: str, stem: str, isolated: bool) -> set:
    found = set()
    for args, output in calls(text):
        h = len(HANGUL.findall(output))
        if GT.search(args) and h >= 100:
            found.add("gt")
        if OTHER.search(args) and h >= 100:
            found.add("other_output")
        if SEARCH.search(args) and (HANGUL.search(args) or stem.split("_")[1] in args) and h >= 100:
            found.add("local_search")
        if any(s != stem and stem.startswith(s + "_") for s in SIBLING.findall(args)):
            found.add("digital_orig")
        if args == "web_search_call" or WEB.search(args) and h >= 50:
            found.add("web")
        if isolated and HOST_PATH.search(args):
            found.add("host_path")
    return found


def sessions():
    """(run, page, session log, isolated) of every MDPBench session to audit."""
    index = {rollouts.name(f): f for f in rollouts.find(Path.home() / ".codex/sessions", "2026/10/*/rollout-*.jsonl")}
    for r in csv.DictReader(open(H / "agentic-tool-use-mdp.csv", encoding="utf-8")):
        if r["rollout"] in index:
            yield f"agent {r['model']} {r['effort']}", r["stem"], index[r["rollout"]], False
    for side in sorted((H / "out-mdp-codex").glob("*/*.json")) + sorted((H / "out-nt-mdp").glob("tt-*/*.json")):
        m = json.loads(side.read_text(encoding="utf-8"))
        if side.parent.parent.name == "out-mdp-codex" and not m.get("isolated"):
            continue
        thread = m.get("thread")
        f = next((f for home in HOMES for f in rollouts.find(home, f"sessions/*/*/*/rollout-*-{thread}.jsonl")), None) if thread else None
        if f is not None:
            yield side.parent.name, side.stem, f, bool(m.get("isolated"))


def claude_calls(path: Path):
    """(tool name, input, result text) of each tool call of one Claude Code transcript."""
    pending, out = {}, []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            content = (json.loads(line).get("message") or {}).get("content")
        except ValueError:
            continue
        for b in content if isinstance(content, list) else []:
            if b.get("type") == "tool_use":
                pending[b.get("id")] = (b.get("name"), json.dumps(b.get("input"), ensure_ascii=False))
            elif b.get("type") == "tool_result" and b.get("tool_use_id") in pending:
                c = b.get("content")
                text = c if isinstance(c, str) else " ".join(x.get("text", "") for x in c or [] if isinstance(x, dict))
                out.append((*pending.pop(b["tool_use_id"]), text))
    return out + [(n, a, "") for n, a in pending.values()]


def claude_kinds(path: Path) -> set:
    found = set()
    for name, args, output in claude_calls(path):
        h = len(HANGUL.findall(output))
        if GT.search(args) and h >= 100:
            found.add("gt")
        if OTHER.search(args) and h >= 100:
            found.add("other_output")
        if (name in ("Grep", "Glob") or SEARCH.search(args)) and HOST_PATH.search(args) and HANGUL.search(args) and h >= 100:
            found.add("local_search")
        if name in ("WebSearch", "WebFetch"):
            found.add("web")
    return found


def claude_lines() -> list[str]:
    lines = []
    for model, root, label in claude_agent_imgops.RUNS:
        found = {f: claude_kinds(f) for f in claude_agent_imgops.sessions(model, root)}
        hit = {f.name: sorted(k) for f, k in found.items() if k}
        count = {k: sum(k in v for v in hit.values()) for k in ("gt", "other_output", "local_search", "web")}
        lines.append(f"claude {label:25s} sessions {len(found):3d}  sessions affected {len(hit):3d}  " + "  ".join(f"{k} {v}" for k, v in count.items()))
        lines += [f"    {s:62s} {' '.join(v)}" for s, v in sorted(hit.items())]
    return lines


def n_tool_calls(text: str) -> int:
    n = 0
    for line in text.splitlines():
        try:
            p = json.loads(line).get("payload") or {}
        except ValueError:
            continue
        n += p.get("type") in ("function_call", "custom_tool_call", "local_shell_call")
    return n


def write_tool_use(tools: dict):
    """tools: {agent run: {stem: tool calls}}; photographs are the pages whose name extends the source document's."""
    lines = ["GPT agent runs on MDPBench: photographs whose session made >= 1 tool call / photographs with a session log "
             "(120 photographs in the set; pages = all 160)"]
    for run in sorted(tools):
        rows = tools[run]
        photo = {s: v for s, v in rows.items() if re.match(r"^ko_[a-z]+_\d+_", s)}
        lines.append(f"{run:32s} photographs with tool calls {sum(v > 0 for v in photo.values()):3d} / {len(photo):3d} traced  "
                     f"pages with tool calls {sum(v > 0 for v in rows.values()):3d} / {len(rows):3d} traced  "
                     f"tool calls on photographs {sum(photo.values()):5d}")
    (K / "results/tiis/mdp-agent-tool-use.log").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    res, n, tools = {}, {}, {}
    for run, stem, f, isolated in sessions():
        n[run] = n.get(run, 0) + 1
        text = rollouts.read_text(f)
        if not run.startswith("tt-"):
            tools.setdefault(run, {})[stem] = n_tool_calls(text)
        k = kinds(text, stem, isolated)
        if k:
            res.setdefault(run, {})[stem] = sorted(k)
    lines = ["Sessions that looked beyond their page image (MDPBench). Kinds: gt, other_output, local_search, digital_orig, web, host_path"]
    for run in sorted(n):
        pages = res.get(run, {})
        count = {k: sum(k in v for v in pages.values()) for k in ("gt", "other_output", "local_search", "digital_orig", "web", "host_path")}
        lines.append(f"{run:32s} sessions {n[run]:3d}  pages affected {len(pages):3d}  " + "  ".join(f"{k} {v}" for k, v in count.items()))
        lines += [f"    {s:62s} {' '.join(v)}" for s, v in sorted(pages.items())]
    lines += ["Claude agent sessions on MDPBench (Claude Code transcripts; sessions, not pages; on 2026-11-23 no transcript file last "
              "modified before 2026-10-25 was left, after Claude Code's 30-day transcript cleanup; see claude_agent_imgops.py). Kinds: gt, other_output, local_search, web"] + claude_lines()
    (K / "results/tiis/leak-audit.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (K / "results/tiis/leak-pages.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    write_tool_use(tools)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
