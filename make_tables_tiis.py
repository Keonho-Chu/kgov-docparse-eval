#!/usr/bin/env python3
"""Tables for the TIIS manuscript (paper/outline-tiis.md), generated only from the consolidated logs of score_tiis.sh.

Reads results/tiis/{kk.log, kk-scan.log, mdp-bootstrap.log, mdp-nt-vs-agentic.log}, the MDPBench evaluator folders and,
for Table 10, the tool-only control (tool_control.py). Writes paper/tables-tiis.md.
ALT 2.5: kk-alt25.log, kk-scan-alt25.log (Table 7, one run), mdp-alt25-mean.log (rows) and alt-dev/{frozen,tune-kk,tune-photo,fn-kk,fn-photo}.md (Table 5, lever dev-set effects).
Tables 6-8 use ALT 2.5 ("ALT") as the reference: stars and Table 8's delta come from kk-vs-alt25.log (each row vs the ALT 2.5 3-run
per-document mean), kk-scan-vs-alt25.log (each image-only run vs the ALT 2.5 image-only run) and mdp-vs-alt25.log (each row vs the
ALT 2.5 3-run per-page mean). With --sync the table bodies in
paper/manuscript-tiis.md (the rows under each "Table: Table N." caption) are replaced by the generated ones; captions and
notes in the manuscript are left alone. korea.kr is scored on 147 documents.
usage: .venv-mdp/bin/python -I make_tables_tiis.py [--sync]
"""
import argparse
import json
import csv
import re
import sys
from pathlib import Path

KB = Path(__file__).resolve().parent
sys.path.insert(0, str(KB))
R = KB / "results" / "tiis"
OUT = KB / "paper" / "tables-tiis.md"
MANUSCRIPT = KB / "paper" / "manuscript-tiis.md"
DEV = KB / "alt-dev"

# korea.kr run name -> (system, effort, mode)
KK_ROWS = [
    ("ALT-2.5-mean", ("ALT (2.5)", "-", "single call + hint")),   # reference: 3-run mean (kk-vs-alt25.log)
    ("docling-rapidocr", ("docling", "-", "pipeline")),
    ("marker", ("Marker", "-", "pipeline")),
    ("mineru", ("MinerU", "-", "pipeline")),
    ("pymupdf4llm", ("PyMuPDF4LLM", "-", "text layer")),
    ("opendataloader", ("opendataloader-pdf", "-", "text layer")),
    ("monkeyocrv2-s", ("MonkeyOCRv2-S", "-", "document VLM")),   # kk-docvlm.log: image only, scored against the same ALT run
    ("nt-sonnet-medium", ("Claude Sonnet 5.5", "medium", "single call")),
    ("cc-sonnet", ("Claude Sonnet 5.5", "medium", "agent")),
    ("cc-sonnet-xhigh", ("Claude Sonnet 5.5", "xhigh", "agent")),
    ("cc-opus-run2med", ("Claude Opus 5.5", "medium", "agent")),
    ("nt-opus-high", ("Claude Opus 5.5", "high", "single call")),
    ("cc-opus", ("Claude Opus 5.5", "high", "agent")),
    ("cc-opus-xhigh", ("Claude Opus 5.5", "xhigh", "agent")),
    ("nt-fable-xhigh", ("Claude Fable 5.1", "xhigh", "single call")),
    ("cc-fable", ("Claude Fable 5.1", "xhigh", "agent")),
    ("cc-codex-sol", ("GPT-5.6 Sol", "low", "agent")),
    ("cc-codex-sol-xhigh", ("GPT-5.6 Sol", "xhigh", "agent")),
    ("nt-sol61-low", ("GPT-6.1 Sol", "low", "single call")),
    ("cc-codex-sol61", ("GPT-6.1 Sol", "low", "agent")),
    ("nt-sol61-xhigh", ("GPT-6.1 Sol", "xhigh", "single call")),
    ("cc-codex-sol61-xhigh", ("GPT-6.1 Sol", "xhigh", "agent")),
    ("nt-astra-medium", ("GPT-6 Astra", "medium", "single call")),
    ("cc-codex-astra", ("GPT-6 Astra", "medium", "agent")),
    ("nt-astra-xhigh", ("GPT-6 Astra", "xhigh", "single call")),
    ("cc-codex-astra-xhigh", ("GPT-6 Astra", "xhigh", "agent")),
    ("cc-codex-terra-xhigh", ("GPT-6.1 Terra", "xhigh", "agent")),
]
KK_METRICS = [("unit_ned_w", "Unit NED↓"), ("doc_ned", "Doc NED↓"), ("teds", "TEDS↑"), ("teds_s", "TEDS-S↑"), ("recall3", "Recall↑"),
              ("precision3", "Precision↑"), ("space_f1", "Space F1↑")]
NONVLM = ["docling-rapidocr", "marker", "mineru", "pymupdf4llm", "opendataloader"]
NONVLM_MDP = {"docling-rapidocr": "docling-rapidocr-mdp", "marker": "marker-mdp", "mineru": "mineru-mdp",
              "pymupdf4llm": "pymupdf4llm-mdp", "opendataloader": "opendataloader-mdp"}
# commercial configurations on MDPBench: (system, effort, agentic evaluator run, single-call runs)
MDP_CONFIGS = [
    ("Claude Sonnet 5.5", "medium", "bs-cc-sonnet", ["nt-sonnet-medium-mdp"]),
    ("Claude Sonnet 5.5", "xhigh", "bs-cc-sonnet-xhigh", ["nt-sonnet-xhigh-mdp"]),
    ("Claude Opus 5.5", "medium", "bs-cc-opus-run2med", []),
    ("Claude Opus 5.5", "high", "bs-cc-opus", ["nt-opus-high-mdp"]),
    ("Claude Opus 5.5", "xhigh", "bs-cc-opus-xhigh", []),
    ("Claude Fable 5.1", "xhigh", "bs-cc-fable", ["nt-fable-xhigh-mdp"]),
    ("GPT-5.6 Sol", "low", "bs-codex-sol-iso", ["nt-sol-low-mdp", "nt-sol-low-rep2-mdp"]),        # isolated rerun (review 3)
    ("GPT-5.6 Sol", "xhigh", "bs-codex-sol-xhigh-iso", ["nt-sol-xhigh-mdp"]),                   # isolated rerun (review 3)
    ("GPT-6.1 Sol", "low", "bs-codex-sol61", ["nt-sol61-low-mdp"]),
    ("GPT-6.1 Sol", "xhigh", "bs-codex-sol61-xhigh", ["nt-sol61-xhigh-mdp"]),
    ("GPT-6 Astra", "medium", "bs-codex-astra", ["nt-astra-medium-mdp"]),
    ("GPT-6 Astra", "xhigh", "bs-codex-astra-xhigh", ["nt-astra-xhigh-mdp"]),
    ("GPT-6.1 Terra", "xhigh", "bs-codex-terra-xhigh", ["nt-terra-xhigh-mdp"]),
]


def parse_kk(path: Path) -> tuple[dict, dict]:
    """score.py log -> ({run: metrics}, {run: {metric: (diff, lo, hi, significant)}})."""
    runs, ci, cur, base = {}, {}, None, None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"== (\S+): docs=(\d+) missing=(\d+) tables=(\d+)", line)
        if m:
            cur = m.group(1)
            runs[cur] = {"docs": int(m.group(2)), "missing": int(m.group(3)), "tables": int(m.group(4))}
            continue
        if re.match(r"== paired bootstrap", line):
            base, cur = True, None
            continue
        if cur and "unit_ned_w=" in line:
            runs[cur].update({k: float(v) for k, v in re.findall(r"(\w+)=([-\d.]+|nan)", line) if v != "nan"})
            full = path.with_suffix("") / f"{cur}.summary.json"   # the log rounds to 4 places; tables round once, from here
            if full.exists():
                runs[cur].update({k: v for k, v in json.loads(full.read_text(encoding="utf-8")).items() if isinstance(v, float)})
            cur = None
            continue
        m = re.match(r"\s+(\S+) \(n=\d+\): (.*)", line)
        if m and base:
            ci[m.group(1)] = {mm.group(1): (float(mm.group(2)), float(mm.group(3)), float(mm.group(4)), mm.group(5) == "*")
                              for mm in re.finditer(r"(\w+) ([-+\d.]+) \[([-+\d.]+),([-+\d.]+)\](\*?)", m.group(2))}
    return runs, ci


def parse_kk_mean(path: Path, run: str, base: str) -> tuple[dict, dict]:
    """kk_mean_bootstrap.py log -> (3-run mean metrics of `run`, {metric: (diff, lo, hi, significant)} of `run` - `base` means)."""
    means, ci = {}, {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if m := re.match(rf"\s+{re.escape(run)} \(n=\d+\): (unit_ned_w=.*)", line):
            means = {k: float(v) for k, v in re.findall(r"(\w+)=([-\d.]+)", m.group(1))}
        elif m := re.match(rf"\s+{re.escape(run)} - {re.escape(base)} \(n=\d+\): (.*)", line):
            ci = {mm.group(1): (float(mm.group(2)), float(mm.group(3)), float(mm.group(4)), mm.group(5) == "*")
                  for mm in re.finditer(r"(\w+) ([-+\d.]+) \[([-+\d.]+),([-+\d.]+)\](\*?)", m.group(1))}
    return means, ci


def parse_mdp_mean(path: Path) -> dict:
    """mdp_mean2_bootstrap.py log, '## means' block -> {"KO": .., "Digit.": .., "Photo.": .., "dKO": (d, lo, hi, sig), ...} of arm A."""
    for line in path.read_text(encoding="utf-8").splitlines():
        if m := re.match(r"arm A mean\s+KO ([\d.]+) \| Digit\. ([\d.]+) \| Photo\. ([\d.]+)(.*)", line):
            d = {"KO": float(m.group(1)), "Digit.": float(m.group(2)), "Photo.": float(m.group(3))}
            for mm in re.finditer(r"d(KO|Digit\.|Photo\.) ([-+\d.]+) \[([-+\d.]+),([-+\d.]+)\](\*?)", m.group(4)):
                d["d" + mm.group(1)] = (float(mm.group(2)), float(mm.group(3)), float(mm.group(4)), mm.group(5) == "*")
            return d
    raise ValueError(f"no 'arm A mean' line in {path}")


def parse_mdp(path: Path) -> dict:
    """mdp_bootstrap.py log -> {run: {"KO": .., "Digit.": .., "Photo.": .., "dKO": (d, lo, hi, sig), ...}}."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"(\S+)\s+KO ([\d.]+) \| Digit\. ([\d.]+) \| Photo\. ([\d.]+)(.*)", line)
        if not m:
            continue
        d = {"KO": float(m.group(2)), "Digit.": float(m.group(3)), "Photo.": float(m.group(4))}
        for mm in re.finditer(r"d(KO|Digit\.|Photo\.) ([-+\d.]+) \[([-+\d.]+),([-+\d.]+)\](\*?)", m.group(5)):
            d["d" + mm.group(1)] = (float(mm.group(2)), float(mm.group(3)), float(mm.group(4)), mm.group(5) == "*")
        out.setdefault(m.group(1), []).append(d)
    return out


def parse_resolution(path: Path) -> dict:
    """mdp_resolution_control.py log -> {label: {"orig": score, "orig-none": "+d [lo, hi]*", "tools-orig": "..."}}."""
    out, label = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if m := re.match(r"(.+) xhigh: \d+ photos", line):
            label = m.group(1)
        elif label and (m := re.search(r"original ([\d.]+) \|", line)):
            out[label] = {"orig": float(m.group(1))}
        elif label and "deltas" in line:
            for k, v in re.findall(r"(original-none|tools-original) ([-+\d.]+ \[[^\]]+\]\*?)", line):
                out[label][k.replace("original", "orig")] = v
    return out


def f3(v):
    return "-" if v is None or v != v else f"{v:.3f}"   # nan: no output, no precision


def star(ci, run, metric):
    c = ci.get(run, {}).get(metric)
    return "*" if c and c[3] else ""


def table1(md, kk):
    E = KB / "vlm-cc" / "tasks"
    excl = {l.strip() for l in (KB / "exclude-tiis.txt").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}
    pages = sum(len(list(d.glob("*.txt"))) for d in E.iterdir() if d.is_dir() and d.name not in excl)
    chars = chars_all = 0
    with open(R / "kk" / "ALT.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            chars += int(float(row["gt_chars"]))
            chars_all += int(float(row["gt_chars_all"]))
    docs, tables = kk["ALT"]["docs"], kk["ALT"]["tables"]
    md += ["## Table 1. Evaluation sets", "",
           "| Set | Documents | Pages | Input | Data tables | Ground-truth characters (outside data tables) |", "|---|---|---|---|---|---|",
           f"| korea.kr, born-digital | {docs} | {pages} | PDF with text layer | {tables} | {chars_all:,} ({chars:,}) |",
           f"| korea.kr, image-only | {docs} | {pages} | PDF rebuilt from 2,400-pixel renderings | {tables} | {chars_all:,} ({chars:,}) |",
           "| MDPBench Korean, digital | 40 | 40 | page image | official ground truth | official ground truth |",
           "| MDPBench Korean, photographed | 40 source pages | 120 | photograph of a printed page | official ground truth | official ground truth |", "",
           "Data tables are tables of at least 2x2 cells, scored by TEDS; other text is scored by Unit NED, Recall and Precision. "
           "Characters are counted without whitespace.", ""]


def table3(md, kk, ci):
    md += ["## Table 6. korea.kr with the text layer (147 documents)", "",
           "| System | Mode | " + " | ".join(h for _, h in KK_METRICS) + " |", "|" + "---|" * (2 + len(KK_METRICS))]
    for run, (system, effort, mode) in KK_ROWS:   # effort in the system column, short modes: each row stays on one line
        r = kk.get(run)
        system = system.removeprefix("Claude ") + ("" if effort == "-" else f" {effort}")
        mode = {"single call + hint": "single + hint"}.get(mode, mode)
        if not r:
            md.append(f"| {system} | {mode} | " + " | ".join("missing" for _ in KK_METRICS) + " |")
            continue
        cells = [f3(r.get(m)) + (star(ci, run, m) if run != "ALT-2.5-mean" else "") for m, _ in KK_METRICS]   # ALT 2.5 is the reference
        md.append(f"| {system} | {mode} | " + " | ".join(cells) + " |")
    md += ["", "\\* 95% paired bootstrap CI of the difference from ALT (2.5) excludes 0 (resampling documents; kk-vs-alt25.log). ALT (2.5) is the mean of three "
           "frozen runs, and every row is compared with the per-document mean of those runs. Other rows are single runs. TEDS-S: TEDS on structure only. Recall and Precision: text outside data tables. Agent = Claude Code subagent or codex exec with tools; single call = "
           "one model call per page, no tools.", ""]


def table4(md, kk, scan_ci):
    cols = [("unit_ned_w", "Unit NED↓"), ("doc_ned", "Doc NED↓"), ("recall3", "Recall↑"), ("precision3", "Precision↑"),
            ("teds", "TEDS↑"), ("teds_s", "TEDS-S↑"), ("space_f1", "Space F1↑")]
    md += ["## Table 7. korea.kr with the text layer → image-only (147 documents)", "",
           "| System | " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * (1 + len(cols))]
    for run, label in [("ALT-2.5", "ALT (2.5)")] + [(n, dict(KK_ROWS)[n][0]) for n in NONVLM]:
        img = f"{run}-image"
        a, b = kk.get(run), kk.get(img)
        cells = [f"{f3(a.get(m))} → {f3(b.get(m))}" + (star(scan_ci, img, m) if run != "ALT-2.5" else "") for m, _ in cols]
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    md += ["", "\\* image-only value differs from ALT (2.5) on the same images (95% paired bootstrap CI excludes 0; kk-scan-vs-alt25.log). "
           "ALT (2.5) is one frozen run (one image-only run; kk-scan-alt25.log), and its text-layer value is that run, not the three-run mean of the previous table.", ""]


def table5(md, mdp, pairs, alt25, vs25):
    runs25 = [mdp[n][0]["KO"] for n in ("alt25-mdp-clean", "alt25-mdp-rep2-clean", "alt25-mdp-rep3-clean")]
    dtxt = lambda d: f"{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]{'*' if d[3] else ''}"
    md += ["## Table 8. MDPBench Korean, ALT, non-VLM parsers and a document VLM (160 pages)", "",
           "| System | KO↑ | Digital↑ | Photographed↑ | ΔKO vs ALT [95% CI] |", "|---|---|---|---|---|",
           f"| ALT (2.5) | mean of 3 runs: {alt25['KO']:.1f} (runs {', '.join(f'{v:.1f}' for v in runs25)}) | {alt25['Digit.']:.1f} | {alt25['Photo.']:.1f} | - |"]
    for run, label in [("alt25-mdp-2400-clean", "ALT (2.5), 2,400-px pages (one run)")] + [(NONVLM_MDP[n], dict(KK_ROWS)[n][0]) for n in NONVLM] + \
            [("monkeyocrv2-s-mdp", dict(KK_ROWS)["monkeyocrv2-s"][0])]:
        r = vs25[run][0]
        md.append(f"| {label} | {r['KO']:.1f} | {r['Digit.']:.1f} | {r['Photo.']:.1f} | {dtxt(r['dKO'])} |")
    md += ["", "\\* CI of the difference from ALT (2.5), the per-page mean of its three runs, excludes 0 (resampling the 40 source documents; "
           "mdp-vs-alt25.log); the ALT (2.5) row shows the mean of three runs over the same 160 pages. ALT (2.5) uses pages rendered at "
           "3072 pixels; the 2,400-px row is one run of the same frozen settings on the 2,400-pixel pages (mdp-alt25-2400.log).", "",
           "## Table 9. MDPBench Korean, commercial models: agent and single call (160 pages)", "",
           "| System | Agent KO | Agent photo | Single KO | Single photo | ΔKO single − agent [95% CI] |",
           "|---|---|---|---|---|---|"]
    for system, effort, ag, singles in MDP_CONFIGS:
        a = mdp[ag][0]
        s = [mdp[n][0] for n in singles if n in mdp]
        sko = " / ".join(f"{x['KO']:.1f}" for x in s) or "-"
        sph = " / ".join(f"{x['Photo.']:.1f}" for x in s) or "-"
        dd = [pairs[(ag, n)] for n in singles if (ag, n) in pairs]
        dtxt = " / ".join(f"{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]{'*' if d[3] else ''}" for d in dd) or "-"
        md.append(f"| {system.removeprefix('Claude ')} {effort} | {a['KO']:.1f} | {a['Photo.']:.1f} | {sko} | {sph} | {dtxt} |")
    md += ["", "KO is the official MDPBench score (formula CDM excluded); CIs resample the 40 source documents. "
           "Two values = two single-call runs of the same setting. Agentic Opus 5.5 high: 150 pages at high, 10 at medium.", ""]


def table7(md):
    import ocr_audit
    from tool_control import KEYS, compare, fmt
    agent_ocr = ocr_audit.agent_runs()
    res = parse_resolution(R / "mdp-resolution-control.log")
    md += ["## Table 10. Image-tools and resolution control on the MDPBench photographs (GPT, xhigh effort, 120 photographs)", "",
           "| Model | No tools | Original detail, no tools | Image tools | Agent | Original − no tools [95% CI] | Image tools − original [95% CI] | Photos with tool calls |",
           "|---|---|---|---|---|---|---|---|"]
    notes = []
    for key, model, label in KEYS:
        r = compare(key, model, agent_ocr=agent_ocr)
        if r is None:
            md.append(f"| {label} | running | | | | | | |")
            continue
        o = res.get(label)
        orig, d_orig, d_tools = (f"{o['orig']:.1f}", o["orig-none"], o["tools-orig"]) if o else ("-", "-", "-")
        md.append(f"| {label} | {r['none']:.1f} | {orig} | {r['tools']:.1f} | {r['agent']:.1f} | {d_orig} | {d_tools} | "
                  f"{r['used']} |")
        if r["clean"] < r["photos"]:
            notes.append(f"{label}: OCR engine called in {sum(r['ocr_tools'].values())} image-tools and "
                         f"{r['ocr_agent']['read'] + r['ocr_agent']['called']} agent sessions ({r['ocr_tools']['read']} and "
                         f"{r['ocr_agent']['read']} with Korean output), {r['ocr_agent']['untraced']} agent sessions untraced; "
                         f"on the other {r['clean']} photographs, image tools − no tools = {fmt(r['clean_tools-none'])} and "
                         f"agent − image tools = {fmt(r['clean_agent-tools'])}.")
    ran = ", ".join(label for _, _, label in KEYS if label in res)
    md += ["", "Mean official per-page scores x100 on the photographs; CIs resample the 40 source documents. Image tools: the single call "
           "with code execution, shell and image viewer on (tool_control.py). Original detail, no tools: the single call without tools with the "
           "photograph attached at detail \"original\" (about 10.1 MP, against 2.5 MP at \"high\" and the 24.5 MP file the tools could open; "
           "Codex CLI 0.170 against 0.164 for the other columns; mdp-resolution-control.log); run for " + ran + "; \"-\" = not run. " + " ".join(notes), ""]


# ALT's model step by step (nt_run.py oss, 2026-11-13): (label, korea.kr run, MDPBench evaluator run)
LADDER = [("MDPBench prompt", "nt-qwen38-plain", "nt-qwen38-plain-mdp"),
          ("MDPBench prompt, fences removed", "nt-qwen38-plain-unfenced", None),
          ("ALT 2.5 prompt, no hint", "nt-alt25-nohint", "nt-alt25-mdp"),
          ("ALT 2.5 prompt and hint", "nt-alt25-hint", "="),
          ("ALT 2.5 pipeline", "ALT-2.5", "alt25-mdp-clean")]


def table8(md):
    """Table 4: Qwen3.8-27B from MDPBench's general-VLM prompt to the ALT 2.5 pipeline. * = differs from the setting above (95% paired CI)."""
    old, _ = parse_kk(R / "kk-oss-hint.log")                   # MDPBench prompt row (fenced output)
    lad, lad_ci = parse_kk(R / "ladder-alt25.log")             # later blocks of a run overwrite earlier ones: lad_ci[run] = run - row above
    lad["nt-qwen38-plain"] = old["nt-qwen38-plain"]
    lad_ci.pop("nt-qwen38-plain-unfenced", None)              # rescores the row above; not compared with it
    mdp = {}                                                   # MDPBench: last line of each run in ladder-alt25.log = against the row above
    for line in (R / "ladder-alt25.log").read_text(encoding="utf-8").splitlines():
        if (m := re.match(r"(\S+)\s+KO ([\d.]+) \|", line)) and "Digit." in line:
            d = re.search(r"dKO [-+\d.]+ \[[-+\d.]+,[-+\d.]+\](\*?)", line)
            mdp[m.group(1)] = (float(m.group(2)), bool(d) and d.group(1) == "*")
    md += ["## Table 4. ALT's model from a generic prompt to the ALT 2.5 pipeline (Qwen3.8-27B; korea.kr 147 documents, MDPBench 160 pages)", "",
           "| Setting | " + " | ".join(h for _, h in KK_METRICS) + " | KO↑ |", "|" + "---|" * (2 + len(KK_METRICS))]
    for label, run, mrun in LADDER:
        r = lad[run]
        cells = [f3(r.get(m)) + ("*" if lad_ci.get(run, {}).get(m, (0, 0, 0, False))[3] else "") for m, _ in KK_METRICS]
        ko = "-" if mrun is None else "= row above" if mrun == "=" else f"{mdp[mrun][0]:.1f}" + ("*" if mdp[mrun][1] else "")
        md.append(f"| {label} | " + " | ".join(cells) + f" | {ko} |")
    md += ["", "\\* differs from the setting above (95% paired bootstrap CI excludes 0; ladder-alt25.log); the fences-removed row rescores the output of the "
           "row above and is not compared with it. MDPBench: each value against the previous one; pages carry no hint, so the hint row equals the "
           "no-hint row. Single calls cap images at 2,400 px; the pipeline renders at 3,072 px and adds an orientation call.", ""]


DELTA = re.compile(r"([-+]\d+\.\d+) \[([-+]\d+\.\d+), ?([-+]\d+\.\d+)\]( ?\*)?")


def dev_cell(text: str, start: str, end: str, row: str, col: int) -> str:
    """'delta [lo, hi]*' from column `col` of the first table row starting with `row` between the markers `start` and `end`."""
    sec = text[text.index(start):]
    sec = sec[:sec.index(end)] if end else sec
    line = next(l for l in sec.splitlines() if l.startswith(row))
    m = DELTA.search(line.split("|")[col + 1].replace("**", ""))
    return f"{m.group(1)} [{m.group(2)}, {m.group(3)}]{'*' if m.group(4) else ''}"


def table_levers(md):
    """ALT 2.5 levers on the development sets (dev-set tuning logs; Flash-Next = second-model check, not used for decisions)."""
    kk, ph, fz, fk, fp = (( DEV / n).read_text(encoding="utf-8") for n in ("tune-kk.md", "tune-photo.md", "frozen.md", "fn-kk.md", "fn-photo.md"))
    K = lambda run, c: dev_cell(kk, "## Results vs V0 (", "### Same runs vs V0b", f"| {run} |", c)          # c: 1 unit_ned_w, 2 doc_ned, 3 teds, 4 teds_s
    F = lambda run, c: dev_cell(fk, "## Results vs Flash-Next V0", "Other per-run values", f"| {run} | 40 |", c + 1)
    P = lambda run, c: dev_cell(ph, "## Results", "**Baseline used", f"| {run} |", c)                          # c: 5 d overall, 6 d digital, 7 d photographed
    Q = lambda run, c: dev_cell(fp, "## Result", "Reading, without", f"| {run} |", c - 1)                    # c as for P: fn-photo has one column fewer before the deltas
    V = lambda label: dev_cell(fz, "## VF results vs V0", "### Cost vs the baseline", f"| {label}", 3)
    rows = [
        ("HTML tables", "TABLE_FORMAT=html", "TEDS " + K("V1", 3), "TEDS " + F("V1", 3), "kept"),
        ("HTML tables", "same, structure only", "TEDS-S " + K("V1", 4), "TEDS-S " + F("V1", 4), "cost, accepted"),
        ("Gov prompt", "PROMPT_PROFILE=gov, alone", "Doc NED " + K("V2", 2), "Doc NED " + F("V2", 2), "kept"),
        ("Gov prompt", "on top of HTML tables, vs HTML tables", "Doc NED " + dev_cell(kk, "### Direct contrasts", None, "| V12 - V1 |", 1), "-", "kept"),
        ("Text-layer layout", "TEXT_LAYER_MODE=layout", "TEDS " + K("V3", 3), "TEDS " + F("V3", 3), "dropped"),
        ("Page long side", "PAGE_MAX_SIDE=1600", "photo " + P("R1600-jp", 7), "-", "dropped"),
        ("Page long side", "PAGE_MAX_SIDE=3072", "photo " + P("R3072-jp", 7), "photo " + Q("V4a-3072-jp", 7), "kept"),
        ("Page long side", "same, digital pages", "digital " + P("R3072-jp", 6), "digital " + Q("V4a-3072-jp", 6), "kept"),
        ("Page long side", "PAGE_MAX_SIDE=4096", "photo " + P("R4096-jp", 7), "photo " + Q("V4a-4096-jp", 7), "not kept"),
        ("Orientation", "IMAGE_ORIENT=auto", "photo " + P("Oauto3072-jp", 7), "photo " + Q("V4b-auto-jp", 7), "kept"),
        ("Orientation", "IMAGE_ORIENT=exif", "photo " + P("Oexif3072-jp", 7), "-", "dropped (no-op)"),
        ("Tiles", "IMAGE_TILES=2", "photo " + P("T2-jp", 7), "photo " + Q("V4c-tiles-jp", 7), "dropped"),
        ("All kept levers, frozen", "ALT 2.5, korea.kr", "TEDS " + V("TEDS (higher)") + "; Doc NED " + V("Doc NED (lower)") + "; TEDS-S " + V("teds_s (not primary)"), "-", "frozen"),
        ("All kept levers, frozen", "ALT 2.5, photographed", "photo " + V("photographed (primary)"), "-", "frozen"),
    ]
    md += ["## Table 5. ALT 2.5 levers on the development sets (effect of each setting, 95% paired bootstrap interval)", "",
           "| Lever | Setting | Qwen3.8-27B | Flash-Next | Decision |", "|---|---|---|---|---|"]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    md += ["", "\\* interval excludes 0 (resampling the development documents). korea.kr development set: 40 documents, 167 pages, difference from "
           "the setting with all four switches off (V0). Japanese photograph development set: 160 images, 120 photographed; difference from the code with all four switches off "
           "on the same staged images (V0b-jp). Flash-Next (Qwen3.8-Flash-Next-FP8) is a second-model check against its own V0 and was not used "
           "for any decision; \"-\" = not run. All development photographs are at most 2,048 pixels, so the photo requests for the page-length "
           "settings were identical to the baseline and their photograph differences are run-to-run noise (identical requests scored 60.95 to 63.11 "
           "on photographed pages); the effect of 3072 was measured on digital pages only. Tiles did not fire on any development photograph; "
           "no development file carries an EXIF orientation tag. The frozen rows are one run each. HTML tables lower TEDS-S. The levers were tuned "
           "on these development sets, not on the test sets.", ""]


KOOCR_ROWS = [("group:tables", "Tables (group)"), ("group:text", "Text (group)"), ("group:hand", "Handwriting (group)"),
              ("group:order", "Reading order (group)"), ("total", "Total (v3)"), ("gwanbo_table", "gwanbo_table (gazette tables)"),
              ("kostat_wide", "kostat_wide (KOSTAT tables)"), ("tables", "tables (generic tables)"), ("kdi_headings", "kdi_headings (KDI reports)")]


def table11(md):
    """KoOCR-Bench v2 public split (877 pages), bare Qwen3.8-27B vs ALT after the MDPBench cleaner (koocr-v2-clean-cluster.log),
    with the raw-output difference (koocr-v2-cluster.log) as a last column (paired source-document bootstrap, benchmark's own scorer)."""
    def load(name):
        rows = {}
        for line in (R / name).read_text(encoding="utf-8").splitlines():
            f = line.split("\t")
            if len(f) == 9 and f[1] in ("slice", "group", "total"):
                rows[f[0]] = f
        return rows
    rows, raw = load("koocr-v2-clean-cluster.log"), load("koocr-v2-cluster.log")
    md += ["## Table 11. KoOCR-Bench v2, public split (877 pages, image input): bare Qwen3.8-27B and ALT", "",
           "| Slice or group | Pages | Bare | ALT | ALT − bare [95% CI] | Raw |", "|---|---|---|---|---|---|"]
    for key, label in KOOCR_ROWS:
        _, _, n, alt, bare, d, lo, hi, sig = rows[key]
        rd, rsig = raw[key][5], raw[key][8]
        md.append(f"| {label} | {n or 877 if key == 'total' else n or '-'} | {float(bare):.3f} | {float(alt):.3f} | "
                  f"{float(d):+.3f} [{float(lo):+.3f}, {float(hi):+.3f}]{'*' if sig == '*' else ''} | "
                  f"{float(rd):+.3f}{'*' if rsig == '*' else ''} |")
    md += ["", "\\* interval excludes 0 (10,000 paired bootstrap resamples of source documents within each slice; the two handwriting "
           "slices form one stratum, so the 8 images they share are drawn together; CSAT has only 4 source documents, too few for a reliable interval). Scores from the benchmark's own scorer with "
           "its v3 weights (grid-table slices: mean of the GriTS grid-shape and cell-text scores; text slices, including gwanbo_table, 1 − CER; CSAT pages also count kept answer marks; 1.000 best). The benchmark is vendor-run (Schift; not peer reviewed; the "
           "vendor also lists its own engine) and takes images only, so ALT's text-layer hint is not used. One run per engine. Public split: "
           "877 of 1,070 pages; the board's scores cover all 1,070 pages and are not comparable. Group rows are weighted means of the slices in each group "
           "(tables 4, text 6, handwriting 2); reading order is unit-weighted over all slices; the total is the v3 weighted total. Both engines' outputs "
           "were passed through the cleaner used for every MDPBench output, applied post hoc (results/tiis/koocr-v2-clean-cluster.log); the last column is "
           "the difference on the uncleaned outputs (results/tiis/koocr-v2-cluster.log; total -0.033 [-0.054, -0.013]*).", ""]


TABLE2 = ['| System | Version | Input and text source | Mode | Effort |', '|---|---|---|---|---|', '| ALT (2.5) | Qwen3.8-27B, vLLM 0.28, 2 × A100 80 GB | page image + text-layer hint | one call per page, plus an orientation call | thinking off |', '| docling | 2.142.0 | PDF: text layer; RapidOCR 3.10.0 (PP-OCRv5 Korean) | pipeline | - |', '| Marker | 1.10.2 (Surya 0.17.1) | PDF: text layer or Surya, per page | pipeline | - |', '| MinerU | 2.7.6, pipeline backend | PDF: text layer or PaddleOCR, per document | pipeline | - |', '| PyMuPDF4LLM | 1.28.2 | PDF: text layer | - | - |', '| opendataloader-pdf | 2.5.16 | PDF: text layer | - | - |', '| MonkeyOCRv2-S-Parsing | 0.6B, commit da96afe, vLLM 0.25.1, 1 × H200 | page image only (korea.kr: PDF rendered by the parser, no text layer) | layout, then one call per block | - |', '| Claude Sonnet 5.5, Opus 5.5, Fable 5.1 | Claude Code 2.1 | page image + hint | agent; single call | medium, high, xhigh |', '| GPT-5.6 Sol, GPT-6.1 Sol, GPT-6 Astra, GPT-6.1 Terra | Codex CLI 0.163-0.164 (0.170: original detail) | page image + hint | agent; single call, also with image tools | low, medium, xhigh |', "| Qwen3.8-27B (ALT's model) | as ALT, without its pipeline | page image; ALT's prompt with or without hint, or MDPBench's prompt | single call | thinking off |"]
TABLE3 = ['| Mode | Prompt as | Instructions | Pages/ session | File name | Readable beyond image | OCR access | Image |', '|---|---|---|---|---|---|---|---|', '| ALT (2.5) | system | none | 1 | none | nothing | no | 3,072 px |', '| Single call, Claude | system | none | 1 | none | nothing | no | ≤ 3.75 MP |', '| Single call, GPT | instructions | none | 1 | hashed | nothing | no | 1,824×1,368 |', '| Image tools, GPT | instructions | none | 1 | hashed | whole disk, original | yes | 1,824×1,368 |', '| Agent, GPT | user message | AGENTS.md | 1 | original | whole disk; web | yes | 1,824×1,368 |', '| Agent, Claude | file read | CLAUDE.md | 4 to 12 | original | whole disk; network | yes | 2,000 px |', '| Single call, GPT, original detail | instructions | none | 1 | page.jpg | nothing | no | 3,669×2,752 |', '| GPT-5.6 Sol, isolated | agent or tools | AGENTS.md (agent) | 1 | page.jpg | full-res. copy only | no | 1,824×1,368 |']


def table_static(md):
    """Tables 2 and 3: engine settings and call-mode conditions (from the run manifests, alt-dev/frozen.md and Section 4.3)."""
    md += ["## Table 2. Engines and settings", ""] + TABLE2 + [""]
    md += ["## Table 3. Conditions per call mode on MDPBench", ""] + TABLE3 + [""]


def sync(tables_md: str) -> int:
    """Replace the table bodies under each 'Table: Table N.' caption of the manuscript; returns the number replaced."""
    bodies = {}
    for m in re.finditer(r"^## Table (\d+)\..*?\n\n((?:\|.*\n)+)", tables_md, re.M):
        bodies[m.group(1)] = m.group(2)
    text = MANUSCRIPT.read_text(encoding="utf-8")
    n = 0
    for num, body in bodies.items():
        pat = re.compile(rf"(^Table: Table {num}\..*\n\n)((?:\|.*\n)+)", re.M)
        text, k = pat.subn(lambda m: m.group(1) + body, text)
        n += k
    MANUSCRIPT.write_text(text, encoding="utf-8")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", action="store_true", help="also replace the table bodies in paper/manuscript-tiis.md")
    a = ap.parse_args()
    kk, ci = parse_kk(R / "kk.log")
    kk_dv, _ = parse_kk(R / "kk-docvlm.log")   # MonkeyOCRv2-S, image only (values; stars from kk-vs-alt25.log)
    kk["monkeyocrv2-s"] = kk_dv["monkeyocrv2-s"]
    kk_a, _ = parse_kk(R / "kk-alt25.log")              # ALT 2.5, one frozen run
    kk["ALT-2.5"] = kk_a["ALT-2.5"]                     # single run: Table 7 text-layer side
    ci6 = {}   # Table 6 stars: every row against the ALT 2.5 three-run per-document mean
    for run, _ in KK_ROWS[1:]:
        ci6[run] = parse_kk_mean(R / "kk-vs-alt25.log", "ALT-2.4" if run == "ALT-2.4-mean" else run, "ALT-2.5")[1]
    # three-run means: the average of the runs' full-precision summaries (equal to the per-document mean because every run
    # has the same documents and tables); the log rounds to 4 places, and rounding that again to 3 can be off by one digit
    for run, name, files in [("ALT-2.5-mean", "ALT-2.5", ["kk-alt25/ALT-2.5", "kk-alt25-rep2/ALT-2.5-rep2", "kk-alt25-rep3/ALT-2.5-rep3"])]:
        js = [json.loads((R / f"{f}.summary.json").read_text(encoding="utf-8")) for f in files]
        kk[run] = {m: sum(j[m] for j in js) / len(js) for m, _ in KK_METRICS}
        logged = parse_kk_mean(R / "kk-vs-alt25.log", name, "-")[0]
        assert all(abs(kk[run][m] - logged[m]) <= 5e-5 for m, _ in KK_METRICS), (run, kk[run], logged)
    kk_s, _ = parse_kk(R / "kk-scan-alt25.log")
    kk["ALT-2.5-image"] = kk_s["ALT-2.5-image"]
    _, scan_ci = parse_kk(R / "kk-scan-vs-alt25.log")   # each image-only run against the ALT 2.5 image-only run
    alt25 = parse_mdp_mean(R / "mdp-alt25-mean.log")                      # three-run ALT 2.5 mean (values)
    vs25 = parse_mdp(R / "mdp-vs-alt25.log")                              # Table 8 rows against the three-run ALT 2.5 mean
    mdp_runs = parse_mdp(R / "mdp-alt25-mean.log")
    mdp = parse_mdp(R / "mdp-bootstrap.log")
    mdp.update({k: v for k, v in mdp_runs.items() if k.startswith("alt25")})   # the three ALT 2.5 runs, for the run list
    pairs = {}
    lines = (R / "mdp-nt-vs-agentic.log").read_text(encoding="utf-8").splitlines()
    for b, r in zip(lines[0::2], lines[1::2]):
        bn, rn = b.split()[0], r.split()[0]
        m = re.search(r"dKO ([-+\d.]+) \[([-+\d.]+),([-+\d.]+)\](\*?)", r)
        pairs[(bn, rn)] = (float(m.group(1)), float(m.group(2)), float(m.group(3)), m.group(4) == "*")
    md = ["# Tables for the TIIS manuscript", "", "Generated by make_tables_tiis.py from results/tiis/ (do not edit by hand).", ""]
    table1(md, kk)
    table_static(md)
    table8(md)
    table_levers(md)
    table3(md, kk, ci6)
    table4(md, kk, scan_ci)
    table5(md, mdp, pairs, alt25, vs25)
    table7(md)
    table11(md)
    OUT.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", OUT)
    if a.sync:
        print("manuscript tables replaced:", sync(OUT.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
