#!/usr/bin/env python3
"""Figures for the TIIS manuscript (paper/outline-tiis.md). Writes paper/figures-tiis/figN.{pdf,png}.

Fig. 1 ALT pipeline and evaluation design (schematic), Fig. 2 logical vs visible table (structure of a real GT table,
text replaced by role names), Fig. 3 text-layer dependence, Fig. 4 agent vs single call and the tool-only control.
Data come only from results/tiis/ (score_tiis.sh) and tool_control.py.
Style: white background, light vertical grid, no frames; blue = ALT (frozen ALT 2.5), one hue per family.
usage: .venv-mdp/bin/python -I make_figures_tiis.py [1 2 3 4]
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

KB = Path(__file__).resolve().parent
sys.path.insert(0, str(KB))
OUT = KB / "paper" / "figures-tiis"
OUT.mkdir(exist_ok=True)
R = KB / "results" / "tiis"
INK, INK2, MUTED, LIGHT, GRID = "#222222", "#5b5b5b", "#a3a3a3", "#f2f3f5", "#e6e6e6"
FAM = {"ALT": "#1f5fbf", "Claude": "#d4733a", "GPT": "#1f9a78", "non-VLM": "#7a68a8", "DocVLM": "#c0951a"}
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7.2, "legend.fontsize": 6.8, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "xtick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 0, "ytick.major.pad": 4,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
                     "axes.grid": False})
WIDTH = 5.7   # inches, text width of the TIIS Word template (A4, 3.5 + 3.0 cm side margins)


def _mean_line(log, label):
    m = re.search(rf"^{label}\s+KO ([\d.]+) \| Digit\. ([\d.]+) \| Photo\. ([\d.]+)", (R / log).read_text(encoding="utf-8"), re.M)
    return dict(zip(("KO", "Digit.", "Photo."), map(float, m.groups())))


def alt25_mean():
    """Three-run frozen ALT 2.5 mean (3,072-px pages) from results/tiis/mdp-alt25-mean.log."""
    return _mean_line("mdp-alt25-mean.log", "arm A mean")


def tag(ax, s, x=0.0, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left", color=INK)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def box(ax, x, y, w, h, text, edge="none", fill=LIGHT, size=6.8, weight="normal", lw=0.9, ls="-", color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.2", facecolor=fill, edgecolor=edge,
                                linewidth=lw, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight=weight, linespacing=1.3, color=color)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, color=MUTED, linewidth=0.8,
                                 shrinkA=1.2, shrinkB=1.2))


def xgrid(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig1():
    """(a) ALT pipeline with the ALT 2.5 switches, (b) evaluation matrix: which engine family ran on which input."""
    fig = plt.figure(figsize=(WIDTH, 2.95))
    a = fig.add_axes([0, 0.66, 1, 0.29]); b = fig.add_axes([0, 0.0, 1, 0.58])
    for ax in (a, b):
        ax.set_xlim(0, 100); ax.axis("off")
    a.set_ylim(0, 22)
    blue = FAM["ALT"]
    steps = [(0.0, 9.0, "PDF or\npage image", {}),
             (12.0, 11.5, "Render page\n≤ 3,072 px", {}),
             (26.5, 11.0, "Orientation\ncheck", {}),
             (40.5, 10.5, "Text layer\n(if present)", {}),
             (54.0, 23.5, "One VLM call per page\nQwen3.8-27B, on-premise\nprompt + image + text hint", dict(edge=blue, fill="#e9f0fb")),
             (80.5, 9.5, "Post-\nprocess", {}),
             (92.5, 7.5, "Mark-\ndown", {})]
    y0, h = 7.0, 12.0
    for x, w, t, kw in steps:
        box(a, x, y0, w, h, t, **kw)
    for (x, w, *_), (nx, *_) in zip(steps, steps[1:]):
        arrow(a, x + w, y0 + h / 2, nx, y0 + h / 2)
    # ALT 2.5 switches, written under the step they change
    notes = [(26.5, 11.0, "model call, turns\nsideways pages"), (54.0, 23.5, "government-document prompt,\nHTML tables with merged cells"),
             (80.5, 9.5, "fences,\nfigures")]
    for x, w, t in notes:
        a.text(x + w / 2, y0 - 1.6, t, ha="center", va="top", fontsize=6.0, color=INK2, linespacing=1.2)
    tag(a, "(a) ALT pipeline", 0.0, 0.93)

    # (b) rows: inputs; columns: engine families grouped under three headers
    b.set_ylim(0, 60)
    groups = [("Non-VLM", ["text layer", "OCR"], FAM["non-VLM"]), ("ALT", ["pipeline"], blue),
              ("Open VLMs", ["Qwen,\nsingle call", "Monkey-\nOCRv2-S"], INK2),
              ("Commercial (Claude, GPT)", ["single\ncall", "image\ntools", "agent"], INK2)]
    colc = [FAM["non-VLM"], FAM["non-VLM"], blue, FAM["ALT"], FAM["DocVLM"], INK2, INK2, INK2]
    rows = [("korea.kr, text-layer PDF", "147 documents, 610 pages", ["", "", "", "3", "1", "7", None, "13"]),
            ("korea.kr, image-only PDF", "same pages", ["", "", "", None, None, None, None, None]),
            ("MDPBench Korean, digital", "40 pages", ["", "", "", "2", "1", "11", None, "13"]),
            ("MDPBench Korean, photographs", "120 pages", ["", "", "", "2", "1", "11", "4", "13"]),
            ("KoOCR-Bench v2, public split", "877 page images, 12 slices", [None, None, "", "1", None, None, None, None])]
    x0, cw = 30.0, 8.6
    xc = [x0 + cw * (j + 0.5) for j in range(8)]; xend = x0 + cw * 8
    top, gh, sh, rh = 59.0, 7.0, 10.0, 8.3
    j = 0
    for g, subs, c in groups:
        xa, xb = x0 + cw * j + 0.8, x0 + cw * (j + len(subs)) - 0.8
        b.text((xa + xb) / 2, top - gh / 2, g, ha="center", va="center", fontsize=6.6, color=c, fontweight="bold")
        b.plot([xa, xb], [top - gh, top - gh], color=c, linewidth=0.8, alpha=0.7)
        for k, t in enumerate(subs):
            b.text(xc[j + k], top - gh - sh / 2, t, ha="center", va="center", fontsize=6.4, color=INK2, linespacing=1.15)
        j += len(subs)
    ytab = top - gh - sh
    for i, (t, sub, cells) in enumerate(rows):
        ya, yb = ytab - rh * (i + 1), ytab - rh * i
        if i % 2 == 0:
            b.add_patch(Rectangle((0, ya), xend, rh, facecolor=LIGHT, edgecolor="none", zorder=0))
        yc = (ya + yb) / 2
        b.text(1.0, yc + 1.45, t, ha="left", va="center", fontsize=6.8, color=INK)
        b.text(1.0, yc - 1.75, sub, ha="left", va="center", fontsize=6.1, color=INK2)
        for jj, v in enumerate(cells):
            if v is None:
                b.text(xc[jj], yc, "–", ha="center", va="center", fontsize=7, color=MUTED)
            elif v:
                b.plot([xc[jj] - 1.5], [yc], marker="o", markersize=4.6, color=colc[jj], linestyle="none", zorder=2)
                b.text(xc[jj] + 0.3, yc, v, ha="left", va="center", fontsize=6.4, color=INK2)
            else:
                b.plot([xc[jj]], [yc], marker="o", markersize=4.6, color=colc[jj], linestyle="none", zorder=2)
    tag(b, "(b) Evaluation matrix", 0.0, 1.0)
    save(fig, "fig1")


def grid(ax, cols_w, cells, dotted, nrows):
    """cells: [(row, col, rowspan, colspan, text)]; dotted: [(x0, y0, x1, y1)] cell edges without a ruling."""
    ax.set_xlim(-0.1, sum(cols_w) + 0.1); ax.set_ylim(-0.1, nrows + 0.1); ax.axis("off")
    xs = [sum(cols_w[:i]) for i in range(len(cols_w) + 1)]
    for r, c, rs, cs, t in cells:
        x0, x1 = xs[c], xs[c + cs]
        y0 = nrows - r - rs
        ax.add_patch(Rectangle((x0, y0), x1 - x0, rs, facecolor="white", edgecolor=INK, linewidth=0.7))
        ax.text((x0 + x1) / 2, y0 + rs / 2, t, ha="center", va="center", fontsize=6.8)
    for x0, y0, x1, y1 in dotted:
        ax.plot([xs[x0], xs[x1]], [nrows - y0, nrows - y1], color="white", linewidth=1.3, zorder=3)
        ax.plot([xs[x0], xs[x1]], [nrows - y0, nrows - y1], color=MUTED, linewidth=0.7, linestyle=(0, (2, 2)), zorder=4)


def fig2():
    """Structure of a real contact table (156782633) and a title box; text replaced by role names."""
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 1.9), gridspec_kw={"width_ratios": [3.2, 1.0], "hspace": 0.9, "wspace": 0.15})
    cw = [1.5, 1.7, 1.1, 1.0, 1.0, 1.4]
    logical = [(0, 0, 1, 1, "Department"), (0, 1, 1, 1, "Office A"), (0, 2, 1, 1, "Head"), (0, 3, 1, 1, "Title"), (0, 4, 1, 1, "Name"), (0, 5, 1, 1, "Phone"),
               (1, 0, 1, 1, ""), (1, 1, 1, 1, "Office B"), (1, 2, 1, 1, "Contact"), (1, 3, 1, 1, "Title"), (1, 4, 1, 1, "Name"), (1, 5, 1, 1, "Phone")]
    # edges no cell draws (HWPX borders of 156782633): between the rows in columns 0-1, title|name and name|phone
    rows_unruled = [(0, 1, 1, 1), (1, 1, 2, 1)]
    cols_unruled = [(4, 0, 4, 1), (5, 0, 5, 1), (4, 1, 4, 2), (5, 1, 5, 2)]
    visible = [(0, 0, 2, 1, "Department"), (0, 1, 1, 1, "Office A"), (0, 2, 1, 1, "Head"), (0, 3, 1, 1, "Title"), (0, 4, 1, 1, "Name"), (0, 5, 1, 1, "Phone"),
               (1, 1, 1, 1, "Office B"), (1, 2, 1, 1, "Contact"), (1, 3, 1, 1, "Title"), (1, 4, 1, 1, "Name"), (1, 5, 1, 1, "Phone")]
    grid(axes[0, 0], cw, logical, rows_unruled + cols_unruled, 2)
    grid(axes[1, 0], cw, visible, [(1, 1, 2, 1)] + cols_unruled, 2)   # unruled edges between two texts are kept
    tw = [0.5, 2.4, 0.5]
    grid(axes[0, 1], tw, [(0, 0, 1, 1, ""), (0, 1, 1, 1, "Press release"), (0, 2, 1, 1, "")], [(1, 0, 1, 1), (2, 0, 2, 1)], 1)
    grid(axes[1, 1], [sum(tw)], [(0, 0, 1, 1, "Press release")], [], 1)
    axes[0, 1].set_ylim(-0.6, 1.6); axes[1, 1].set_ylim(-0.6, 1.6)
    tag(axes[0, 0], "(a) Contact table, HWPX grid (2 × 6)", 0.0, 1.06)
    tag(axes[1, 0], "(b) Visible table (2 × 6, one vertical merge)", 0.0, 1.06)
    tag(axes[0, 1], "(c) Title box (1 × 3)", 0.0, 0.85)
    tag(axes[1, 1], "(d) Visible (1 × 1)", 0.0, 0.85)
    save(fig, "fig2")


def dumbbell(ax, y, x_from, x_to, color, size=4.8, lw=2.4):
    """Filled marker at x_from, hollow marker at x_to, joined by a soft bar (one row of a dumbbell chart)."""
    ax.plot([x_from, x_to], [y, y], color=color, linewidth=lw, alpha=0.28, solid_capstyle="round", zorder=1)
    ax.plot(x_from, y, "o", color=color, markersize=size, zorder=3)
    ax.plot(x_to, y, "o", markerfacecolor="white", markeredgecolor=color, markersize=size, markeredgewidth=1.2, zorder=3)


def legend_markers(ax, filled, hollow, loc, **kw):
    ax.plot([], [], "o", color=INK2, markersize=4.6, label=filled)
    ax.plot([], [], "o", markerfacecolor="white", markeredgecolor=INK2, markersize=4.6, markeredgewidth=1.2, label=hollow)
    ax.legend(loc=loc, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.3, **kw)


def separators(ax, ys):
    for y in ys:
        ax.axhline(y, color=GRID, linewidth=0.6, zorder=0)


def bold_alt25(ax):
    for t in ax.get_yticklabels():
        if t.get_text().startswith("ALT"):
            t.set_fontweight("bold"); t.set_color(FAM["ALT"])


def fig3():
    """Text-layer dependence: (a) korea.kr recall with the text layer and image-only, (b) MDPBench digital vs photographed."""
    import json
    from matplotlib.transforms import blended_transform_factory
    from make_tables_tiis import parse_kk, parse_mdp
    kk, _ = parse_kk(R / "kk.log")
    # ALT 2.5: first frozen run on both inputs, as in Table 7 (ALT 2.4 has one image-only run as well)
    a25 = json.loads((R / "kk-alt25" / "ALT-2.5.summary.json").read_text())["recall3"]
    a25i = json.loads((R / "kk-scan-alt25" / "ALT-2.5-image.summary.json").read_text())["recall3"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), gridspec_kw={"wspace": 1.2, "width_ratios": [1.0, 1.0]})
    rows = [("ALT", a25, a25i, FAM["ALT"])]
    rows += [(lab, kk[run]["recall3"], kk[run + "-image"]["recall3"], c) for run, lab, c in
             [("marker", "Marker", FAM["non-VLM"]), ("mineru", "MinerU", FAM["non-VLM"]),
              ("docling-rapidocr", "docling", FAM["non-VLM"]), ("pymupdf4llm", "PyMuPDF4LLM", MUTED),
              ("opendataloader", "opendataloader-pdf", MUTED)]]
    n = len(rows)
    tr = blended_transform_factory(a.transAxes, a.transData)
    for i, (lab, t, im, c) in enumerate(rows):
        y = n - 1 - i
        dumbbell(a, y, t, im, c)
        a.text(1.03, y, f"{t:.3f}", transform=tr, fontsize=6.4, color=INK2, ha="left", va="center")
        a.text(1.27, y, f"{im:.3f}", transform=tr, fontsize=6.4, color=INK2, ha="left", va="center")
    a.text(1.03, n - 0.35, "text", transform=tr, fontsize=6.2, color=MUTED, ha="left", va="bottom")
    a.text(1.27, n - 0.35, "image", transform=tr, fontsize=6.2, color=MUTED, ha="left", va="bottom")
    a.set_yticks(range(n), [r[0] for r in reversed(rows)]); bold_alt25(a)
    a.set_xlim(-0.03, 1.03); a.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1"])
    a.set_xlabel("Character-trigram recall"); a.set_ylim(-0.6, n - 0.2); xgrid(a)
    separators(a, [n - 1.5])
    legend_markers(a, "PDF with text layer", "image-only PDF", "upper left", bbox_to_anchor=(0.0, 1.0))
    tag(a, "(a) korea.kr, 147 documents", -0.6, 1.04)

    mdp = parse_mdp(R / "mdp-bootstrap.log")
    mdp_doc = parse_mdp(R / "mdp-docvlm.log")
    runs = [("ALT (3 runs)", alt25_mean(), FAM["ALT"]), ("MonkeyOCRv2-S", mdp_doc["monkeyocrv2-s-mdp"][0], FAM["DocVLM"])]
    runs += [(lab, mdp[name][0], c) for name, lab, c in
             [("nt-fable-xhigh-mdp", "Fable 5.1 xhigh*", FAM["Claude"]), ("nt-opus-high-mdp", "Opus 5.5 high*", FAM["Claude"]),
              ("nt-sonnet-xhigh-mdp", "Sonnet 5.5 xhigh*", FAM["Claude"]), ("nt-astra-medium-mdp", "GPT-6 Astra medium*", FAM["GPT"]),
              ("nt-sol61-low-mdp", "GPT-6.1 Sol low*", FAM["GPT"]), ("marker-mdp", "Marker", FAM["non-VLM"]),
              ("mineru-mdp", "MinerU", FAM["non-VLM"]), ("docling-rapidocr-mdp", "docling", FAM["non-VLM"]),
              ("pymupdf4llm-mdp", "PyMuPDF4LLM", MUTED), ("opendataloader-mdp", "opendataloader-pdf", MUTED)] if name in mdp]
    n = len(runs)
    for i, (_, r, c) in enumerate(runs):
        dumbbell(b, n - 1 - i, r["Digit."], r["Photo."], c)
    b.set_yticks(range(n), [lab for lab, _, _ in reversed(runs)]); bold_alt25(b)
    b.set_xlim(-3, 103); b.set_xticks([0, 25, 50, 75, 100]); b.set_xlabel("MDPBench KO score")
    b.set_ylim(-0.6, n - 0.4); xgrid(b)
    separators(b, [n - 1.5, n - 2.5, n - 7.5])
    legend_markers(b, "digital (40 pages)", "photographed (120)", "lower right")
    tag(b, "(b) MDPBench Korean, 160 pages", -0.6, 1.04)
    save(fig, "fig3")


def alt_line(ax, v, y_text, y0, y1):
    ax.plot([v, v], [y0, y1], color=FAM["ALT"], linewidth=1.0, linestyle=(0, (3, 2)), zorder=0)
    ax.text(v + 0.4, y_text, f"ALT  {v:.1f}", color=FAM["ALT"], fontsize=6.5, ha="left", va="center", fontweight="bold")


def fig4():
    """Tool effect: (a) agent vs single call on MDPBench KO, (b) tool-only control on the photographs (GPT xhigh)."""
    import ocr_audit
    from make_tables_tiis import MDP_CONFIGS, parse_mdp, parse_resolution
    from tool_control import KEYS, compare
    mdp = parse_mdp(R / "mdp-bootstrap.log")
    orig = parse_resolution(R / "mdp-resolution-control.log")
    a25 = alt25_mean()
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.55), gridspec_kw={"wspace": 0.62, "width_ratios": [1.1, 1.0]})
    cfg = [(s, e, ag, singles[0]) for s, e, ag, singles in MDP_CONFIGS if singles and singles[0] in mdp]
    for i, (s, e, ag, nt) in enumerate(cfg):
        c = FAM["Claude"] if s.startswith("Claude") else FAM["GPT"]
        dumbbell(a, len(cfg) - 1 - i, mdp[ag][0]["KO"], mdp[nt][0]["KO"], c)
    alt_line(a, a25["KO"], len(cfg) - 1, -0.45, len(cfg) - 0.4)
    a.set_yticks(range(len(cfg)), [f"{s.replace('Claude ', '')} {e}" for s, e, _, _ in reversed(cfg)])
    a.set_xlabel("MDPBench KO score"); a.set_xlim(74, 101); a.set_ylim(-1.6, len(cfg) - 0.4); xgrid(a)
    legend_markers(a, "agent (tools)", "single call", "lower left", ncol=2, columnspacing=0.9)
    tag(a, "(a) Agent vs single call", -0.5, 1.03)

    agent_ocr = ocr_audit.agent_runs()
    res = [(label, r) for key, model, label in KEYS if (r := compare(key, model, agent_ocr=agent_ocr))]
    g = FAM["GPT"]
    for i, (label, r) in enumerate(res):
        y = len(res) - 1 - i
        b.plot([r["none"], r["tools"]], [y, y], color=g, linewidth=2.4, alpha=0.28, solid_capstyle="round", zorder=1)
        b.plot(r["none"], y, "o", markerfacecolor="white", markeredgecolor=g, markersize=4.8, markeredgewidth=1.2, zorder=3)
        b.plot(r["tools"], y, "o", color=g, markersize=4.8, zorder=3)
        if label in orig:
            b.plot(orig[label]["orig"], y, "D", fillstyle="left", color=g, markerfacecoloralt="white", markersize=4.6,
                   markeredgewidth=1.1, zorder=4)
        b.plot(r["agent"], y, "|", color=INK, markersize=10, markeredgewidth=1.4, zorder=5)
    alt_line(b, a25["Photo."], -1.0, -1.6, len(res) - 0.4)
    b.set_yticks(range(len(res)), [f"{label} xhigh" for label, _ in reversed(res)])
    b.set_xlim(70, 100); b.set_ylim(-1.6, len(res) + 1.3); b.set_xlabel("Page score on photographs (×100)"); xgrid(b)
    b.plot([], [], "o", markerfacecolor="white", markeredgecolor=INK2, markersize=4.6, markeredgewidth=1.2, label="no tools")
    b.plot([], [], "D", fillstyle="left", color=INK2, markerfacecoloralt="white", markersize=4.4, markeredgewidth=1.1,
           label="original detail")
    b.plot([], [], "o", color=INK2, markersize=4.6, label="image tools")
    b.plot([], [], "|", color=INK, markersize=9, markeredgewidth=1.4, label="agent")
    b.legend(loc="upper left", ncol=2, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1, labelspacing=0.3)
    tag(b, "(b) Image tools vs resolution, 120 photographs", -0.5, 1.03)
    save(fig, "fig4")


FIGS = {"1": fig1, "2": fig2, "3": fig3, "4": fig4}

if __name__ == "__main__":
    for k in (sys.argv[1:] or sorted(FIGS)):
        FIGS[k]()
        print("wrote", OUT / f"fig{k}.png")
