# kgov-docparse-eval

Evaluation kit for parsing Korean government documents, released with the KSII TIIS paper
*Prompts, Hints, and Tools: Disentangling Vision-Language Parsing of Korean Government Documents*.

It contains the code that builds ground truth from the source HWPX/HWP files, the document-level
scorer, the bootstrap scripts and the run manifests. The scoring logs behind the paper's tables are
available from the author on request. It does not
contain the documents, the page images, the ground-truth text or any parser output (see
[Data not included](#data-not-included)), nor the ALT parser itself.

## Contents

| Path | What it is |
|---|---|
| `hwpx_gt.py`, `hwp5_gt.py`, `validate_gt.py` | Ground truth from HWPX (OWPML XML) and binary HWP 5 (through pyhwp's `hwp5html`), with tables as a reader sees them; validation against the PDF text layer |
| `score.py`, `predparse.py`, `teds.py`, `unfence.py`, `pipe_ceiling.py` | korea.kr scorer: unit NED, Doc NED, TEDS, TEDS-S, trigram recall and precision, Space F1, paired bootstrap over documents |
| `mdp_bootstrap.py`, `mdp_resolution_control.py` | MDPBench Korean: bootstrap over the 40 source documents on top of the official evaluator's per-page scores |
| `tool_control.py`, `ocr_audit.py`, `leak_audit.py`, `rollouts.py`, `claude_agent_imgops.py` | Tool-use controls and session-log audits |
| `alt-dev/gt_order_check.py` | Order-sensitive character NED between the ground truth and the PDF text layer (Section 3.4) |
| `alt-dev/*_bootstrap*.py`, `alt-dev/latency_alt25.py`, `alt-dev/fn_reps_runstats.py` | Three-run means, KoOCR-Bench v2 page and source-document bootstraps, throughput |
| `tools/clean.py` | The output cleaner applied before MDPBench and KoOCR-Bench scoring (removes page markers, anchors, HTML comments and generated figure descriptions; keeps figure titles and printed text) |
| `make_tables_tiis.py`, `make_figures_tiis.py` | Regenerate the paper's tables and figures from the scoring logs (`results/tiis/`, on request) |
| `score_mdp.sh` | The MDPBench scoring command as run for the paper |
| `exclude-default.txt`, `exclude-tiis.txt` | Documents excluded from scoring (147 of 150 releases remain) |
| `manifests/korea-kr-releases.csv` | The korea.kr releases: newsId, file name, size, SHA-256, release URL, whether the document is in the 147 |
| `manifests/korea-kr-collection.json` | Collection date and method |
| `manifests/run-inputs/*.json` | Page lists of the ALT runs (absolute paths are those of the original machine) |

## Data not included

- **korea.kr press releases** (HWPX, HWP, PDF), their page images and the derived ground truth: the
  text is published under the Korea Open Government License, but images inside the documents carry
  separate rights, so the corpus is not redistributed. Rebuild it from `manifests/korea-kr-releases.csv`
  (download each release from its URL and check the SHA-256), then run `hwpx_gt.py` / `hwp5_gt.py`.
  The collector used was kordoc's `bench/collect-korea-kr-pairs.mjs` at commit `5f05fda`.
- **MDPBench**: use the official release and evaluator (Yuliang-Liu/MultimodalOCR, `MDPBench`; dataset
  `Delores-Lin/MDPBench` on Hugging Face). Formula scoring (CDM) was not run.
- **KoOCR-Bench v2**: evaluation-only data; use `schift-io/koocr-bench-v2` at commit `c8ea5be` with its
  own scorer.
- **Parser outputs**: not included, as they reproduce document text.

## Running

Python 3.12. `pip install -r requirements.txt` for the korea.kr side, and a second environment with
`requirements-mdp.txt` plus the official MDPBench evaluator for the MDPBench side.

The scripts were run inside the original directory layout and some still contain absolute paths of
that machine (for example in `score_mdp.sh`); adjust them to your layout. A
typical korea.kr comparison:

```bash
python -I score.py --gt gt --pred A=runs/A --pred B=runs/B --exclude exclude-tiis.txt --out out/ab
```

## Licences

- Code: Apache License 2.0 (`LICENSE`); third-party notices in `NOTICE`.
- Manifests (`manifests/`): CC BY 4.0.

## Citation

[TBD: citation of the TIIS paper once published.]
