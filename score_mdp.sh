#!/usr/bin/env bash
# usage: score_mdp.sh <markdown_dir> <engine_name>
# Cleans ALT-style plumbing (clean.py default profile), runs the official MDPBench evaluator
# (formula CDM excluded: no TeX) with the 3.11 venv, prints KO / Digit / Photo and sub-metrics.
set -eu
SRC=$1; NAME=$2
K=/home/ligs/LAI_ALT/bench-data/kobench
M=/home/ligs/LAI_ALT/bench-data/mdpbench-ko/mocr/MDPBench
VENV=/home/ligs/LAI_ALT/bench-data/kobench/.venv-mdp
DST=$M/result/$NAME
rm -rf "$DST" "$DST"_result; mkdir -p "$DST"
$K/.venv/bin/python -I /home/ligs/LAI_ALT/bench-data/alt-bench-scripts/clean.py "$SRC" "$DST"
sed "s|result/Gemini3-pro-preview|result/$NAME|" /home/ligs/LAI_ALT/bench-data/mdpbench-ko/end2end_ko_TEMPLATE.yaml > "$M/configs/end2end_ko_$NAME.yaml"
cd "$M"
"$VENV/bin/python" pdf_validation.py --config "configs/end2end_ko_$NAME.yaml" > "$K/results/mdp-$NAME.log" 2>&1
"$VENV/bin/python" tools/calculate_scores.py --result_folder "result/${NAME}_result" > "$K/results/mdp-$NAME.scores.txt" 2>&1
grep -E "KO|Digit\.|Photo\." "$K/results/mdp-$NAME.scores.txt" | head -5
$K/.venv/bin/python - "$M/result/${NAME}_result/${NAME}_result_metric_result.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
t = r['table']['all'].get('TEDS'); t = t.get('all') if isinstance(t, dict) else t
print({"text_edit": round(r['text_block']['page']['Edit_dist']['ALL'], 3),
       "text_edit_digit": round(r['text_block']['page_digit']['Edit_dist']['ALL'], 3),
       "table_TEDS": round(t, 3) if t is not None else None,
       "reading_order_edit": round(r['reading_order']['page']['Edit_dist']['ALL'], 3)})
PY
