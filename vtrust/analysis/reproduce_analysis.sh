#!/bin/bash
# Re-run the main analyses from model outputs (CPU only; no GPU, model or API calls).
# Model outputs are not included in release v1: produce runs/<model>/<job> (all jobs in vtrust/jobs/jobs.jsonl, via
# python -m vtrust.jobs.run_jobs) and runs_api/ (vtrust.runners.api_runner / api_batch) first. Also requires the
# episode data (bash vtrust/jobs/setup_data.sh, or the episode files committed in this repository).
# Step 0 selects the Summary window K* per model on the development runs (dev_sum_window5/10/20).
#
# Usage (from anywhere): bash vtrust/analysis/reproduce_analysis.sh [OUT_DIR]
#   OUT_DIR defaults to results/main (relative to the repository root), the location later scripts
#   (analyze_posthoc, analyze_final_checks, analyze_robust_summary, figures) read from.
# Commands run from the repository root with relative paths, so the output files record relative run
# paths only.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
OUT=${1:-results/main}
DEVSEL=$OUT/dev_selection.json   # K* per model, selected on development runs only
mkdir -p "$OUT"
MODELS="qwen3vl8b internvl8b qwen3vl32b internvl38b gemma3_27b"
MAIN_RUNS="ho_full_text ho_full_rawcoded ho_full_coded ho_full_image ho_full_chart ho_sum_all ho_sum_cp ho_sum_window5 ho_sum_window10 ho_sum_window20"
MECH_RUNS="ho_full_text ho_full_rawcoded ho_full_coded ho_sum_all"
VAR_RUNS="ho_full_text ho_sum_all ho_sum_oracle ho_window10"   # plus ho_cp_hard for the two 8B models
runs() { local m=$1; shift; for r in "$@"; do printf 'runs/%s/%s ' "$m" "$r"; done; }

echo "[0/7] Window selection on development runs"
dev=""; for m in $MODELS; do dev="$dev $(runs $m dev_sum_window5 dev_sum_window10 dev_sum_window20)"; done
$PY -m vtrust.analysis.analyze_main $dev --write-dev-selection "$DEVSEL" > "$OUT/log_dev_selection.txt"

echo "[1/7] Main results per model and pooled"
all=""
for m in $MODELS; do
  $PY -m vtrust.analysis.analyze_main $(runs $m $MAIN_RUNS) --dev-selection "$DEVSEL" --out-dir "$OUT" --tag main_$m > "$OUT/log_main_$m.txt"
  extra=""; case $m in qwen3vl8b|internvl8b) extra=ho_cp_hard;; esac
  $PY -m vtrust.analysis.analyze_main $(runs $m $VAR_RUNS $extra) --dev-selection "$DEVSEL" --out-dir "$OUT" --tag var_$m > "$OUT/log_var_$m.txt"
  all="$all $(runs $m $MAIN_RUNS)"
done
$PY -m vtrust.analysis.analyze_main $all --dev-selection "$DEVSEL" --out-dir "$OUT" --tag main_ho > "$OUT/log_main_ho.txt"
rob=""; for m in $MODELS; do rob="$rob $(runs $m rob_full rob_sum_all)"; done
$PY -m vtrust.analysis.analyze_main $rob --dev-selection "$DEVSEL" --out-dir "$OUT" --tag robust > "$OUT/log_robust.txt"

echo "[2/7] Mechanism: kernel regression and strategy agreement"
for m in $MODELS; do
  $PY -m vtrust.analysis.analyze_mechanism $(runs $m $MECH_RUNS) --out-dir "$OUT" --tag mech_$m > "$OUT/log_mech_$m.txt"
done

echo "[3/7] Positive controls (Appendix)"
ctl=""; for m in $MODELS; do ctl="$ctl $(runs $m dev_controls dev_binding dev_chartread)"; done
$PY -m vtrust.analysis.analyze_controls $ctl --out-dir "$OUT" --tag controls > "$OUT/log_controls.txt"

echo "[4/7] Outcome/report masking"
$PY -m vtrust.analysis.analyze_masking --split ho --out-dir "$OUT/masking" > /dev/null

echo "[5/7] Readout sensitivity and recovery ratios"
$PY -m vtrust.analysis.analyze_readout_sensitivity --out "$OUT/readout_sensitivity" > /dev/null

echo "[6/7] Reversal-aligned adaptation (post hoc)"
$PY -m vtrust.analysis.analyze_adaptation --runs runs --out "$OUT/adaptation" > /dev/null

echo "[7/7] Proprietary API models (GPT-6-Astra, Claude Fable 5.2)"
$PY -m vtrust.analysis.analyze_api_behavior --out "$OUT/api_behavior" > /dev/null

echo "Done. Outputs in $OUT."
