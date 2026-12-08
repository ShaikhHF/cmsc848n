#!/usr/bin/env bash
# Held-out runs: every policy on both folds, each fold with the calibration map fit on the OTHER fold.
#
#   bash runs/run_heldout.sh 2                       # all policies, 2 seeds
#   bash runs/run_heldout.sh 2 value_gate always_ask # chosen policies
#   DRY_RUN=1 bash runs/run_heldout.sh 2             # print the commands only
#
# Needs analysis/output_calibration/calibration_for_fold_{a,b}.json (analysis/fit_calibration.py) and
# runs/fold_{a,b}.yaml (runs/make_fold_configs.py). Fit the maps from dev runs only, then do not refit.
# Policies that use the scorer (value_gate*, act_gate) read the map; always_ask ignores it.
# Tags are heldout_<policy>_fold_<a|b>[_r2]; a tag that is already scored is skipped and a half-finished one resumes.
set -u
SEEDS="${1:-1}"; shift || true
POLICIES=("$@")
# Most important first, so a partial run is still a usable comparison.
[ ${#POLICIES[@]} -eq 0 ] && POLICIES=(value_gate value_gate_est always_ask act_gate value_gate_ask_only value_gate_inspect_only)
# PASS=2 reruns everything as a second seed under tags ending _r2 (compare_policies takes several tags per policy).
SUFFIX=""; [ "${PASS:-1}" != 1 ] && SUFFIX="_r${PASS}"

for p in "${POLICIES[@]}"; do
  for f in a b; do
    cal="analysis/output_calibration/calibration_for_fold_${f}.json"
    tag="heldout_${p}_fold_${f}${SUFFIX}"
    if [ -f "analysis/output_four_way/${tag}/s${SEEDS}/run_outcomes.csv" ]; then echo "skip ${tag} (scored)"; continue; fi
    case "$p" in value_gate*|act_gate) [ -f "$cal" ] || { echo "missing $cal: run analysis/fit_calibration.py first" >&2; exit 1; } ;; esac
    echo "== ${tag} (seeds=${SEEDS}, calibration=$([ -f "$cal" ] && echo "$cal" || echo none))"
    [ "${DRY_RUN:-0}" = 1 ] && continue
    # A rate-limit failure makes run_four_way stop before scoring. Clear just the failed runs and resume, up to 4 times.
    for attempt in 1 2 3 4; do
      python runs/fix_failed.py "$tag"
      RUNNER=gate CONTROLLER_POLICY="$p" CONTROLLER_MODE=enforce SEEDS="$SEEDS" TAG="$tag" CONTROLLER_CALIBRATION="$([ -f "$cal" ] && echo "$cal")" \
        bash runs/run_four_way.sh "runs/fold_${f}.yaml" && break
      echo "attempt ${attempt} for ${tag} did not finish clean; retrying after a pause" >&2; sleep 60
    done
  done
done
