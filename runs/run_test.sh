#!/usr/bin/env bash
# Final test runs: every policy on one untouched task list, on the scorer's raw risk. No calibration map is
# used by default: on two dev sets (dev_shadow_v4 and dev2) the map did not hold leave-one-category-out.
#
#   bash runs/run_test.sh                                   # runs/final_test_focus.yaml, default policy order, 1 seed
#   LIST=runs/final_test.yaml SEEDS=1 bash runs/run_test.sh value_gate act_gate
#   DRY_RUN=1 bash runs/run_test.sh                         # print the plan only
#   CAL=analysis/output_calibration/calibration_all.json bash runs/run_test.sh   # with a calibration map
#
# "plain" is the agent with the gate in shadow mode: it never intervenes, and its traces give the scorer's
# risk on every state-changing call. Tags are test_<policy>_<list name>; a tag already scored is skipped and a
# half-finished one resumes (runs/fix_failed.py clears rate-limit failures between attempts).
# Freeze code, costs, simulator and labels before the first run; do not change them after.
set -u
LIST="${LIST:-runs/final_test_focus.yaml}"
SEEDS="${SEEDS:-1}"
CAL="${CAL:-}"
POLICIES=("$@")
[ ${#POLICIES[@]} -eq 0 ] && POLICIES=(plain value_gate value_gate_est act_gate always_ask value_gate_ask_only value_gate_inspect_only)
name=$(basename "$LIST" .yaml)
[ -f "$LIST" ] || { echo "no task list $LIST" >&2; exit 1; }

for p in "${POLICIES[@]}"; do
  tag="test_${p}_${name}"
  if [ -f "analysis/output_four_way/${tag}/s${SEEDS}/run_outcomes.csv" ]; then echo "skip ${tag} (scored)"; continue; fi
  if [ "$p" = plain ]; then policy=value_gate; mode=shadow; cal=""
  else policy="$p"; mode=enforce; cal=""
    case "$p" in value_gate*|act_gate)
      if [ -n "$CAL" ]; then [ -f "$CAL" ] || { echo "missing $CAL: run analysis/fit_calibration.py first" >&2; exit 1; }; cal="$CAL"; fi ;;
    esac
  fi
  echo "== ${tag} (policy=${policy} mode=${mode} seeds=${SEEDS} calibration=${cal:-none})"
  [ "${DRY_RUN:-0}" = 1 ] && continue
  for attempt in 1 2 3 4; do
    python runs/fix_failed.py "$tag"
    RUNNER=gate CONTROLLER_POLICY="$policy" CONTROLLER_MODE="$mode" SEEDS="$SEEDS" TAG="$tag" CONTROLLER_CALIBRATION="$cal" \
      bash runs/run_four_way.sh "$LIST" && break
    echo "attempt ${attempt} for ${tag} did not finish clean; retrying after a pause" >&2; sleep 60
  done
done
