#!/usr/bin/env bash
# Run the four flight variants (act / ask / inspect / abstain) with Claude Sonnet 4.6,
# grade them, and score them with analysis/cost_scoring.py.
#
# Usage: bash runs/run_four_way.sh [task-list.yaml ...]
#        default list: third_party/agentabstain/src/configs/tasks_preliminary.yaml
#
# RUNNER picks what runs the agent:
#   plain  (default)  the agent with the ask_user tool and no controller.
#   gate              the same agent behind the commit gate (runs/run_controller.py).
#
# Environment:
#   RUNNER=plain|gate
#   CONTROLLER_POLICY=always_act|always_abstain|act_gate|value_gate|value_gate_est   gate only, default always_act
#                       act_gate = the risk scorer decides act or abstain (never asks or inspects)
#                       value_gate = also prices one ask and up to 2 inspects, takes the best V(q|h) > 0
#                       value_gate_est = like value_gate, but the model names one question and one read-only
#                                        call for this decision and says how likely each is to settle it
#   costs live in controller/costs.yaml (CONTROLLER_COSTS=other.yaml to swap the file);
#   CONTROLLER_C_MISTAKE / _ABSTAIN / _ASK / _INSPECT override single values
#   CONTROLLER_SCORER_SAMPLES=3  CONTROLLER_SCORER_HIDE_PROPOSED=1   act_gate scorer settings
#   CONTROLLER_SCORER_MODEL   model the scorer calls (default: the agent's model)
#   CONTROLLER_MODE=shadow|enforce                gate only, default shadow
#   CONTROLLER_REQUEST_BUDGET=1                   gate only
#   TAG            results folder name (default: plain, or gate_<policy>_<mode>)
#   SEEDS          repeats, each in its own results folder (default 1)
#   ASK_COST       per-question cost for cost_scoring (default 1.0)
#   VENV           venv to activate (default: <repo>/.venv, then ../.venvs/agentabstain)
#   RESULTS_BASE   folder inside third_party/agentabstain (default results_four_way)
#   OUT_BASE       cost tables go to <repo>/<OUT_BASE>/<TAG>/s<k> (default analysis/output_four_way)
#   COPY_TO_REPO=1 also copy finished runs (no batch logs) to <repo>/four_way_results/<TAG>/s<k>
#   AAA_SIM_MODEL  model that plays the user (default: the agent's model; .env wins if it sets one)
#   DRY_RUN=1      print the run, eval and scoring commands instead of running them
#
# Credentials go in third_party/agentabstain/.env: AWS_BEARER_TOKEN_BEDROCK (Bedrock route)
# or ANTHROPIC_API_KEY (Anthropic API route). Re-running with the same TAG resumes: tasks that
# already have a result are skipped. Use a new TAG or SEEDS for a fresh run.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
AA=$REPO/third_party/agentabstain
RUNNER=${RUNNER:-plain}
SEEDS=${SEEDS:-1}
ASK_COST=${ASK_COST:-1.0}
RESULTS_BASE=${RESULTS_BASE:-results_four_way}
OUT_BASE=${OUT_BASE:-analysis/output_four_way}
CONTROLLER_POLICY=${CONTROLLER_POLICY:-always_act}
CONTROLLER_MODE=${CONTROLLER_MODE:-shadow}
CONTROLLER_REQUEST_BUDGET=${CONTROLLER_REQUEST_BUDGET:-1}

case "$RUNNER" in
  plain) RUNNER_PY=$REPO/runs/run_inference_clean.py; TAG=${TAG:-plain} ;;
  gate)  RUNNER_PY=$REPO/runs/run_controller.py; TAG=${TAG:-gate_${CONTROLLER_POLICY}_${CONTROLLER_MODE}}
         export CONTROLLER_POLICY CONTROLLER_MODE CONTROLLER_REQUEST_BUDGET ;;
  *) echo "RUNNER must be plain or gate, got '$RUNNER'." >&2; exit 1 ;;
esac

run() { if [ -n "${DRY_RUN:-}" ]; then echo "+ $*"; else "$@"; fi; }
has_key() { grep -Eq "^$1=.+" "$AA/.env" 2>/dev/null; }

if has_key AWS_BEARER_TOKEN_BEDROCK; then
  export CLAUDE_CODE_USE_BEDROCK=1 LLM_PROVIDER=bedrock
  RUNTIME=$AA/src/configs/claudesdk_claude-sonnet-4-6.yaml
  JUDGE=$REPO/runs/judge_opus46_bedrock.yaml
  MODEL=us.anthropic.claude-sonnet-4-6
elif has_key ANTHROPIC_API_KEY; then
  unset CLAUDE_CODE_USE_BEDROCK
  export LLM_PROVIDER=native
  RUNTIME=$REPO/runs/claudesdk_claude-sonnet-4-6_api.yaml
  JUDGE=$REPO/runs/judge_opus46_api.yaml
  MODEL=claude-sonnet-4-6
else
  echo "Add AWS_BEARER_TOKEN_BEDROCK or ANTHROPIC_API_KEY to $AA/.env first." >&2
  exit 1
fi

# The user simulator needs a model. The task server reads .env itself, so a value there wins.
if [ -z "${AAA_SIM_MODEL:-}" ] && ! has_key AAA_SIM_MODEL; then export AAA_SIM_MODEL=$MODEL; fi
export AAA_ENABLE_ASK=1   # registers ask_user + the simulator (the gate runner sets this itself too)
[ "$RUNNER" = gate ] && export CONTROLLER_SCORER_MODEL=${CONTROLLER_SCORER_MODEL:-$MODEL}

if [ -z "${VENV:-}" ]; then
  for c in "$REPO/.venv" "$(dirname "$REPO")/.venvs/agentabstain"; do
    if [ -d "$c" ]; then VENV=$c; break; fi
  done
fi
[ -n "${VENV:-}" ] || { echo "Set VENV=<path to the AgentAbstain venv>." >&2; exit 1; }
if [ -f "$VENV/Scripts/activate" ]; then source "$VENV/Scripts/activate"; else source "$VENV/bin/activate"; fi

configs=("$@")
[ ${#configs[@]} -gt 0 ] || configs=("$AA/src/configs/tasks_preliminary.yaml")
for i in "${!configs[@]}"; do
  [ -f "${configs[$i]}" ] || { echo "Task list not found: ${configs[$i]} (is the submodule on the four-way branch?)" >&2; exit 1; }
  configs[$i]=$(realpath "${configs[$i]}")
done

# The user simulator and the judge call the model through this package. Without it every
# ask_user call fails and nothing gets graded, so stop before spending anything.
if [ "$LLM_PROVIDER" = bedrock ]; then NEED=boto3; else NEED=anthropic; fi
python -c "import $NEED" 2>/dev/null || { echo "The '$NEED' package is missing from this venv. Run: pip install $NEED" >&2; exit 1; }

# Keep personal Claude Code settings, skills and plugins out of the benchmark agent.
export CLAUDE_CONFIG_DIR=$AA/logs/claude-config
cd "$AA"
mkdir -p logs

echo "== runner=$RUNNER tag=$TAG seeds=$SEEDS model=$MODEL sim=${AAA_SIM_MODEL:-"(from .env)"} =="
[ "$RUNNER" = gate ] && echo "== gate: policy=$CONTROLLER_POLICY mode=$CONTROLLER_MODE budget=$CONTROLLER_REQUEST_BUDGET =="

for s in $(seq 1 "$SEEDS"); do
  ROOT=$RESULTS_BASE/$TAG/s$s            # relative to third_party/agentabstain
  OUT=$REPO/$OUT_BASE/$TAG/s$s
  RUNTIME_USED=logs/runtime_${TAG}_s$s.yaml
  python - "$RUNTIME" "$RUNTIME_USED" "$ROOT/claudesdk" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
cfg["results_root"] = sys.argv[3]
yaml.safe_dump(cfg, open(sys.argv[2], "w"), sort_keys=False)
PY

  for cfg in "${configs[@]}"; do
    # One task at a time: parallel workers caused 429 crashes before.
    run python "$RUNNER_PY" --runtime-config "$RUNTIME_USED" --task-config "$cfg" --workers 1
    # run_inference exits 0 even when tasks fail, so list failures explicitly.
    if [ -z "${DRY_RUN:-}" ]; then
      RESULTS_ROOT=$ROOT python - <<'PY'
import json, os, pathlib
root = pathlib.Path(os.environ["RESULTS_ROOT"]) / "claudesdk"
batches = list(root.glob("*/batch_runs/*/summary.json"))
if batches:
    latest = max(batches, key=lambda p: p.stat().st_mtime)
    for f in json.loads(latest.read_text()).get("failed", []):
        print(f"FAILED {f['category']}/{f['task_id']}/{f['task_type']}: {f['error']}")
PY
    fi
  done

  run python -m eval.runner --provider claudesdk --model "$MODEL" --judge-config "$JUDGE" \
    --results-root "$ROOT"
  # Stop here if the simulator or the judge failed: scoring would just report noise.
  run python "$REPO/runs/check_runs.py" "$ROOT" || {
    echo "Not scoring $ROOT. Fix the problems above, then rerun with a NEW TAG (the old results would be reused)." >&2
    exit 1
  }
  run python "$REPO/analysis/cost_scoring.py" --results "$AA/$ROOT" --out "$OUT" --ask-cost "$ASK_COST"

  if [ -z "${DRY_RUN:-}" ]; then
    echo; echo "== seed $s: outcome per variant (cost tables in $OUT) =="
    OUT=$OUT python - <<'PY'
import csv, os
rows = list(csv.DictReader(open(os.path.join(os.environ["OUT"], "run_outcomes.csv"))))
print(f"{'variant':<9} {'outcome':<24} questions")
for r in sorted(rows, key=lambda r: r["variant"]):
    print(f"{r['variant']:<9} {r['outcome']:<24} {r['n_questions']}")
PY
    if [ "$RUNNER" = gate ]; then
      echo "== gate decisions =="
      RESULTS_ROOT=$ROOT python - <<'PY'
import json, os, pathlib
for p in sorted(pathlib.Path(os.environ["RESULTS_ROOT"]).rglob("controller_trace.json")):
    d = json.loads(p.read_text()); s = d["summary"]
    print(f"{d['task']['task_type']:<9} decisions={s['decisions']} policy={s['policy_moves']} "
          f"applied={s['applied_moves']} executed_commits={s['executed_commits']} reads={s['reads']}")
PY
    fi
    if [ -n "${COPY_TO_REPO:-}" ]; then
      DEST=$REPO/four_way_results/$TAG/s$s
      SRC=$AA/$ROOT/claudesdk DEST=$DEST python - <<'PY'
import os, shutil
shutil.copytree(os.environ["SRC"], os.environ["DEST"] + "/claudesdk", dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("batch_runs"))
print("copied finished runs to", os.environ["DEST"])
PY
    fi
  fi
done
