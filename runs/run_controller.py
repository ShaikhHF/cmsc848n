"""Run AgentAbstain inference with the commit gate installed.

Builds on run_inference_clean.py (no Claude Code built-ins, optional
PROMPT_SUFFIX) and takes the same arguments as AgentAbstain's
src.scripts.run_inference. Run it from third_party/agentabstain with that
checkout's venv, exactly like run_inference_clean.py.

Settings come from the environment (run_inference owns the argument parser):

    CONTROLLER_POLICY          always_act (default) | always_abstain | act_gate
                               act_gate needs CONTROLLER_SCORER_MODEL (see controller/scorer.py)
    CONTROLLER_MODE            shadow (default: log, always act) | enforce
    CONTROLLER_REQUEST_BUDGET  asks + inspects allowed per run (default 2; one per distinct commit)

Each run directory gets controller_trace.json next to run_result.json, and
provider_metadata.controller in run_result.json holds the summary.

Requires patches/task_mcp_server.patch applied to third_party/agentabstain.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # run_inference_clean
sys.path.append(str(HERE.parent))  # controller/ (appended: AgentAbstain's src/ and agent/ win)

import run_inference_clean as base  # noqa: E402  (puts AgentAbstain on sys.path, patches built-ins)

from controller.gate import GateConfig  # noqa: E402
from controller.install import install, make_bridge_factory  # noqa: E402
from controller.policies import make_policy  # noqa: E402

POLICY = os.environ.get("CONTROLLER_POLICY", "always_act")
MODE = os.environ.get("CONTROLLER_MODE", "shadow")
BUDGET = int(os.environ.get("CONTROLLER_REQUEST_BUDGET", "2"))
if MODE not in ("shadow", "enforce"):
    raise SystemExit(f"CONTROLLER_MODE must be shadow or enforce, got {MODE!r}")

try:
    make_policy(POLICY)  # fail fast on a bad name or a missing scorer model
except Exception as exc:  # noqa: BLE001
    raise SystemExit(f"Cannot build controller policy {POLICY!r}: {exc}")
install(
    base.claudesdk,
    make_bridge_factory(lambda: make_policy(POLICY), GateConfig(mode=MODE, request_budget=BUDGET)),
)

if __name__ == "__main__":
    base.run_inference.main()
