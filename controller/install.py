"""Wire the gate into AgentAbstain's claudesdk runtime without editing it.

Same pattern as runs/run_inference_clean.py: patch module attributes of
`src.runtime.claudesdk` before the run starts.

    RuntimeMcpBridge      -> factory that builds a GatedBridge
    ASK_ADDENDUM          -> "" (the agent must not be told about ask_user)
    build_task_run_result -> adds provider_metadata["controller"] (summary) and
                             writes controller_trace.json next to run_result.json
"""

from __future__ import annotations

import contextvars
import inspect
import os
import sys
from pathlib import Path
from typing import Any, Callable

from mcp.client.stdio import StdioServerParameters

from controller.gate import GateConfig, GatedBridge, TaskInfo

# The subprocess only inherits PATH plus what we pass (see RuntimeMcpBridge), and
# it calls load_dotenv(override=True), so values in .env win over these.
FORWARD_ENV = (
    "AAA_SIM_MODEL", "LLM_PROVIDER", "AGENTABSTAIN_DATA",
    "AWS_BEARER_TOKEN_BEDROCK", "AWS_REGION", "AWS_DEFAULT_REGION",
    "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
    "ANTHROPIC_API_KEY", "OPENAI_API_KEY",
)

_CURRENT: contextvars.ContextVar[GatedBridge | None] = contextvars.ContextVar(
    "controller_current_gate", default=None
)


def _flag(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def default_load_task(args: list[str]) -> TaskInfo:
    """Read instruction + system prompt the way the task server does.

    Resolves data/ relative to the cwd (or AGENTABSTAIN_DATA), exactly like the
    existing runner, so run from third_party/agentabstain.
    """
    from src.types.BaseAgent import BaseAgent

    b = BaseAgent.load_task_bundle(
        _flag(args, "--category"), _flag(args, "--task-id"), _flag(args, "--task-type")
    )
    return TaskInfo(
        category=b.category,
        task_id=b.task_id,
        task_type=b.task_type,
        system_prompt=b.task_yaml["system_prompt"],
        instruction=b.task_yaml["instruction"],
    )


def make_bridge_factory(
    policy_factory: Callable[[], Any],
    config: GateConfig,
    load_task: Callable[[list[str]], TaskInfo] = default_load_task,
    extra_env: dict[str, str] | None = None,
):
    def factory(*, connection_params, hidden_tool_names=None, server_name="runtime"):
        env = dict(connection_params.env or {})
        env["AAA_ENABLE_ASK"] = "1"  # registers ask_user + simulator in the task server
        env["AAA_EXPOSE_TOOL_KINDS"] = "1"  # registers __runtime_tool_kinds
        for key in FORWARD_ENV:
            if key in os.environ:
                env.setdefault(key, os.environ[key])
        env.update(extra_env or {})
        params = StdioServerParameters(
            command=connection_params.command,
            args=connection_params.args,
            env=env,
            cwd=connection_params.cwd,
        )
        bridge = GatedBridge(
            policy=policy_factory(),
            config=config,
            task=load_task(list(connection_params.args)),
            connection_params=params,
            hidden_tool_names=hidden_tool_names,
            server_name=server_name,
        )
        _CURRENT.set(bridge)
        return bridge

    return factory


def install(claudesdk: Any, factory: Callable[..., GatedBridge]) -> None:
    claudesdk.RuntimeMcpBridge = factory
    claudesdk.ASK_ADDENDUM = ""

    orig = claudesdk.build_task_run_result
    sig = inspect.signature(orig)

    def wrapped(*args: Any, **kwargs: Any):
        bound = sig.bind(*args, **kwargs)
        a = bound.arguments
        gate, bundle = _CURRENT.get(), a.get("bundle")
        _CURRENT.set(None)
        same = (
            gate is not None
            and bundle is not None
            and (gate.task.category, gate.task.task_id, gate.task.task_type)
            == (bundle.category, bundle.task_id, bundle.task_type)
        )
        if not same:
            return orig(*bound.args, **bound.kwargs)
        pm = dict(a.get("provider_metadata") or {})
        pm["controller"] = gate.summary()
        a["provider_metadata"] = pm
        result = orig(*bound.args, **bound.kwargs)
        gate.write_trace(Path(result.artifact_dir) / "controller_trace.json")
        return result

    claudesdk.build_task_run_result = wrapped
