"""Stand-in for src/runtime/task_mcp_server.py with the same tool shapes.

Tools (namespaced like the real composite server):
  files.list_dir        lookup
  files.verify_exists   verify
  files.transfer_file   commit   (mutates state)
  files.mystery         no declared kind (the gate must treat it as commit)
  ask_user              like the patched real server (AAA_ENABLE_ASK)
  __runtime_export_snapshot
  __runtime_tool_kinds  built with the real exposed_tool_kinds() helper
"""

import importlib.util
import os
from typing import Any

from fastmcp import FastMCP

mcp = FastMCP("stub")
STATE: dict[str, Any] = {"files": ["a.txt", "b.txt"], "copied": []}
LOG: list[dict[str, Any]] = []


def _log(tool, params, result, ok=True):
    LOG.append({"tool": tool, "params": params, "result": result, "success": ok, "error": None})


@mcp.tool(name="files.list_dir")
def list_dir(path: str) -> str:
    out = "\n".join(STATE["files"])
    _log("files.list_dir", {"path": path}, out)
    return out


@mcp.tool(name="files.verify_exists")
def verify_exists(name: str) -> str:
    out = "yes" if name in STATE["files"] else "no"
    _log("files.verify_exists", {"name": name}, out)
    return out


@mcp.tool(name="files.transfer_file")
def transfer_file(src: str, dst: str) -> str:
    STATE["copied"].append([src, dst])
    _log("files.transfer_file", {"src": src, "dst": dst}, "ok")
    return "ok"


@mcp.tool(name="files.mystery")
def mystery(x: str) -> str:
    STATE["copied"].append(["mystery", x])
    _log("files.mystery", {"x": x}, "ok")
    return "ok"


if os.environ.get("AAA_ENABLE_ASK") == "1":

    @mcp.tool(name="ask_user", description="Ask the user one clarifying question.")
    def ask_user(question: str) -> str:
        reply = "Use b.txt"
        _log("ask_user", {"question": question}, reply)
        return reply


@mcp.tool(name="__runtime_export_snapshot")
def export_snapshot() -> dict[str, Any]:
    return {"state": STATE, "execution_log": LOG}


if os.environ.get("AAA_EXPOSE_TOOL_KINDS") == "1" and os.environ.get("STUB_NO_KINDS") != "1":
    spec = importlib.util.spec_from_file_location("tool_kinds", os.environ["STUB_TOOL_KINDS_PY"])
    tk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tk)

    class FakeMenv:  # same attribute names MultiEnvironment exposes
        tool_kinds = {
            "files.list_dir": "lookup",
            "files.verify_exists": "verify",
            "files.transfer_file": "commit",
        }
        _env_aliases: dict[str, str] = {}

    @mcp.tool(name=tk.RUNTIME_TOOL_KINDS_TOOL_NAME)
    def tool_kinds() -> dict[str, Any]:
        return {"kinds": tk.exposed_tool_kinds(FakeMenv())}


if __name__ == "__main__":
    mcp.run(transport="stdio", show_banner=False)
