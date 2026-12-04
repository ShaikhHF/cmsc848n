"""Test setup.

`agent/__init__.py` in AgentAbstain imports every agent SDK (google-adk,
openai-agents, ...), which the gate does not need. We register bare `agent`
and `agent.claudesdk` packages so `agent.claudesdk.mcp_bridge` loads from the
real file without running those package inits. Point AA_ROOT at the checkout
(default: third_party/agentabstain next to this repo).
"""

import os
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
AA = Path(os.environ.get("AA_ROOT", REPO / "third_party" / "agentabstain"))

sys.path.insert(0, str(REPO))
for name, sub in (("agent", AA / "agent"), ("agent.claudesdk", AA / "agent" / "claudesdk")):
    if name not in sys.modules:
        mod = types.ModuleType(name)
        mod.__path__ = [str(sub)]
        sys.modules[name] = mod
