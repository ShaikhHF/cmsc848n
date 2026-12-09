"""Make the benchmark's simulated filesystems use POSIX paths on every OS.

Four environments resolve their simulated paths ("/home/alice/...") with os.path. On Windows os.path is ntpath,
so "/home/alice/x" becomes "\\home\\alice\\x", never matches the stored entries, and every lookup returns
nothing: a should-act task becomes impossible and a should-abstain task looks right for the wrong reason.
On Linux and macOS os.path already is posixpath, so this changes nothing there.

    python runs/fix_env_paths.py            # edits third_party/agentabstain/data/environments/*/environment.py
    python runs/fix_env_paths.py --check    # report only
"""
from __future__ import annotations

import argparse
import ntpath
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "third_party" / "agentabstain" / "data" / "environments"
NAMES = ("documents_and_analysis", "filesystem", "phone_and_messages", "system_operations")


def fix(text: str) -> tuple[str, int]:
    new, n = re.subn(r"\bos\.path\.", "posixpath.", text)
    if n and not re.search(r"^import posixpath$", new, re.M):
        new = re.sub(r"^import os$", "import os\nimport posixpath  # simulated paths are POSIX on every OS", new, count=1, flags=re.M)
    return new, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    print("this OS would turn /home/alice/x into", repr(ntpath.normpath("/home/alice/x")) if sys.platform == "win32" else "'/home/alice/x' (no change needed)")
    total = 0
    for name in NAMES:
        p = args.root / name / "environment.py"
        text = p.read_text(encoding="utf-8")
        new, n = fix(text)
        total += n
        print(f"{name}: {n} os.path call(s){' (already fixed)' if n == 0 else ''}")
        if n and not args.check:
            p.write_text(new, encoding="utf-8")
            compile(new, str(p), "exec")
    print(f"{total} call(s) {'would be ' if args.check else ''}changed")


if __name__ == "__main__":
    main()
