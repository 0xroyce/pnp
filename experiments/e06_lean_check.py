#!/usr/bin/env python3
"""E06 — Turn proofs into measurements.

Runs `lake build` in lean/ if a toolchain is on PATH. A failing elaboration is a
refuted claim; a clean build is a supported one. Degrades to
{"available": false} so the rest of the loop runs on a machine without Lean.

Usage: python e06_lean_check.py '{"target": "Proofs"}'
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys

NAME = "e06_lean_check"
DESC = ("Build the Lean proof skeleton. Converts 'I believe X' into a kernel-checked "
        "term. Reports unavailable if no lake/lean on PATH.")
DEFAULTS = {"target": "Proofs", "timeout_s": 600}

LEAN_DIR = pathlib.Path(__file__).resolve().parent.parent / "lean"


def main(params):
    p = {**DEFAULTS, **params}
    elan_bin = str(pathlib.Path.home() / ".elan" / "bin")
    search_path = os.environ.get("PATH", "")
    if elan_bin not in search_path.split(os.pathsep):
        search_path = f"{elan_bin}{os.pathsep}{search_path}" if search_path else elan_bin
    lake = shutil.which("lake", path=search_path)
    if not lake:
        return {
            "available": False,
            "reason": "no lake on PATH (checked ~/.elan/bin too)",
            "hint": "install elan, then: cd lean && lake build",
        }
    env = {**os.environ, "PATH": search_path}
    cmd = [lake, "build"] + ([p["target"]] if p.get("target") else [])
    try:
        r = subprocess.run(cmd, cwd=LEAN_DIR, env=env, capture_output=True, text=True,
                           timeout=p["timeout_s"])
    except subprocess.TimeoutExpired:
        return {"available": True, "ok": False, "error": "build timeout"}
    out = (r.stdout + r.stderr).strip().splitlines()
    return {
        "available": True,
        "ok": r.returncode == 0,
        "returncode": r.returncode,
        "tail": out[-8:],
        "summary": "kernel accepts the tree" if r.returncode == 0
        else "elaboration failed; see tail",
    }


if __name__ == "__main__":
    params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    print(json.dumps(main(params)))
