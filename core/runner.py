"""Discover experiments, run them isolated, parse their JSON."""
import ast
import json
import pathlib
import shutil
import subprocess
import sys
import time

# this python build leaves sys.executable empty, which also breaks venv
PYTHON = sys.executable or shutil.which("python3") or "/usr/bin/python3"

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "experiments"
ALG_DIR = ROOT / "algorithms"


def _meta(path):
    """Extract NAME, DESC, DEFAULTS via AST so discovery never executes untrusted code."""
    try:
        tree = ast.parse(path.read_text(), filename=str(path))
    except Exception as exc:  # a half-written experiment shouldn't kill the loop
        return {"name": path.stem, "desc": f"(failed to parse: {exc})", "params": {}}

    vals = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in ("NAME", "DESC", "DEFAULTS"):
                try:
                    vals[key] = ast.literal_eval(node.value)
                except Exception:
                    pass
    doc = (ast.get_docstring(tree) or "").strip().splitlines()
    fallback_desc = doc[0].strip() if doc else ""
    return {
        "name": vals.get("NAME") or path.stem,
        "desc": vals.get("DESC") or fallback_desc,
        "params": vals.get("DEFAULTS") if isinstance(vals.get("DEFAULTS"), dict) else {},
    }


def catalog():
    return [_meta(p) for p in sorted(EXP_DIR.glob("e*.py"))]


def algorithms_catalog():
    if not ALG_DIR.exists():
        return []
    out = []
    for p in sorted(ALG_DIR.glob("*.py")):
        if p.name.startswith("_"):
            continue
        m = _meta(p)
        out.append({"stem": p.stem, "name": m["name"], "desc": m["desc"]})
    return out


def run(name, params=None, timeout=900):
    path = EXP_DIR / f"{name}.py"
    if not path.exists():
        return {"ok": False, "error": f"no such experiment: {name}"}
    cmd = [PYTHON, str(path), json.dumps(params or {})]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout}s", "secs": timeout}
    secs = round(time.perf_counter() - t0, 2)
    lines = [l for l in p.stdout.strip().splitlines() if l.strip()]
    result = None
    if lines:
        try:
            result = json.loads(lines[-1])
        except json.JSONDecodeError:
            result = {"raw": lines[-1][:1000]}
    return {
        "ok": p.returncode == 0 and result is not None,
        "secs": secs,
        "result": result,
        "stderr": p.stderr[-1200:] if p.returncode != 0 else "",
    }
