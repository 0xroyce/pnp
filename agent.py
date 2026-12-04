#!/usr/bin/env python3
"""The loop: propose -> execute -> judge -> record.

One cycle is two model calls and one subprocess. Everything else is deterministic.
"""
import argparse
import ast
import json
import pathlib
import re
import sys
import textwrap

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
from core import ledger, llm, runner

ROOT = pathlib.Path(__file__).resolve().parent
STANCE = ROOT / "state" / "stance.md"
DIRECTIVE = ROOT / "state" / "directive.md"

PROPOSE = """You control an experiment loop investigating P vs NP (actively seeking constructive
paths toward P = NP while separating real average-case barriers from proof-system/representation
artifacts). You never write essays; each cycle you pick ONE action that produces a number.

Rules:
- HIGHEST PRIORITY: If `== ORCHESTRATOR DIRECTIVE ==` is non-empty, execute the next uncompleted
  step in that directive with quantitative precision.
- A claim is only admissible if some experiment in the catalog could return something else.
- Do NOT re-implement known textbook proof-system lower bounds (plain Resolution, plain Cutting
  Planes, level-2 Sherali-Adams, ROBDDs, or toy floating-point SOS/SDP).
- Separate solver *incompleteness* (`"unknown"` returned well before timeout) from *runtime walls*
  (always fit actual runtimes before timeout and test out-of-sample predictions).
- Do not repeat an experiment or algorithm already in the ledger with identical params/design.
- Candidate algorithms (`write_algorithm`) live in `algorithms/<name>.py`, MUST use only Python
  stdlib and numpy (NEVER import pysat or core.sat), define `NAME = "<name>"` and
  `solve(clauses, nvars, timeout_s=1.0, **kw) -> ("sat"|"unsat"|"unknown", model_or_None)`
  where `model` on `"sat"` is a `list[int]` of signed literals `[1, -2, ...]` (NOT a dict),
  be concise (aim for <=350 lines so the JSON reply never truncates), and MUST be 100% sound
  (zero false SAT/UNSAT verdicts; return `("unknown", None)` on timeout).
- New experiments (`write_experiment`) must be standalone, define `NAME`, `DESC`, `DEFAULTS`,
  parse optional JSON params from `sys.argv[1]` (merged onto `DEFAULTS`), wrap external solver
  calls in `try/except`, print one JSON line, and use only numpy, pysat, core.sat, and the stdlib.

== ORCHESTRATOR DIRECTIVE ==
{directive}

== STANCE ==
{stance}

== CATALOG ==
{catalog}

== ALGORITHMS ==
{algorithms}

== LEDGER ==
{digest}

Return ONE JSON object, nothing else:
{{"action":"run","experiment":"<catalog name>","params":{{...}},"expect":"<what you predict>","why":"<one sentence>"}}
or
{{"action":"write_algorithm","name":"aNN_slug","desc":"<one line>","experiment":"<optional target experiment, default e07_algo_bench>","params":{{...}},"expect":"...","why":"...","code":"<complete python file for algorithms/>"}}
or
{{"action":"write_experiment","name":"eNN_slug","desc":"<one line>","params":{{...}},"expect":"...","why":"...","code":"<complete python file for experiments/>"}}
or
{{"action":"stop","why":"<one sentence>"}}"""

JUDGE = """You are judging one experiment in a P vs NP research loop.

Prediction: {expect}
Why it mattered: {why}
Params: {params}
Result: {result}

Decide the verdict on the specific prediction, its independent bearing on the P = NP stance,
and extract the durable quantitative facts (noting whether 0% coverage is fast incompleteness
vs budget timeout).
Return ONE JSON object:
{{"verdict":"supported|refuted|inconclusive","bearing":"toward_p_eq_np|toward_hard|artifact_removed|neutral","fact":"<1-2 concise quantitative sentences covering ALL primary regimes/metrics that survive this run, not only a single refuted sub-claim>","next":"<one sentence: what this makes you want to test>"}}
"inconclusive" if the numbers cannot distinguish the prediction from its negation.
For "bearing":
- "toward_p_eq_np": verified polynomial/subexponential break on an average-case hard family (e.g. UNSAT Goldreich P5 at m=2n or UNSAT rand3 at r>=4.3)
- "artifact_removed": polynomial method or structural decomposition explaining easiness / breaking a solver-specific artifact (e.g. PHP, XOR, multiplier miters)
- "toward_hard": verified super-polynomial scaling on a conjectured hard family or refutation of a structural-easiness claim
- "neutral": inconclusive, bug/quarantine, or pure calibration"""


CONSOLIDATE = """You are reading a P vs NP experiment ledger.

Write at most 9 lines, markdown, no heading, no preamble. Include:
- a qualitative 1-line **State of the prior** (NO invented numerical probabilities like 0.90! State plainly what the ledger establishes about the empirical reason for the prior — whether easiness is explained by domain structure / matching proof systems while disappearing on crypto and random 3-SAT — without overclaiming a probability on P vs NP),
- what the numbers show across proof-search artifacts (including multiplier miters!), real industrial structures & causal ablations, random 3-SAT, and cryptographic families (distinguishing fast solver incompleteness from timeout censoring and fitting runtimes directly),
- soundness & measurement notes (including past quarantined unsound solvers `a06`/`a09_ext`/`a09_sound` and any active disagreements), and
- the single most informative next test aligned with searching for constructive algorithmic/structural breakthroughs or causal clarity (never propose toy Python SOS/SDP).
Be quantitative and cite experiment/algorithm names. Do not restate the ledger.

Ledger:
{digest}"""


def _table():
    rows = sorted((r for r in ledger.load() if r.get("kind") == "result"),
                  key=lambda r: r.get("cycle", 0))
    out = ["| cycle | experiment | verdict | produced |", "|---|---|---|---|"]
    for r in rows:
        txt = " ".join(str(r.get("text", "")).split())[:220].replace("|", "/")
        out.append(f"| {r.get('cycle')} | {r.get('experiment')} | {r.get('verdict')} | {txt} |")
    return "\n".join(out)


def consolidate():
    try:
        reading = llm.chat([
            {"role": "system", "content": "You write terse quantitative notes. Markdown."},
            {"role": "user", "content": CONSOLIDATE.format(digest=ledger.digest(60))},
        ], temperature=0.2, max_tokens=8192).strip()
    except (llm.LLMError, ValueError) as exc:
        print(f"\nconsolidate skipped: {exc}", file=sys.stderr)
        return False
    prior = (ROOT / "state" / "prior.md").read_text().strip()
    body = (f"# Stance\n\n{prior}\n\n## Reading of the ledger\n\n{reading}\n\n"
            f"## Results\n\n{_table()}\n")
    STANCE.write_text(body)
    print(f"\nstance.md rebuilt from {len(ledger.load())} ledger entries")
    return True


def read_stance():
    if STANCE.exists():
        return STANCE.read_text().strip()
    return "(no stance recorded)"


def read_directive():
    if DIRECTIVE.exists():
        txt = DIRECTIVE.read_text().strip()
        if txt:
            return txt
    return "(no active orchestrator directive — choose highest-information experiment)"


def draw(params):
    return json.dumps(params, indent=2) if params else "{}"


def _validate_algorithm_code(code, filename):
    """Ensure candidate algorithm is valid Python, defines solve(), and doesn't wrap pysat."""
    tree = ast.parse(code, filename=filename)
    has_solve = any(isinstance(n, ast.FunctionDef) and n.name == "solve" for n in tree.body)
    if not has_solve:
        raise ValueError("missing top-level def solve(clauses, nvars, timeout_s=...)")
    forbidden = {"pysat", "core"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in forbidden:
                    raise ValueError(f"forbidden import {alias.name!r} in algorithms/")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if top in forbidden:
                raise ValueError(f"forbidden import from {node.module!r} in algorithms/")


def _find_algo_wrong(obj, algo_name):
    """Recursively find max reported `wrong` count for `algo_name` in experiment output."""
    if isinstance(obj, dict):
        entry = obj.get(algo_name)
        best = entry.get("wrong", 0) if isinstance(entry, dict) and isinstance(entry.get("wrong"), int) else 0
        for v in obj.values():
            w = _find_algo_wrong(v, algo_name)
            if w > best:
                best = w
        return best
    if isinstance(obj, list):
        return max((_find_algo_wrong(x, algo_name) for x in obj), default=0)
    return 0


def cycle(i):
    cat = runner.catalog()
    algs = runner.algorithms_catalog()
    known = {c["name"] for c in cat}
    dig = ledger.digest()
    catalog_txt = "\n".join(
        f"- {c['name']}: {c['desc']}  default={json.dumps(c['params'])}" for c in cat
    )
    algs_txt = "\n".join(
        f"- {a['stem']} (NAME={a['name']}): {a['desc']}" for a in algs
    ) or "(none)"
    try:
        dec = llm.chat_json([
            {"role": "system", "content": "You are terse and empirical. JSON only."},
            {"role": "user", "content": PROPOSE.format(
                directive=read_directive(), stance=read_stance(), catalog=catalog_txt,
                algorithms=algs_txt, digest=dig)},
        ], required=("action",), temperature=0.4, max_tokens=32768)
    except llm.LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return "abort"
    except Exception as exc:
        print(f"\n--- cycle {i}: propose failed, skipping cycle: {str(exc)[:200]}")
        return "ok"

    action = dec.get("action")
    if action not in ("run", "write_experiment", "write_algorithm", "stop"):
        print(f"\n--- cycle {i}: unknown action {action!r}, skipping")
        return "ok"

    if action == "stop":
        ledger.append({"kind": "decision", "cycle": i, "text": json.dumps(dec)})
        print(f"\n--- cycle {i}: stop")
        print("   why:", dec.get("why", "")[:200])
        return "stop"

    algo_path = None
    algo_name = None
    if action == "write_algorithm":
        algo_name = (dec.get("name") or "").strip()
        code = dec.get("code") or ""
        if not re.fullmatch(r"a\d+[a-z0-9_]*", algo_name):
            print(f"\n--- cycle {i}: bad algorithm name {algo_name!r} (expected aNN_slug), skipping")
            return "ok"
        if not code.strip():
            print(f"\n--- cycle {i}: empty code for {algo_name}, skipping")
            return "ok"
        try:
            _validate_algorithm_code(code, f"{algo_name}.py")
        except (SyntaxError, ValueError) as exc:
            print(f"\n--- cycle {i}: invalid algorithm {algo_name}: {exc}, skipping")
            return "ok"
        algo_path = ROOT / "algorithms" / f"{algo_name}.py"
        algo_path.parent.mkdir(exist_ok=True)
        algo_path.write_text(code)
        target_exp = (dec.get("experiment") or "e07_algo_bench").strip()
        exp = target_exp if target_exp in known else "e07_algo_bench"
        params = dict(dec.get("params") or {})
        if exp == "e07_algo_bench":
            params.setdefault("only", ["dpll", "walksat", algo_name])
    elif action == "write_experiment":
        name = (dec.get("name") or "").strip()
        code = dec.get("code") or ""
        if not re.fullmatch(r"e\d+[a-z0-9_]*", name):
            print(f"\n--- cycle {i}: bad experiment name {name!r}, skipping")
            return "ok"
        if not code.strip():
            print(f"\n--- cycle {i}: empty code for {name}, skipping")
            return "ok"
        try:
            compile(code, f"{name}.py", "exec")
        except SyntaxError as exc:
            print(f"\n--- cycle {i}: syntax error in {name}: {exc}, skipping")
            return "ok"
        path = ROOT / "experiments" / f"{name}.py"
        path.write_text(code)
        exp = name
        params = dec.get("params") or {}
    else:
        exp = (dec.get("experiment") or "").strip()
        if exp not in known:
            print(f"\n--- cycle {i}: unknown experiment {exp!r}, skipping")
            return "ok"
        params = dec.get("params") or {}

    if not isinstance(params, dict):
        params = {}

    ledger.append({"kind": "decision", "cycle": i, "text": json.dumps(
        {k: v for k, v in dec.items() if k != "code"})})
    label = f"{algo_name} via {exp}" if algo_name else exp
    print(f"\n--- cycle {i}: {action} {label}")
    print("   why:", dec.get("why", ""))
    print("   expect:", str(dec.get("expect", "")))

    out = runner.run(exp, params, timeout=360)
    print(f"   ran in {out.get('secs')}s ok={out.get('ok')}")
    if not out["ok"]:
        print("   stderr:", (out.get("stderr") or out.get("error") or "")[-400:])

    # Quarantine unsound or crashing candidate algorithms so they don't pollute future suites
    bad_reason = None
    if algo_path and algo_path.exists():
        if not out["ok"]:
            bad_reason = "benchmark failed/timed out"
        elif exp == "e07_algo_bench":
            alg_rows = (out.get("result") or {}).get("algorithms") or []
            mine = [r for r in alg_rows if r.get("stem") == algo_name or r.get("algorithm") == algo_name]
            if not mine:
                bad_reason = "algorithm did not load"
            elif mine[0].get("error"):
                bad_reason = f"load error: {mine[0]['error']}"
            elif not mine[0].get("sound", False):
                fams = mine[0].get("families") or {}
                detail = ", ".join(f"{k}={v.get('wrong')}" for k, v in fams.items() if v.get("wrong", 0) > 0)
                bad_reason = f"unsound ({mine[0].get('total_wrong')} wrong" + (f": {detail})" if detail else ")")
        else:
            # Also run a fast e07 soundness gate on rand3/php_perm/xor3
            gate = runner.run("e07_algo_bench", {
                "only": [algo_name], "sizes": [20, 28], "php": [3, 4],
                "xor_sizes": [20, 32], "trials": 2, "budget_s": 0.25,
            }, timeout=60)
            if not gate["ok"]:
                bad_reason = "failed e07 soundness gate"
            else:
                alg_rows = (gate.get("result") or {}).get("algorithms") or []
                mine = [r for r in alg_rows if r.get("stem") == algo_name or r.get("algorithm") == algo_name]
                if not mine or mine[0].get("error") or not mine[0].get("sound", False):
                    if mine and not mine[0].get("error"):
                        fams = mine[0].get("families") or {}
                        detail = ", ".join(f"{k}={v.get('wrong')}" for k, v in fams.items() if v.get("wrong", 0) > 0)
                        bad_reason = (f"failed e07 soundness gate ({mine[0].get('total_wrong')} wrong"
                                      + (f": {detail})" if detail else ")"))
                    else:
                        bad_reason = f"failed e07 soundness gate ({mine[0].get('error') if mine else 'missing'})"
            # And check any `wrong` counter reported for this solver anywhere in the target experiment result
            if not bad_reason:
                w = _find_algo_wrong(out.get("result"), algo_name)
                if w > 0:
                    bad_reason = f"unsound on {exp} ({w} wrong)"
        if bad_reason:
            q_path = algo_path.with_name(f"_{algo_path.name}")
            algo_path.replace(q_path)
            print(f"   quarantined {algo_name} -> _{algo_path.name} ({bad_reason})")
            if isinstance(out.get("result"), dict):
                out["result"]["quarantined"] = {"algorithm": algo_name, "reason": bad_reason}

    verdict = {"verdict": "inconclusive", "fact": out.get("error", "run failed")}
    abort_after = False
    if out["ok"]:
        try:
            verdict = llm.chat_json([
                {"role": "system", "content": "You judge experiment results. JSON only."},
                {"role": "user", "content": JUDGE.format(
                    expect=dec.get("expect", ""), why=dec.get("why", ""),
                    params=json.dumps(params), result=json.dumps(out["result"]))},
            ], required=("verdict", "fact"), temperature=0.1, max_tokens=4096,
               model=llm.FAST_MODEL)
        except llm.LLMError as exc:
            verdict = {"verdict": "inconclusive", "fact": f"judge unreachable: {exc}"[:200]}
            abort_after = True
        except Exception as exc:
            verdict = {"verdict": "inconclusive", "fact": f"judge failed: {exc}"[:200]}

    if bad_reason:
        if verdict.get("verdict") == "supported":
            verdict["verdict"] = "refuted"
        verdict["bearing"] = "neutral"
        fact = verdict.get("fact") or ""
        if "quarantined" not in fact.lower():
            verdict["fact"] = f"[QUARANTINED: {bad_reason}] {fact}".strip()

    ledger.append({
        "kind": "result", "cycle": i, "experiment": label, "params": params,
        "verdict": verdict.get("verdict"), "bearing": verdict.get("bearing", "neutral"),
        "text": verdict.get("fact"), "next": verdict.get("next"),
        "result": {"secs": out.get("secs"), "summary": out.get("result")},
    })
    print(f"   verdict: {verdict.get('verdict')} [{verdict.get('bearing', 'neutral')}] :: {verdict.get('fact', '')}")
    return "abort" if abort_after else "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=None,
                    help="number of cycles to run (default: 3, or 0 if only --consolidate is passed)")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--report", action="store_true", help="print the results table and exit")
    ap.add_argument("--consolidate", action="store_true",
                    help="rewrite state/stance.md from the ledger after the cycles")
    ap.add_argument("--openrouter", action="store_true",
                    help="use OpenRouter (https://openrouter.ai/api/v1) with OPENROUTER_API_KEY")
    ap.add_argument("--api-key", help="override API key (OPENROUTER_API_KEY / PNP_LLM_API_KEY)")
    ap.add_argument("--base", help="override PNP_LLM_BASE")
    ap.add_argument("--model", help="override smart model for propose/consolidate (e.g. google/gemini-4-neon)")
    ap.add_argument("--fast-model", help="override fast model for judge (e.g. deepseek/deepseek-v4.1-flash-1017)")
    args = ap.parse_args()
    if args.openrouter or (args.api_key and args.api_key.startswith("sk-or-")):
        llm.use_openrouter(model=args.model, fast_model=args.fast_model, api_key=args.api_key)
    else:
        if args.api_key:
            llm.API_KEY = args.api_key
        if args.base:
            llm.BASE = args.base.rstrip("/")
        if args.model:
            llm.MODEL = args.model
            if not args.fast_model and not (
                llm.os.environ.get("OPENROUTER_FAST_MODEL")
                or llm.os.environ.get("PNP_LLM_FAST_MODEL")
            ):
                llm.FAST_MODEL = args.model
        if args.fast_model:
            llm.FAST_MODEL = args.fast_model
    if args.base and args.openrouter:
        llm.BASE = args.base.rstrip("/")
    if args.report:
        print(_table())
        print("\ntally:", ledger.tally())
        return
    print(f"llm: {llm.BASE}  smart={llm.MODEL}  fast={llm.FAST_MODEL}")
    if args.once:
        n = 1
    elif args.cycles is not None:
        n = args.cycles
    elif args.consolidate:
        n = 0
    else:
        n = 3
    last_cycle = max((r.get("cycle", 0) for r in ledger.load()), default=0)
    aborted = False
    for i in range(last_cycle + 1, last_cycle + n + 1):
        status = cycle(i)
        if status == "abort":
            aborted = True
            break
        if status == "stop":
            break
    if args.consolidate and not aborted:
        if not consolidate():
            aborted = True
    print("\ntally:", ledger.tally())
    if aborted:
        sys.exit(1)


if __name__ == "__main__":
    main()
