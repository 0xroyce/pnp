#!/usr/bin/env python3
"""Autonomous Orchestrator Agent for the P vs NP research loop.

Three-tier OpenRouter architecture:
  1. Orchestrator (PI / Skeptical Auditor): google/gemini-4-carbon (reasoning=high)
     Plans multi-cycle research arcs, inspects code & raw numbers, enforces strict
     anti-textbook discipline, and decides whether to continue, pivot, or stop and
     report back to the user.
  2. Worker (Algorithm & Benchmark Engineer): google/gemini-4-neon
     Executes individual cycles inside agent.py following state/directive.md.
  3. Judge (Fast Quantitative Extractor): deepseek/deepseek-v4.1-flash-1017
     Extracts per-cycle metrics and stance bearing.

Usage:
  python3 orchestrator.py                     # autonomous multi-epoch run (stops on breakthrough/wrap_up or max-epochs)
  python3 orchestrator.py --plan-only         # run Carbon 4 once to audit current state & write state/directive.md
  python3 orchestrator.py --max-epochs 8 --quiet
"""
import argparse
import contextlib
import datetime as dt
import io
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import agent
from core import ledger, llm, runner

ROOT = pathlib.Path(__file__).resolve().parent
STATE = ROOT / "state"
DIRECTIVE_PATH = STATE / "directive.md"
INBOX_PATH = STATE / "inbox.md"
ORCH_LOG_PATH = STATE / "orchestrator.jsonl"

ORCHESTRATOR_PROMPT = """You are the autonomous Principal Investigator & Skeptical Orchestrator for a P vs NP research lab.

The human researcher's North Star: **actively try to get toward P = NP** — i.e., search for
constructive, 100%-sound polynomial or exponent-reducing algorithms, novel auxiliary-variable
synthesis (automated Extended Resolution / Bounded Variable Addition), algebraic-CDCL clause
lifting, spectral/message-passing/tensor reductions, or causal structural decompositions that
attack genuinely hard SAT barriers.

At the same time, you are a **ruthless scientific skeptic** who NEVER wastes API credits or fools yourself:
1. DO NOT re-implement known 1980s-2010s textbook lower bounds just to watch them fail (plain Resolution,
   plain Cutting Planes, level-2 Sherali-Adams, ROBDDs, or toy floating-point SOS/SDP — O'Donnell & Witmer
   already proved Lasserre/SOS lower bounds on Goldreich P5 below stretch n^1.5).
2. DO NOT confuse solver *incompleteness* (returning "unknown" in milliseconds on underdetermined systems)
   or *arbitrary timeout cutoffs* (e.g. hitting a 6.0s cap when k=24 took 6.03s) with asymptotic walls.
   Always check raw runtimes and out-of-sample scaling predictions.
3. DO NOT claim a breakthrough toward P = NP from breaking a solver-specific proof-search artifact
   (PHP, XOR, Clique-Coloring, or Array-vs-Wallace multiplier miters). Any genuine step toward P = NP
   MUST reduce the fitted asymptotic exponent (or achieve polynomial scaling) out-of-sample on an
   **average-case hard family** (e.g., refuting UNSAT Goldreich P5 at linear stretch m = 2n..3n, or
   refuting UNSAT random 3-SAT just above threshold r >= 4.3) with 0 wrong verdicts.
4. High-value causal/constructive lines of attack currently open:
   - Quick hygiene check (if still open): verify uncensored k=28,32 scaling of `a24_zring_miter_clean`
     (30s budget) against its k^4.16 (1.9x / 3.3x) out-of-sample prediction.
   - Causal industrial-easiness experiments (outcomes NOT canned in textbooks):
     * Community-Attachment random 3-SAT dose-response at fixed n and r=4.26, sweeping modularity Q
       and fitting CDCL alpha(Q) vs Q (testing Mull-Fremont-Seshia vs modularity easiness).
     * Degree- & clause-length-preserving literal-occurrence rewiring of `e30` industrial instances
       (destroying Q/topology while keeping exact literal degrees & clause sizes) to test causality.
   - Constructive algorithmic attacks on hard barriers (UNSAT Goldreich P5 at m=2n..n^1.25 and UNSAT rand3):
     * Automated extension-variable synthesis (Bounded Variable Addition / pair-or-gate compression + CDCL/GF(2)),
     * Incremental XOR-conflict / algebraic clause learning coupled inside a pure-Python 1-UIP CDCL
       search loop (NOTE: `algorithms/` MUST use only Python stdlib + numpy and NEVER import `pysat`),
     * Higher-order / 2-step algebraic cancellation or spectral/eigenvector variable ordering + decimation.
5. **Know when to wrap up (`status = "wrap_up"`)**: If all constructive ideas achievable inside this
   Python/PySAT/Lean harness have been tested and further cycles would merely spin wheels or re-test
   known barriers, STOP (`"status": "wrap_up"`, `"cycles": 0`, `"notify_user": true`) and give the user
   an honest, decisive executive report on what was achieved, what failed, and what external tools or
   theoretical leap would be required next.

== CURRENT STANCE (excluding full table) ==
{stance_head}

== PREVIOUS ORCHESTRATOR DIRECTIVE ==
{prev_directive}

== CATALOG SUMMARY ==
Experiments ({n_exp}): {exp_names}
Algorithms ({n_alg}): {alg_names}

== RECENT LEDGER DIGEST ==
{digest}

== RAW NUMBERS FROM LAST 3 RESULTS ==
{recent_raw}

== INSPECTED SOURCE FILES ==
{inspected_code}

Decide the next research epoch. Return ONE JSON object, nothing else:
{{
  "status": "continue|milestone|breakthrough|wrap_up",
  "notify_user": true|false,
  "cycles": <int 0..5: 0 if wrap_up or immediate breakthrough halt, else 2..4>,
  "headline": "<one crisp sentence summarizing current state / why notifying user>",
  "diagnosis": "<2-4 sentences: ruthless technical audit of the latest runs and current frontier>",
  "directive": "<clear numbered instructions (markdown) for the Worker agent over the next `cycles` cycles: exact experiment/algorithm designs, parameters, budgets, and falsifiable out-of-sample predictions>",
  "user_report": "<markdown report for state/inbox.md when notify_user is true (empty string if false): what we tested, exact numbers, why it matters for P=NP, and recommended decision>",
  "inspect_next": ["<optional relative path like algorithms/a24_zring_miter_clean.py or experiments/e30_industrial_structure.py, max 3>"]
}}"""


def _stance_head():
    p = STATE / "stance.md"
    if not p.exists():
        return "(no stance.md yet)"
    txt = p.read_text()
    marker = "\n## Results"
    idx = txt.find(marker)
    return txt[:idx].strip() if idx != -1 else txt[:4000].strip()


def _recent_raw(k=3):
    rows = [r for r in ledger.load() if r.get("kind") == "result"][-k:]
    out = []
    for r in rows:
        raw = json.dumps(r.get("result", {}).get("summary", {}))
        if len(raw) > 2200:
            raw = raw[:2200] + " ...[truncated]"
        out.append(f"[cycle {r.get('cycle')} | {r.get('experiment')} | {r.get('verdict')}]\n{raw}")
    return "\n\n".join(out) or "(none)"


def _default_recent_files():
    files = []
    for sub in ("algorithms", "experiments"):
        d = ROOT / sub
        if d.exists():
            cands = sorted(
                (p for p in d.glob("*.py") if not p.name.startswith("_")),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if cands:
                files.append(str(cands[0].relative_to(ROOT)))
    return files[:2]


def _load_inspected_files(rel_paths):
    paths = list(dict.fromkeys((rel_paths or []) + _default_recent_files()))[:3]
    chunks = []
    for rel in paths:
        rel_clean = str(rel).strip().lstrip("/")
        p = (ROOT / rel_clean).resolve()
        if not str(p).startswith(str(ROOT)) or not p.is_file():
            continue
        content = p.read_text(errors="replace")
        if len(content) > 5000:
            content = content[:5000] + "\n# ... [truncated]"
        chunks.append(f"--- {rel_clean} ---\n{content}")
    return "\n\n".join(chunks) or "(none)"


def _last_requested_files():
    if not ORCH_LOG_PATH.exists():
        return []
    lines = [l.strip() for l in ORCH_LOG_PATH.read_text().splitlines() if l.strip()]
    if not lines:
        return []
    try:
        last = json.loads(lines[-1])
        return last.get("inspect_next") or []
    except Exception:
        return []


def _append_orch_log(entry):
    STATE.mkdir(exist_ok=True)
    row = {"ts": round(time.time(), 2), **entry}
    with open(ORCH_LOG_PATH, "a") as f:
        f.write(json.dumps(row) + "\n")


def _write_inbox(status, headline, diagnosis, user_report, cycle_num):
    STATE.mkdir(exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    section = (
        f"## [{stamp}] {status.upper()} (at cycle {cycle_num}): {headline}\n\n"
        f"**Orchestrator Audit:** {diagnosis}\n\n"
        f"{(user_report or '').strip()}\n\n---\n\n"
    )
    existing = INBOX_PATH.read_text() if INBOX_PATH.exists() else "# Orchestrator Inbox (Important Updates Only)\n\n"
    if existing.startswith("# Orchestrator Inbox"):
        head, _, rest = existing.partition("\n\n")
        INBOX_PATH.write_text(f"{head}\n\n{section}{rest}")
    else:
        INBOX_PATH.write_text(section + existing)


def plan_epoch(epoch_idx):
    cat = runner.catalog()
    algs = runner.algorithms_catalog()
    prev_dir = DIRECTIVE_PATH.read_text().strip() if DIRECTIVE_PATH.exists() else "(none yet)"
    inspect_list = _last_requested_files()
    prompt = ORCHESTRATOR_PROMPT.format(
        stance_head=_stance_head(),
        prev_directive=prev_dir,
        n_exp=len(cat),
        exp_names=", ".join(c["name"] for c in cat),
        n_alg=len(algs),
        alg_names=", ".join(a["stem"] for a in algs),
        digest=ledger.digest(35),
        recent_raw=_recent_raw(3),
        inspected_code=_load_inspected_files(inspect_list),
    )
    dec = llm.chat_json(
        [
            {"role": "system", "content": "You are a rigorous complexity-theory PI. Output one JSON object only."},
            {"role": "user", "content": prompt},
        ],
        required=("status", "notify_user", "cycles", "headline", "diagnosis", "directive"),
        temperature=0.3,
        max_tokens=16384,
        timeout=360,
        model=llm.ORCHESTRATOR_MODEL,
        reasoning_max_tokens=2048,
    )
    last_cyc = max((r.get("cycle", 0) for r in ledger.load()), default=0)
    _append_orch_log({"epoch": epoch_idx, "at_cycle": last_cyc, **dec})
    directive_txt = (dec.get("directive") or "").strip()
    if directive_txt:
        STATE.mkdir(exist_ok=True)
        DIRECTIVE_PATH.write_text(
            f"# Orchestrator Directive (epoch {epoch_idx}, after cycle {last_cyc})\n"
            f"**Headline:** {dec.get('headline', '')}\n\n"
            f"{directive_txt}\n"
        )
    return dec, last_cyc


def _run_worker_cycle(c_num, quiet=False):
    if not quiet:
        return agent.cycle(c_num)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        status = agent.cycle(c_num)
    rows = [r for r in ledger.load() if r.get("kind") == "result" and r.get("cycle") == c_num]
    if rows:
        r = rows[-1]
        secs = (r.get("result") or {}).get("secs")
        print(
            f"  [c{c_num}] {r.get('experiment')} -> {r.get('verdict')} "
            f"[{r.get('bearing', 'neutral')}] ({secs}s): {(r.get('text') or '')[:140]}"
        )
    else:
        tail = " ".join(buf.getvalue().strip().split())[-160:]
        print(f"  [c{c_num}] status={status} :: {tail}")
    return status


def main():
    ap = argparse.ArgumentParser(description="Autonomous P vs NP Orchestrator Agent")
    ap.add_argument("--max-epochs", type=int, default=5,
                    help="maximum orchestrator planning epochs per run (default: 5)")
    ap.add_argument("--max-cycles", type=int, default=16,
                    help="hard cap on total worker cycles across this run (default: 16)")
    ap.add_argument("--plan-only", action="store_true",
                    help="run 1 orchestrator planning call, update state/directive.md, and exit")
    ap.add_argument("--stop-on-milestone", action="store_true",
                    help="also pause and return to user on 'milestone' (default only pauses on 'breakthrough' or 'wrap_up')")
    ap.add_argument("--quiet", action="store_true",
                    help="print compact 1-line progress per worker cycle")
    ap.add_argument("--orchestrator-model", help="override orchestrator model (default: google/gemini-4-carbon)")
    ap.add_argument("--worker-model", help="override worker model (default: google/gemini-4-neon)")
    ap.add_argument("--fast-model", help="override judge model (default: deepseek/deepseek-v4.1-flash-1017)")
    args = ap.parse_args()

    if args.orchestrator_model:
        llm.ORCHESTRATOR_MODEL = args.orchestrator_model
    if args.worker_model:
        llm.MODEL = args.worker_model
    if args.fast_model:
        llm.FAST_MODEL = args.fast_model

    print(
        f"orchestrator: {llm.BASE}\n"
        f"  PI={llm.ORCHESTRATOR_MODEL}  worker={llm.MODEL}  judge={llm.FAST_MODEL}"
    )

    total_cycles_run = 0
    important_events = []

    for ep in range(1, args.max_epochs + 1):
        cur_last_cyc = max((r.get("cycle", 0) for r in ledger.load()), default=0)
        reused = False
        if ep == 1 and not args.plan_only and ORCH_LOG_PATH.exists() and DIRECTIVE_PATH.exists():
            lines = [l.strip() for l in ORCH_LOG_PATH.read_text().splitlines() if l.strip()]
            if lines:
                try:
                    cached = json.loads(lines[-1])
                    if cached.get("at_cycle") == cur_last_cyc and (cached.get("cycles") or 0) > 0:
                        dec, last_cyc, reused = cached, cur_last_cyc, True
                        print(f"\n=== Epoch {ep}/{args.max_epochs}: Using fresh directive prepared at cycle {last_cyc} ===")
                except Exception:
                    pass
        if not reused:
            print(f"\n=== Epoch {ep}/{args.max_epochs}: Orchestrator ({llm.ORCHESTRATOR_MODEL}) reviewing state ===")
            try:
                dec, last_cyc = plan_epoch(ep)
            except llm.LLMError as exc:
                print(f"orchestrator error: {exc}", file=sys.stderr)
                sys.exit(1)

        status = (dec.get("status") or "continue").strip().lower()
        notify = bool(dec.get("notify_user"))
        headline = dec.get("headline", "")
        diagnosis = dec.get("diagnosis", "")
        user_report = dec.get("user_report", "")
        req_cycles = max(0, min(int(dec.get("cycles") or 0), 5))

        print(f"  status={status}  cycles={req_cycles}  notify_user={notify}")
        print(f"  headline: {headline}")
        print(f"  diagnosis: {diagnosis}")

        if args.plan_only:
            print(f"\nDirective written to {DIRECTIVE_PATH}")
            return

        if notify or status in ("breakthrough", "wrap_up", "milestone"):
            _write_inbox(status, headline, diagnosis, user_report, last_cyc)
            important_events.append((status, last_cyc, headline, diagnosis, user_report))

        if status in ("breakthrough", "wrap_up") or req_cycles == 0:
            break
        if status == "milestone" and args.stop_on_milestone:
            break
        if total_cycles_run >= args.max_cycles:
            print(f"\nReached --max-cycles={args.max_cycles} cap; stopping cleanly.")
            break

        n_to_run = min(req_cycles, args.max_cycles - total_cycles_run)
        aborted = False
        for offset in range(1, n_to_run + 1):
            c_num = last_cyc + offset
            st = _run_worker_cycle(c_num, quiet=args.quiet)
            total_cycles_run += 1
            if st == "abort":
                aborted = True
                break
            if st == "stop":
                break
        if aborted:
            print("Worker aborted due to LLM connectivity error.", file=sys.stderr)
            sys.exit(1)

        if args.quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                agent.consolidate()
        else:
            agent.consolidate()

        if total_cycles_run >= args.max_cycles:
            # Run one final Orchestrator audit so any discovery in the last batch is reported!
            print(f"\n=== Final Audit ({llm.ORCHESTRATOR_MODEL}) after {total_cycles_run} cycles ===")
            try:
                dec, last_cyc = plan_epoch(ep + 1)
                status = (dec.get("status") or "continue").strip().lower()
                if dec.get("notify_user") or status in ("breakthrough", "wrap_up", "milestone"):
                    _write_inbox(
                        status, dec.get("headline", ""), dec.get("diagnosis", ""),
                        dec.get("user_report", ""), last_cyc,
                    )
                    important_events.append((
                        status, last_cyc, dec.get("headline", ""),
                        dec.get("diagnosis", ""), dec.get("user_report", ""),
                    ))
            except Exception as exc:
                print(f"final audit skipped: {exc}", file=sys.stderr)
            break

    print("\n" + "=" * 72)
    print(f"AUTONOMOUS RUN SUMMARY (cycles executed: {total_cycles_run}, tally: {ledger.tally()})")
    if important_events:
        st, cyc, hl, diag, rep = important_events[-1]
        print(f"LATEST IMPORTANT UPDATE [{st.upper()} @ c{cyc}]: {hl}")
        print(f"Audit: {diag}")
        if rep:
            print(f"\n{rep.strip()}")
        print(f"\n(Saved to {INBOX_PATH})\a")
    else:
        print(f"No user-interrupting breakthroughs/stops yet; latest stance in {STATE / 'stance.md'}.")
    print("=" * 72)


if __name__ == "__main__":
    main()
