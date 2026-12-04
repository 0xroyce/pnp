#!/usr/bin/env python3
"""Phase 2: FunSearch / AlphaTensor-Style Constructive Discovery Engine.

Instead of benchmarking known textbook SAT solvers, this engine evolves *Python
circuit/extension synthesizer programs* against 100%-exact verifiers (`2^n` bitset
truth tables and RUP proof checks) with smooth integer/continuous fitness scores:

  - `t01_clique_xor_and`: Sub-brute-force nonlinear gate count (multiplicative
    complexity over GF(2)) for exact Triangle/Clique detection on N=6 & N=7 graphs.
  - `t02_bool_matmul_3x3`: Exact 3x3 Boolean matrix multiplication gate minimization.
  - `t03_goldreich_p5_distinguisher`: General <=4n-gate distinguisher compiler for
    linear-stretch Goldreich P5 PRG (m=2n) across held-out hypergraphs.
  - `t04_ef_extension_synthesizer`: RUP-verified Extended-Frege auxiliary-variable
    synthesizer scored by geometric-mean CDCL conflict compression on hard UNSATs.

Three-tier OpenRouter loop:
  - PI / Strategist (`google/gemini-4-carbon`): inspects champion code + leaderboard,
    selects target tasks & island mathematical strategies, and decides when a genuine
    record warrants alerting the user (`state/inbox.md`).
  - Evolutionary Mutator (`google/gemini-4-neon`): mutates/crosses over parent
    constructor programs (can embed algebraic identities, Strassen/Karatsuba/Boolean
    factoring, OR fast 1-5s local search / simulated annealing inside the constructor!).

Usage:
  python3 discover.py                         # autonomous multi-epoch evolutionary search
  python3 discover.py --stop-on-record        # pause & alert immediately on a major record
  python3 discover.py --task t01_clique_xor_and --epochs 3
  python3 discover.py --board                 # print current leaderboard & exit
"""
import argparse
import datetime as dt
import json
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from core import llm
from discovery import population, tasks

STATE = ROOT / "state"
INBOX_PATH = STATE / "inbox.md"
DISC_LOG_PATH = STATE / "discovery_orchestrator.jsonl"

PI_PROMPT = """You are the Principal Investigator guiding a FunSearch / AlphaTensor-style evolutionary
discovery engine aimed at constructive breakthroughs related to P vs NP and circuit/proof complexity.

Every candidate is 100% EXACT-VERIFIED (exhaustive 2^15..2^21 bitset truth tables for circuits;
strict RUP proof checking + SAT controls for Extended-Frege extensions). Unsoundness is impossible.

Key FunSearch superpower to exploit:
Candidate Python functions run in a 35-second subprocess and return `(gates, outputs)` or
`(ext_defs, rup_clauses)`. That means a candidate function does NOT have to be a static hand-written
formula — it can combine **algebraic structure** (e.g. trace(A^3)/2 over GF(2) or Z/4Z bit-sliced,
inclusion-exclusion, Karatsuba/Laderman/Boolean absorption, common-subexpression factoring, Fourier
parity tests, co-occurrence hypergraph clustering) WITH **in-constructor optimization** (e.g. greedy
gate sharing, DAG peephole rewriting, or 1-3 seconds of simulated annealing / hill-climbing inside
Python before returning the verified circuit)!

== AVAILABLE TASKS ==
{task_specs}

== CURRENT LEADERBOARD ==
{board}

== CURRENT CHAMPION PROGRAMS ==
{champions_code}

== RECENT EVOLUTIONARY ATTEMPTS ==
{recent_digest}

{forced_task_note}

Plan the next evolutionary epoch (`1..3` mutation batches across islands `0, 1, 2`).
Return ONE JSON object, nothing else:
{{
  "status": "continue|milestone|breakthrough|wrap_up",
  "notify_user": true|false,
  "headline": "<one crisp sentence on current discovery status>",
  "diagnosis": "<2-3 sentences analyzing current champions, why mutations succeeded/failed, and the mathematical idea to try next>",
  "mutations": [
    {{
      "task": "<one of the task names>",
      "island": <0|1|2>,
      "strategy": "<concrete mathematical + algorithmic blueprint for the mutator model on this island>"
    }}
  ],
  "user_report": "<markdown summary for state/inbox.md if notify_user is true, else empty string>"
}}
Keep `mutations` between 3 and 6 items (0 if `status == 'wrap_up'`). Set `notify_user: true` ONLY when
a genuinely non-trivial new record has already been verified on the leaderboard or when wrapping up."""


MUTATE_PROMPT = """You are an evolutionary code-synthesis engine (FunSearch / AlphaEvolve style).
Your job is to write an improved, 100%-exact Python module for task `{task_name}` (`{title}`).

== TASK SPECIFICATION ==
Entry function required: `def {entry_fn}(...)`
Goal: {goal}

Constraints:
- Pure Python stdlib + `numpy` ONLY. NEVER import `pysat`, `core`, `discovery`, `os`, `sys`, `subprocess`.
- Circuit gates allowed: `("XOR", a, b)`, `("XNOR", a, b)`, `("AND", a, b)`, `("OR", a, b)`,
  `("NAND", a, b)`, `("NOR", a, b)`, `("ANDN", a, b)`, `("NOT", a)`.
  Wire `0 .. n_inputs-1` are the primary inputs; gate `k` (0-indexed) creates wire `n_inputs + k`
  and may ONLY reference wires `< n_inputs + k`.
  NOTE: `XOR` and `NOT` count as **0 nonlinear gates** (`AND`, `OR`, `NAND`, `NOR`, `ANDN` each count as 1 nonlinear gate)!
- For `t04_ef_extension_synthesizer`, `ext_defs` allows `("AND"|"OR"|"XOR", l1, l2)` and
  `("XOR3"|"MAJ3"|"ITE", l1, l2, l3)`, defining fresh variables `nvars + 1, nvars + 2, ...`, and every
  clause in `rup_clauses` MUST be 1-step Reverse Unit Propagation (RUP) derivable from
  `clauses + ext_clauses + earlier_rup_clauses`!
- Must finish within 25 seconds total runtime. You MAY use clean helper functions, memoized CSE
  deduplication (never emit duplicate `(op, min(a,b), max(a,b))` gates!), algebraic decompositions,
  or fast deterministic search inside `{entry_fn}`.

== PI MATHEMATICAL STRATEGY FOR THIS MUTATION (ISLAND {island}) ==
{strategy}

== PARENT PROGRAM(S) FROM ISLAND {island} (Beat score: {parent_best_score:.4f}) ==
{parents_txt}

Return ONE JSON object, nothing else:
{{
  "idea": "<one concise sentence describing your mathematical/algorithmic improvement>",
  "code": "<complete standalone Python file implementing {entry_fn}>"
}}"""


def _task_specs_text():
    out = []
    for tname, s in tasks.TASKS.items():
        out.append(f"- `{tname}` (`{s['entry_fn']}`): {s['goal']}")
    return "\n".join(out)


def _champions_code_text(only_task=None):
    best = population.best_by_task()
    chunks = []
    for tname in tasks.TASKS:
        if only_task and tname != only_task:
            continue
        rec = best.get(tname)
        if not rec:
            continue
        code = rec.get("code", "")
        if len(code) > 3500:
            code = code[:3500] + "\n# ... [truncated]"
        chunks.append(
            f"=== {tname} (score={rec['score']:.4f} | {rec.get('primary_metric')}) ===\n{code}"
        )
    return "\n\n".join(chunks) or "(none)"


def _write_inbox(status, headline, diagnosis, user_report, gen_num):
    STATE.mkdir(exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    section = (
        f"## [{stamp}] DISCOVERY {status.upper()} (gen {gen_num}): {headline}\n\n"
        f"**PI Audit:** {diagnosis}\n\n"
        f"{(user_report or '').strip()}\n\n---\n\n"
    )
    existing = INBOX_PATH.read_text() if INBOX_PATH.exists() else "# Orchestrator Inbox (Important Updates Only)\n\n"
    if existing.startswith("# Orchestrator Inbox"):
        head, _, rest = existing.partition("\n\n")
        INBOX_PATH.write_text(f"{head}\n\n{section}{rest}")
    else:
        INBOX_PATH.write_text(section + existing)


def _log_pi(entry):
    STATE.mkdir(exist_ok=True)
    with open(DISC_LOG_PATH, "a") as f:
        f.write(json.dumps({"ts": round(time.time(), 2), **entry}) + "\n")


def run_pi_plan(epoch, forced_task=None):
    board = population.BOARD_PATH.read_text() if population.BOARD_PATH.exists() else "(no board)"
    note = (
        f"IMPORTANT: The user pinned `--task {forced_task}` — schedule ALL `mutations` on `{forced_task}`!"
        if forced_task else ""
    )
    prompt = PI_PROMPT.format(
        task_specs=_task_specs_text(),
        board=board,
        champions_code=_champions_code_text(only_task=forced_task),
        recent_digest=population.recent_history_digest(24),
        forced_task_note=note,
    )
    dec = llm.chat_json(
        [
            {"role": "system", "content": "You are an AlphaTensor/FunSearch complexity-theory PI. JSON only."},
            {"role": "user", "content": prompt},
        ],
        required=("status", "notify_user", "headline", "diagnosis", "mutations"),
        temperature=0.35,
        max_tokens=12288,
        timeout=300,
        model=llm.ORCHESTRATOR_MODEL,
        reasoning_max_tokens=2048,
    )
    _log_pi({"epoch": epoch, **dec})
    return dec


def run_single_mutation(gen_num, task_name, island, strategy, rng):
    spec = tasks.TASKS[task_name]
    parents = population.sample_parents(task_name, island, rng=rng)
    parent_best = parents[0]["score"] if parents else -1e9
    parents_txt = "\n\n".join(
        f"--- Parent {idx + 1} (score={p['score']:.4f} | {p.get('primary_metric')}) ---\n{p['code']}"
        for idx, p in enumerate(parents)
    ) or spec["seed_code"]

    prompt = MUTATE_PROMPT.format(
        task_name=task_name,
        title=spec["title"],
        entry_fn=spec["entry_fn"],
        goal=spec["goal"],
        island=island,
        strategy=strategy,
        parent_best_score=parent_best,
        parents_txt=parents_txt,
    )
    reply = llm.chat_json(
        [
            {"role": "system", "content": "You write exact, self-contained mathematical Python programs. JSON only."},
            {"role": "user", "content": prompt},
        ],
        required=("idea", "code"),
        temperature=0.55,
        max_tokens=24576,
        timeout=300,
        model=llm.MODEL,
    )
    idea = (reply.get("idea") or "").strip()
    code = reply.get("code") or ""

    cur_best_map = population.best_by_task()
    prev_global_best = cur_best_map[task_name]["score"] if task_name in cur_best_map else -1e18

    ev = tasks.evaluate_in_subprocess(task_name, code, timeout_s=35.0)
    is_new_best = bool(ev.get("valid") and ev["score"] > prev_global_best + 1e-9)

    rec = population.append_entry({
        "gen": gen_num,
        "task": task_name,
        "island": island,
        "origin": "mutation",
        "strategy": strategy,
        "idea": idea,
        "valid": bool(ev.get("valid")),
        "is_new_best": is_new_best,
        "score": ev.get("score"),
        "primary_metric": ev.get("primary_metric"),
        "details": ev.get("details"),
        "error": ev.get("error"),
        "secs": ev.get("secs"),
        "code": code if ev.get("valid") else code[:1500],
    })
    if is_new_best:
        population.save_champion(task_name, rec)
    population.rebuild_board()
    return rec, prev_global_best


def main():
    ap = argparse.ArgumentParser(description="Phase 2 FunSearch / Exact Circuit & Identity Discovery Engine")
    ap.add_argument("--epochs", type=int, default=4, help="number of Carbon-4 PI epochs to run (default: 4)")
    ap.add_argument("--task", choices=list(tasks.TASKS.keys()), help="focus exclusively on one discovery task")
    ap.add_argument("--seed-only", action="store_true", help="verify & register seed baselines and exit")
    ap.add_argument("--board", action="store_true", help="print current discovery leaderboard and exit")
    ap.add_argument("--stop-on-record", action="store_true",
                    help="pause and return to user as soon as a new global record is verified")
    ap.add_argument("--stop-on-milestone", action="store_true",
                    help="pause when PI declares milestone/breakthrough/wrap_up")
    args = ap.parse_args()

    if args.board:
        population.ensure_seeded(verbose=False)
        print(population.BOARD_PATH.read_text())
        return

    print(
        f"discover (Phase 2 FunSearch): {llm.BASE}\n"
        f"  PI={llm.ORCHESTRATOR_MODEL}  mutator={llm.MODEL}"
    )
    population.ensure_seeded(verbose=True)
    if args.seed_only:
        print(f"\nLeaderboard written to {population.BOARD_PATH}")
        return

    rng = random.Random()
    existing = population.load_all()
    gen_counter = max((r.get("gen", 0) for r in existing), default=0)
    records_broken = []

    for ep in range(1, args.epochs + 1):
        print(f"\n=== Discovery Epoch {ep}/{args.epochs}: PI ({llm.ORCHESTRATOR_MODEL}) planning mutations ===")
        try:
            dec = run_pi_plan(ep, forced_task=args.task)
        except llm.LLMError as exc:
            print(f"PI error: {exc}", file=sys.stderr)
            sys.exit(1)

        status = (dec.get("status") or "continue").strip().lower()
        notify = bool(dec.get("notify_user"))
        headline = dec.get("headline", "")
        diagnosis = dec.get("diagnosis", "")
        muts = dec.get("mutations") or []

        print(f"  status={status}  mutations={len(muts)}  notify_user={notify}")
        print(f"  headline: {headline}")
        print(f"  diagnosis: {diagnosis}")

        if notify or status in ("breakthrough", "milestone", "wrap_up"):
            _write_inbox(status, headline, diagnosis, dec.get("user_report", ""), gen_counter)

        if status in ("breakthrough", "wrap_up") or not muts:
            break
        if status == "milestone" and args.stop_on_milestone:
            break

        hit_record_this_epoch = False
        for m_spec in muts[:6]:
            tname = args.task or (m_spec.get("task") or "").strip()
            if tname not in tasks.TASKS:
                continue
            isl = int(m_spec.get("island") or 0) % population.NUM_ISLANDS
            strat = (m_spec.get("strategy") or "").strip()
            gen_counter += 1
            print(f"\n--- gen {gen_counter}: {tname} [island {isl}] ---")
            print(f"   strategy: {strat[:180]}")
            try:
                rec, prev_best = run_single_mutation(gen_counter, tname, isl, strat, rng)
            except llm.LLMError as exc:
                print(f"mutator error: {exc}", file=sys.stderr)
                sys.exit(1)
            except Exception as exc:
                print(f"   mutation skipped ({exc})")
                continue

            print(f"   idea: {rec.get('idea', '')}")
            if rec["valid"]:
                tag = f"★ NEW RECORD (prev {prev_best:.4f}) ★" if rec["is_new_best"] else "valid"
                print(f"   result: {tag}  score={rec['score']:.4f}  [{rec['primary_metric']}] ({rec.get('secs')}s)")
                if rec["is_new_best"]:
                    records_broken.append(rec)
                    hit_record_this_epoch = True
            else:
                print(f"   result: INVALID ({rec.get('secs')}s) :: {rec.get('error')}")

        if hit_record_this_epoch and args.stop_on_record:
            best_rec = records_broken[-1]
            _write_inbox(
                "record",
                f"New verified champion on {best_rec['task']}: {best_rec['primary_metric']}",
                f"Idea: {best_rec.get('idea')}",
                f"Saved verified champion to `discovery/champions/{best_rec['task']}_best.py`.",
                gen_counter,
            )
            break

    print("\n" + "=" * 72)
    print(f"DISCOVERY SUMMARY (generations: {gen_counter}, new records this run: {len(records_broken)})")
    for r in records_broken:
        print(f"  ★ {r['task']} (gen {r['gen']}): score={r['score']:.4f} -> {r['primary_metric']}")
        print(f"    idea: {r.get('idea')}")
    print(f"\nLeaderboard: {population.BOARD_PATH}\a")
    print("=" * 72)


if __name__ == "__main__":
    main()
