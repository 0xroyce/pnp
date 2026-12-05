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
  - `t05_ptf_interference_clique`: Exact Walsh-Hadamard Polynomial Threshold sparsity
    for K_3 across N=5,6,7 via destructive Fourier interference.
  - `t06_blind_circuit_lift`: Domain-erased, Monte-Carlo-proof SAT/UNSAT decision on
    scrambled n=32..36 circuits via abstract algebraic / operator lifting.
  - `t07_amortized_circuit_inversion`: Two-stage amortized structural precomputation
    (`precompute_circuit` -> `<2ms` per-target `invert_target`) on n=27 bijections.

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
LATEST_RUN_LOG = STATE / "discovery_latest.log"
RUNS_DIR = STATE / "runs"


class _TeeLogger:
    """Mirror stdout to both terminal and persistent run log files (line-flushed)."""

    def __init__(self, stream, *file_paths):
        self._stream = stream
        self._files = [open(p, "w", encoding="utf-8", buffering=1) for p in file_paths]

    def write(self, data):
        self._stream.write(data)
        self._stream.flush()
        clean = data.replace("\a", "")
        for fh in self._files:
            fh.write(clean)
            fh.flush()
        return len(data)

    def flush(self):
        self._stream.flush()
        for fh in self._files:
            fh.flush()

    def close(self):
        for fh in self._files:
            try:
                fh.close()
            except Exception:
                pass


PI_PROMPT = """You are the Principal Investigator guiding a FunSearch / AlphaTensor-style evolutionary
discovery engine aimed at constructive breakthroughs related to P vs NP and circuit/proof complexity.

Every candidate is 100% EXACT-VERIFIED (exhaustive bitset truth tables, FWHT, Glucose4 RUP checks,
witness-verified blind circuits, or exact forward-evaluated circuit preimages). Unsoundness is impossible.

== ARCHITECTURAL LESSON: THINK "WAY ABSTRACTED" (BEYOND SURFACE COMBINATORICS) ==
1. Do NOT get trapped solely in problem-specific surface combinatorics (Mantel's theorem, Laderman's
   ring tensor, bespoke PHP pattern-matching). Just as Shor / BQP ignores elliptic-curve geometry and
   lifts reversible circuits into linear operators & Fourier/spectral invariants, prioritize **domain-blind
   functorial & operator abstractions**:
   - Lifting Boolean DAGs into polynomial rings / ANF ideals `F_2[x]/(x_i^2 - x_i)`, Macaulay matrices,
     symplectic quadratic forms, ZDD/cut-sweeping equivalence classes, or differential/Jacobian flags (`t06`).
   - Amortized structural precomputation (`t07`): spending heavy one-time compute against a fixed circuit
     `F` itself (discovering implicit Kipnis-Shamir/Patarin bilinear `(x, y)` relations, 2-adic Hensel
     filtrations, or higher-order differential block-diagonalizations) so every target `y = F(x)` inverts
     in `< 2ms`!
2. Mathematical post-mortem & key algebraic subtleties across active tasks:
   - `t02_bool_matmul_3x3`: isolated 2x2 wedge sharing `(x&y)|(z&w) ^ (x&z)|(y&w)` cannot compress `C = A*B`
     because the 27 quartic terms `A[i,k1]*A[i,k2]*B[k1,j]*B[k2,j]` are GF(2)-linearly independent.
   - `t07_amortized_circuit_inversion` (crucial GF(2) calculus insight for `B2` + latency!): over
     characteristic 2 (`GF(2)`), black-box finite differences `F(x) ^ F(x ^ (1<<j))` DO NOT satisfy the
     linear chain rule when internal S-boxes have degree > 1 (higher-order cross-terms pollute `J(x)`!).
     By contrast, **formal gate-level Leibniz Automatic Differentiation** (`d(a^b) = da^db`,
     `d(a&b) = a*db ^ b*da`, `d(a|b) = (1^b)*da ^ (1^a)*db`) DOES obey the exact chain rule
     `DF(x) = L_2 * DG(L_1 x) * L_1` for arbitrary degree! Also prune dead `dual_quad_x`/`deg3_inv` code
     from `t07` and keep 4-byte LUT matrix-vector tables so `inv < 90ms` (well below the 200ms limit!).
   - `t04_ef_extension_synthesizer` (`p5_unsat` CNF encoding note): `p5_unsat` has **zero 5-clauses**! Each
     predicate is Tseitin-encoded as 3 clauses (`[-t, a], [-t, b], [t, -a, -b]` up to sign flips) PLUS an
     8-clause 4-variable XOR block over `(v0, v1, v2, t)`. Detecting 8-clause 4-XOR blocks directly extracts
     all 72 parity equations for GF(2) Gaussian elimination via Extended-Frege XOR gates + 1-step RUP!
   - `t06_blind_circuit_lift` (`C1` ~2,980-gate arithmetic/miter DAGs): notice that two circuits computing
     the same product/sum with DIFFERENT adder-tree associativity (e.g. sequential vs balanced tree) have
     NON-equivalent internal carry wires, so local Boolean FRAIG/k-cut sweeping cannot merge them! Instead,
     extract half/full-adder linear relations `sum + 2*carry - a - b - c = 0` over `Q` / `F_p` (just like
     algebraic Z-ring miter verification) to cancel all internal carries across arbitrary tree topologies
     and isolate any non-zero fault cone `trig` for backward witness solving!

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
Required entry function(s): `{entry_fn}`
Goal: {goal}

Constraints:
- Pure Python stdlib + `numpy` ONLY. NEVER import `pysat`, `core`, `discovery`, `os`, `sys`, `subprocess`.
- Circuit gates allowed: `("XOR", a, b)`, `("XNOR", a, b)`, `("AND", a, b)`, `("OR", a, b)`,
  `("NAND", a, b)`, `("NOR", a, b)`, `("ANDN", a, b)`, `("NOT", a)`.
  Wire `0 .. n_inputs-1` are the primary inputs; gate `k` (0-indexed) creates wire `n_inputs + k`
  and may ONLY reference wires `< n_inputs + k`.
  NOTE: `XOR` and `NOT` count as **0 nonlinear gates** (`AND`, `OR`, `NAND`, `NOR`, `ANDN` each count as 1 nonlinear gate)!
- For `t04_ef_extension_synthesizer`, `ext_defs` (max `400`) allows `("AND"|"OR"|"XOR", l1, l2)` and
  `("XOR3"|"MAJ3"|"ITE", l1, l2, l3)`, defining fresh variables `nvars + 1, nvars + 2, ...`, and every
  clause in `rup_clauses` (max `2000`) MUST be 1-step Reverse Unit Propagation (RUP) derivable from
  `clauses + ext_clauses + earlier_rup_clauses`!
- For `t05_ptf_interference_clique`, `build_triangle_ptf(n_verts)` returns `(terms, threshold)` where
  `terms` is a list of `(edge_bitmask_int, int_weight)` (`1 <= mask < (1<<n_edges)`) and `threshold` is
  an `int`, verified across ALL graphs via Fast Walsh-Hadamard Transform (`sum w * (-1)^popcount(m & x) > threshold`).
  Score is strictly monotone `-(1.0*R5 + 1.5*R6 + 2.5*R7)` — every character pruned at any N improves score!
- For `t06_blind_circuit_lift`, `decide_blind_circuit(n_inputs, gates, out_wire)` receives an anonymous,
  wire-scrambled circuit (`n_inputs = 32..36`) where SAT witnesses have density `<= 2^-25` (Monte Carlo
  random sampling is 100% blind!). Return a float `p in [0.0, 1.0]` estimating `P(exists x: C(x)==1)`.
- For `t07_amortized_circuit_inversion`, implement BOTH `precompute_circuit(n_inputs, gates, out_wires) -> state`
  (up to ~3.5s per circuit to analyze/decompose `F`) AND `invert_target(state, target_y) -> x_bits`
  (must invert 80 targets in `<= 0.16s` total, i.e. `<= 2ms` per target!).
- Must finish within 28 seconds total runtime. Keep total file size concise (`< 750` lines): actively
  DELETE dead/unused fallback functions from parent code that do not contribute to solved instances so
  your module stays fast, clean, and well within output limits!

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
        cap = 7500 if only_task else 2800
        if len(code) > cap:
            code = code[:cap] + "\n# ... [truncated]"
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


def run_pi_plan(epoch, gen_counter=0, forced_task=None):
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
        timeout=420,
        model=llm.ORCHESTRATOR_MODEL,
        reasoning_effort="low",
    )
    _log_pi({"epoch": epoch, "at_gen": gen_counter, **dec})
    return dec


def run_single_mutation(gen_num, task_name, island, strategy, rng):
    spec = tasks.TASKS[task_name]
    parents = population.sample_parents(task_name, island, rng=rng)
    parent_best = parents[0]["score"] if parents else -1e9
    p_chunks = []
    for idx, p in enumerate(parents):
        p_code = p["code"]
        if idx > 0 and len(parents[0]["code"]) + len(p_code) > 52000:
            p_code = p_code[:18000] + "\n# ... [Parent 2 truncated for prompt compactness]"
        p_chunks.append(
            f"--- Parent {idx + 1} (gen={p.get('gen')} isl={p.get('island')} score={p['score']:.4f} | {p.get('primary_metric')}) ---\n{p_code}"
        )
    parents_txt = "\n\n".join(p_chunks) or spec["seed_code"]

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
            {"role": "system", "content": "You write exact, concise, self-contained mathematical Python programs. JSON only."},
            {"role": "user", "content": prompt},
        ],
        required=("idea", "code"),
        temperature=0.55,
        max_tokens=32768,
        timeout=540,
        model=llm.MODEL,
        reasoning_effort="low",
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
    ap.add_argument("--log-file", type=str, default=None,
                    help="optional custom path for run log (always mirrors to state/discovery_latest.log)")
    args = ap.parse_args()

    if args.board:
        population.ensure_seeded(verbose=False)
        print(population.BOARD_PATH.read_text())
        return

    STATE.mkdir(exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_log = pathlib.Path(args.log_file) if args.log_file else (RUNS_DIR / f"discover_{stamp}.log")
    orig_stdout = sys.stdout
    tee = _TeeLogger(orig_stdout, LATEST_RUN_LOG, archive_log)
    sys.stdout = tee
    try:
        _run_main_loop(args, archive_log)
    finally:
        sys.stdout = orig_stdout
        tee.close()


def _run_main_loop(args, archive_log):
    print(
        f"discover (Phase 2 FunSearch): {llm.BASE}\n"
        f"  PI={llm.ORCHESTRATOR_MODEL}  mutator={llm.MODEL}\n"
        f"  log={LATEST_RUN_LOG} (archive: {archive_log})"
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
        reused = False
        if ep == 1 and not args.task and DISC_LOG_PATH.exists():
            lines = [l.strip() for l in DISC_LOG_PATH.read_text().splitlines() if l.strip()]
            if lines:
                try:
                    cached = json.loads(lines[-1])
                    if cached.get("at_gen", 0) == gen_counter and cached.get("mutations"):
                        dec, reused = cached, True
                        print(f"\n=== Discovery Epoch {ep}/{args.epochs}: Using cached PI plan at gen {gen_counter} ===")
                except Exception:
                    pass
        if not reused:
            print(f"\n=== Discovery Epoch {ep}/{args.epochs}: PI ({llm.ORCHESTRATOR_MODEL}) planning mutations ===")
            try:
                dec = run_pi_plan(ep, gen_counter=gen_counter, forced_task=args.task)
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
            if not reused:
                _write_inbox(status, headline, diagnosis, dec.get("user_report", ""), gen_counter)

        if status == "wrap_up" or not muts:
            break
        if status in ("milestone", "breakthrough") and args.stop_on_milestone and ep > 1:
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
                gen_counter -= 1
                print(f"   mutation skipped due to transient LLM error ({exc}) — continuing...")
                time.sleep(4.0)
                continue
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
    print(f"\nLeaderboard: {population.BOARD_PATH}")
    print(f"Run log:     {LATEST_RUN_LOG}\a")
    print("=" * 72)


if __name__ == "__main__":
    main()
