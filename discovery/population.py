"""FunSearch-style multi-island evolutionary population & leaderboard store."""
import json
import pathlib
import random
import time

from discovery import tasks

ROOT = pathlib.Path(__file__).resolve().parent.parent
STATE = ROOT / "state"
POP_PATH = STATE / "discovery_pop.jsonl"
BOARD_PATH = STATE / "discovery_board.md"
CHAMP_DIR = ROOT / "discovery" / "champions"

NUM_ISLANDS = 3


def load_all():
    if not POP_PATH.exists():
        return []
    rows = []
    for line in POP_PATH.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def append_entry(entry):
    STATE.mkdir(exist_ok=True)
    row = {"ts": round(time.time(), 2), **entry}
    with open(POP_PATH, "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def best_by_task(rows=None):
    rows = rows if rows is not None else load_all()
    best = {}
    for r in rows:
        if not r.get("valid"):
            continue
        t = r.get("task")
        if t not in best or r["score"] > best[t]["score"]:
            best[t] = r
    return best


def baseline_by_task(rows=None):
    rows = rows if rows is not None else load_all()
    base = {}
    for r in rows:
        if r.get("valid") and r.get("origin") == "seed" and r.get("task") not in base:
            base[r["task"]] = r
    return base


def sample_parents(task_name, island_id, rng=None):
    """Return `[global_champion, island_or_cross_island_partner]` for crossover.
    Guarantees the mutator never loses working sub-engines from the global champion,
    while preserving multi-island diversity via the second parent.
    """
    rng = rng or random.Random()
    all_rows = [r for r in load_all() if r.get("valid") and r.get("task") == task_name]
    if not all_rows:
        return []

    def dedup_sort(seq):
        uniq = {}
        for r in seq:
            key = (r["score"], hash(r.get("code", "")))
            if key not in uniq:
                uniq[key] = r
        return sorted(uniq.values(), key=lambda r: r["score"], reverse=True)

    global_ranked = dedup_sort(all_rows)
    champ = global_ranked[0]
    champ_key = (champ["score"], hash(champ.get("code", "")))

    if len(global_ranked) == 1:
        return [champ]

    # Symmetric cross-island crossover:
    # - If `champ` lives on a DIFFERENT island than `island_id`, pair `[champ, best_on_island_id]`.
    # - If `champ` ALREADY lives on `island_id`, pair `[champ, best_on_other_islands]`!
    if champ.get("island", 0) != island_id:
        primary_pool = [
            r for r in global_ranked[1:]
            if r.get("island", 0) == island_id and r.get("origin") != "seed"
        ]
    else:
        primary_pool = [
            r for r in global_ranked[1:]
            if r.get("island", 0) != island_id and r.get("origin") != "seed"
        ]

    if primary_pool:
        top_k = primary_pool[: min(3, len(primary_pool))]
        partner = top_k[0] if rng.random() < 0.75 else rng.choice(top_k)
        return [champ, partner]

    global_non_seed = [r for r in global_ranked[1:] if r.get("origin") != "seed"]
    if global_non_seed:
        return [champ, global_non_seed[0]]

    return [champ, global_ranked[1]]


def save_champion(task_name, record):
    CHAMP_DIR.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Champion for {task_name}\n"
        f"# Score: {record.get('score')}  |  {record.get('primary_metric')}\n"
        f"# Origin: gen={record.get('gen')} island={record.get('island')} ({record.get('idea', 'seed')})\n\n"
    )
    (CHAMP_DIR / f"{task_name}_best.py").write_text(header + record["code"].lstrip())


def rebuild_board():
    rows = load_all()
    best = best_by_task(rows)
    base = baseline_by_task(rows)
    valid_cnt = sum(1 for r in rows if r.get("valid"))
    lines = [
        "# Phase 2 Discovery Leaderboard (FunSearch / Exact Circuit & Identity Synthesis)",
        "",
        f"Total candidates evaluated: **{len(rows)}** (valid: **{valid_cnt}**)",
        "",
        "| Task | Baseline Score | Current Champion | Best Metric | Gain vs Seed | Evals |",
        "|---|---|---|---|---|---|",
    ]
    for tname, spec in tasks.TASKS.items():
        b0 = base.get(tname)
        bm = best.get(tname)
        t_evals = sum(1 for r in rows if r.get("task") == tname)
        if bm and b0:
            gain = bm["score"] - b0["score"]
            lines.append(
                f"| `{tname}` | `{b0['score']:.4f}` | **`{bm['score']:.4f}`** | "
                f"{bm.get('primary_metric', '')} | `{gain:+.4f}` | {t_evals} |"
            )
        else:
            lines.append(f"| `{tname}` | — | — | (unseeded) | — | {t_evals} |")

    lines.append("\n## Recent Discoveries & Improvements\n")
    recent_imps = [r for r in rows if r.get("is_new_best")][-12:]
    if not recent_imps:
        lines.append("- *(Only seed baselines registered so far — run `python3 discover.py` to evolve!)*")
    else:
        for r in recent_imps:
            lines.append(
                f"- **[gen {r.get('gen')} | `{r.get('task')}` | island {r.get('island')}]** "
                f"score **`{r.get('score'):.4f}`** ({r.get('primary_metric')}) — {r.get('idea', '')}"
            )

    STATE.mkdir(exist_ok=True)
    BOARD_PATH.write_text("\n".join(lines) + "\n")
    return BOARD_PATH


def ensure_seeded(verbose=True):
    rows = load_all()
    seeded_tasks = {r.get("task") for r in rows if r.get("valid")}
    added = 0
    for tname, spec in tasks.TASKS.items():
        if tname in seeded_tasks:
            continue
        res = tasks.evaluate_in_subprocess(tname, spec["seed_code"], timeout_s=35.0)
        if not res.get("valid"):
            raise RuntimeError(f"Seed baseline for {tname} failed verification: {res}")
        for isl in range(NUM_ISLANDS):
            rec = append_entry({
                "gen": 0,
                "task": tname,
                "island": isl,
                "origin": "seed",
                "idea": "naive baseline constructor",
                "valid": True,
                "is_new_best": (isl == 0),
                "score": res["score"],
                "primary_metric": res["primary_metric"],
                "details": res.get("details"),
                "secs": res.get("secs"),
                "code": spec["seed_code"],
            })
            if isl == 0:
                save_champion(tname, rec)
                if verbose:
                    print(f"  [seed] {tname}: score={res['score']:.4f} ({res['primary_metric']}) in {res.get('secs')}s")
        added += 1
    rebuild_board()
    return added


def recent_history_digest(limit=20):
    rows = load_all()[-limit:]
    if not rows:
        return "(empty)"
    out = []
    for r in rows:
        if r.get("origin") == "seed" and r.get("island", 0) != 0:
            continue
        if r.get("valid"):
            tag = "★NEW_BEST" if r.get("is_new_best") else "valid"
            out.append(
                f"[g{r.get('gen')} {r.get('task')} isl={r.get('island')} {tag}] "
                f"score={r.get('score'):.4f} ({r.get('primary_metric')}) :: {r.get('idea', '')[:120]}"
            )
        else:
            out.append(
                f"[g{r.get('gen')} {r.get('task')} isl={r.get('island')} INVALID] "
                f"err={str(r.get('error', ''))[:140]} :: {r.get('idea', '')[:90]}"
            )
    return "\n".join(out)
