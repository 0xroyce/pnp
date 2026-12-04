"""Append-only JSONL record. The digest is what the model actually sees."""
import json
import pathlib
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
STATE = ROOT / "state"
LEDGER = STATE / "ledger.jsonl"


def append(entry):
    STATE.mkdir(exist_ok=True)
    entry = {"ts": round(time.time(), 2), **entry}
    with open(LEDGER, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def load():
    if not LEDGER.exists():
        return []
    out = []
    for line in LEDGER.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _short(obj, limit=700):
    s = json.dumps(obj) if not isinstance(obj, str) else obj
    s = " ".join(s.split())
    return s if len(s) <= limit else s[:limit] + " ..."


def digest(n=30):
    """Compact view: oldest -> newest, so recency dominates attention."""
    rows = load()[-n:]
    if not rows:
        return "(empty — nothing established yet)"
    lines = []
    for e in rows:
        kind = e.get("kind", "?")
        if kind == "result":
            r = e.get("result") or {}
            fact = e.get("text") or ""
            detail = _short(fact, 420) if fact else _short(r.get("summary", r), 240)
            lines.append(
                f"[{kind} c{e.get('cycle')}] {e.get('experiment')} verdict={e.get('verdict')} "
                f"secs={r.get('secs')} :: {detail}"
            )
        else:
            lines.append(f"[{kind}] {_short(e.get('text', e), 400)}")
    return "\n".join(lines)


def tally():
    rows = load()
    return {
        "total": len(rows),
        "results": sum(1 for r in rows if r.get("kind") == "result"),
        "supported": sum(1 for r in rows if r.get("verdict") == "supported"),
        "refuted": sum(1 for r in rows if r.get("verdict") == "refuted"),
        "inconclusive": sum(1 for r in rows if r.get("verdict") == "inconclusive"),
    }
