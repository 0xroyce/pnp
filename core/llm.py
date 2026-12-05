"""Thin client for OpenRouter or a local OpenAI-compatible endpoint."""
import json
import os
import pathlib
import re
import ssl
import sys
import time
import urllib.error
import urllib.request

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
LOCAL_BASE = "http://127.0.0.1:8789/v1"
ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_dotenv(path):
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
            v = v[1:-1]
        if k and k not in os.environ:
            os.environ[k] = v


_load_dotenv(ROOT / ".env")

API_KEY = (
    os.environ.get("OPENROUTER_API_KEY")
    or os.environ.get("PNP_LLM_API_KEY")
    or os.environ.get("OPENAI_API_KEY")
    or ""
)
_use_openrouter = (
    os.environ.get("PNP_LLM_PROVIDER", "").lower() == "openrouter"
    or bool(os.environ.get("OPENROUTER_API_KEY"))
    or API_KEY.startswith("sk-or-")
)
BASE = os.environ.get(
    "PNP_LLM_BASE",
    OPENROUTER_BASE if _use_openrouter else LOCAL_BASE,
).rstrip("/")
MODEL = (
    os.environ.get("PNP_LLM_MODEL")
    or os.environ.get("OPENROUTER_MODEL")
    or ("openrouter/auto" if _use_openrouter else "hinoki-offensive")
)
FAST_MODEL = (
    os.environ.get("PNP_LLM_FAST_MODEL")
    or os.environ.get("OPENROUTER_FAST_MODEL")
    or MODEL
)
ORCHESTRATOR_MODEL = (
    os.environ.get("PNP_LLM_ORCHESTRATOR_MODEL")
    or os.environ.get("OPENROUTER_ORCHESTRATOR_MODEL")
    or ("google/gemini-4-carbon" if _use_openrouter else MODEL)
)


def use_openrouter(model=None, fast_model=None, orchestrator_model=None, api_key=None):
    """Switch client configuration to OpenRouter."""
    global BASE, MODEL, FAST_MODEL, ORCHESTRATOR_MODEL, API_KEY
    BASE = OPENROUTER_BASE
    if api_key:
        API_KEY = api_key
    elif not API_KEY:
        API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
    if model:
        MODEL = model
    elif MODEL == "hinoki-offensive":
        MODEL = os.environ.get("OPENROUTER_MODEL") or "openrouter/auto"
    if fast_model:
        FAST_MODEL = fast_model
    elif FAST_MODEL == "hinoki-offensive":
        FAST_MODEL = os.environ.get("OPENROUTER_FAST_MODEL") or MODEL
    if orchestrator_model:
        ORCHESTRATOR_MODEL = orchestrator_model
    elif ORCHESTRATOR_MODEL == "hinoki-offensive":
        ORCHESTRATOR_MODEL = os.environ.get("OPENROUTER_ORCHESTRATOR_MODEL") or "google/gemini-4-carbon"


def _ssl_context():
    """macOS Python.org builds ship an empty OpenSSL cert store; fall back to system CAs."""
    ctx = ssl.create_default_context()
    if not ctx.get_ca_certs():
        for cafile in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt"):
            if os.path.exists(cafile):
                ctx.load_verify_locations(cafile=cafile)
                break
    return ctx


class LLMError(RuntimeError):
    """Raised when the LLM endpoint cannot be reached or returns an HTTP/API error."""


def _read_sse_or_json(resp, deadline, model_label="", idle_timeout=150):
    """Read either a streaming SSE response or a standard JSON response with idle + hard deadlines."""
    ctype = (resp.headers.get("Content-Type") or "") if hasattr(resp, "headers") else ""
    if "text/event-stream" not in ctype:
        data = json.load(resp)
        return data

    t0 = time.monotonic()
    last_tok = t0
    last_log = t0
    is_tty = hasattr(sys.stderr, "isatty") and sys.stderr.isatty()
    log_every = 3.0 if is_tty else 30.0
    printed_progress = False
    content_parts = []
    reasoning_parts = []
    n_content = 0
    n_reason = 0
    finish_reason = None

    try:
        while True:
            now = time.monotonic()
            if now > deadline:
                raise TimeoutError(
                    f"stream exceeded {int(now - t0)}s cap (think={n_reason}ch, out={n_content}ch)"
                )
            if now - last_tok > idle_timeout:
                raise TimeoutError(
                    f"stream stalled with no tokens for {int(now - last_tok)}s "
                    f"(think={n_reason}ch, out={n_content}ch)"
                )
            if model_label and now - last_log >= log_every:
                msg = f"   [{model_label}] {int(now - t0)}s  think={n_reason}ch  out={n_content}ch"
                print(msg + ("   " if is_tty else ""), end="\r" if is_tty else "\n",
                      file=sys.stderr, flush=True)
                printed_progress = True
                last_log = now
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                break
            try:
                chunk = json.loads(payload_str)
            except json.JSONDecodeError:
                continue
            if isinstance(chunk, dict) and chunk.get("error"):
                return {"error": chunk["error"]}
            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or c0.get("message") or {}
            c_txt = delta.get("content")
            if c_txt:
                content_parts.append(c_txt)
                n_content += len(c_txt)
                last_tok = time.monotonic()
            r_txt = delta.get("reasoning_content") or delta.get("reasoning")
            if r_txt:
                reasoning_parts.append(r_txt)
                n_reason += len(r_txt)
                last_tok = time.monotonic()
    finally:
        if printed_progress and is_tty:
            print(" " * 72, end="\r", file=sys.stderr, flush=True)

    return {
        "choices": [{
            "finish_reason": finish_reason,
            "message": {
                "content": "".join(content_parts),
                "reasoning_content": "".join(reasoning_parts),
            },
        }]
    }


def _post_chat(payload, timeout):
    if "openrouter.ai" in BASE and not API_KEY:
        raise LLMError(
            "OPENROUTER_API_KEY is not set; export OPENROUTER_API_KEY='sk-or-...' "
            "or put it in .env"
        )
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "pnp-agent/1.0",
    }
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    if "openrouter.ai" in BASE:
        headers["X-Title"] = "pnp"
    body = json.dumps(payload).encode()
    ctx = _ssl_context() if BASE.startswith("https://") else None
    model_label = payload.get("model", "")

    for attempt in range(4):
        req = urllib.request.Request(BASE + "/chat/completions", data=body, headers=headers)
        deadline = time.monotonic() + timeout
        try:
            with urllib.request.urlopen(req, timeout=min(timeout, 90), context=ctx) as r:
                data = _read_sse_or_json(r, deadline, model_label=model_label)
            if isinstance(data, dict) and data.get("error"):
                err = data["error"]
                msg = err.get("message", err) if isinstance(err, dict) else err
                raise LLMError(f"API error from {BASE}: {msg}")
            return data
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            if exc.code == 400 and ("reasoning" in payload or "provider" in payload):
                payload = {k: v for k, v in payload.items() if k not in ("reasoning", "provider")}
                body = json.dumps(payload).encode()
                continue
            if exc.code in (429, 502, 503, 504) and attempt < 3:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise LLMError(f"HTTP {exc.code} from {BASE}: {detail or exc.reason}") from exc
        except TimeoutError as exc:
            if attempt < 3:
                print(f"   [{model_label}] {exc} — retrying ({attempt + 2}/4)...",
                      file=sys.stderr, flush=True)
                time.sleep(3.0 * (attempt + 1))
                continue
            raise LLMError(f"timed out waiting for {model_label} at {BASE} ({exc})") from exc
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            if attempt < 3:
                print(f"   [{model_label}] connection/socket retry ({exc}) — retrying ({attempt + 2}/4)...",
                      file=sys.stderr, flush=True)
                time.sleep(3.0 * (attempt + 1))
                continue
            hint = (
                "check your network / OPENROUTER_API_KEY"
                if "openrouter.ai" in BASE
                else "start the local server, set OPENROUTER_API_KEY, or set PNP_LLM_BASE"
            )
            raise LLMError(f"cannot reach LLM endpoint at {BASE} ({reason}); {hint}") from exc


def _chat_raw(messages, temperature=0.3, max_tokens=2048, timeout=300, retries=2,
              model=None, reasoning_effort=None, reasoning_max_tokens=None):
    target_model = model or MODEL
    if target_model.lower().startswith("anthropic/"):
        raise LLMError(f"Anthropic models are disabled ({target_model}); pick a non-Anthropic model")
    cur_tokens = max_tokens
    reason_max = reasoning_max_tokens or os.environ.get("PNP_REASONING_MAX_TOKENS")
    reason_eff = reasoning_effort or os.environ.get("PNP_REASONING_EFFORT", "medium")
    for _ in range(retries):
        payload = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": cur_tokens,
        }
        if "openrouter.ai" in BASE:
            payload["stream"] = True
            payload["provider"] = {"ignore": ["Anthropic"]}
            if reason_max:
                cap = int(reason_max)
                if cap > 0:
                    payload["reasoning"] = {"max_tokens": min(cap, max(512, cur_tokens // 2))}
            elif reason_eff:
                payload["reasoning"] = {"effort": reason_eff}
        data = _post_chat(payload, timeout=timeout)
        choices = data.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        msg = choice.get("message") or {}
        content = msg.get("content")
        finish_reason = choice.get("finish_reason")
        if content and content.strip():
            return content, finish_reason
        # Reasoning models spend max_tokens on reasoning before emitting content;
        # never return raw chain-of-thought as the answer — double token budget.
        if finish_reason == "length" or msg.get("reasoning_content") or msg.get("reasoning"):
            cur_tokens = min(cur_tokens * 2, 65536)
            continue
    raise ValueError(
        f"LLM returned empty content after {retries} attempts (max_tokens={cur_tokens})"
    )


def chat(messages, temperature=0.3, max_tokens=2048, timeout=300, retries=2,
         model=None, reasoning_effort=None, reasoning_max_tokens=None):
    content, _ = _chat_raw(
        messages, temperature=temperature, max_tokens=max_tokens,
        timeout=timeout, retries=retries, model=model,
        reasoning_effort=reasoning_effort,
        reasoning_max_tokens=reasoning_max_tokens,
    )
    return content


def _repair(blk):
    """Repair bare keys and single-quoted strings outside double-quoted JSON strings."""
    # Convert single-quoted strings/keys to double-quoted only outside "..." spans.
    segs = []
    i, n = 0, len(blk)
    while i < n:
        c = blk[i]
        if c == '"':
            j = i + 1
            while j < n:
                if blk[j] == "\\":
                    j += 2
                    continue
                if blk[j] == '"':
                    j += 1
                    break
                j += 1
            segs.append(("str", blk[i:j]))
            i = j
        elif c == "'":
            j = i + 1
            buf = []
            while j < n:
                if blk[j] == "\\" and j + 1 < n:
                    if blk[j + 1] == "'":
                        buf.append("'")
                    else:
                        buf.append(blk[j:j + 2])
                    j += 2
                    continue
                if blk[j] == "'":
                    j += 1
                    break
                if blk[j] == '"':
                    buf.append('\\"')
                else:
                    buf.append(blk[j])
                j += 1
            segs.append(("str", '"' + "".join(buf) + '"'))
            i = j
        else:
            j = i
            while j < n and blk[j] not in ('"', "'"):
                j += 1
            raw = re.sub(r'([{,]\s*)([A-Za-z_$][\w$]*)(\s*:)', r'\1"\2"\3', blk[i:j])
            segs.append(("raw", raw))
            i = j
    return "".join(val for _, val in segs)


def _escape_ctrl(s):
    """Literal newlines/tabs inside JSON strings are invalid; fix them."""
    out, in_str, esc = [], False, False
    for c in s:
        if in_str:
            if esc:
                out.append(c)
                esc = False
            elif c == "\\":
                out.append(c)
                esc = True
            elif c == '"':
                out.append(c)
                in_str = False
            elif c == "\n":
                out.append("\\n")
            elif c == "\r":
                out.append("\\r")
            elif c == "\t":
                out.append("\\t")
            else:
                out.append(c)
        else:
            out.append(c)
            if c == '"':
                in_str = True
    return "".join(out)


def _variants(blk):
    yield blk
    yield _escape_ctrl(blk)
    r = _repair(blk)
    yield r
    yield _escape_ctrl(r)


def _first_json_block(text, required=()):
    """Every balanced {...} span is a candidate; the longest valid parse wins.

    Longest, because a model writing Python inside a JSON string can produce a
    valid inner object while the outer one is malformed — the outer is the one
    we want. Candidates satisfying `required` take priority over partial inner dicts.
    """
    best = None
    for start, ch in enumerate(text):
        if ch != "{":
            continue
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    blk = text[start:i + 1]
                    for cand in _variants(blk):
                        try:
                            obj = json.loads(cand)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(obj, dict):
                            continue
                        has_req = all(k in obj for k in required)
                        rank = (has_req, len(blk))
                        if best is None or rank > best[0]:
                            best = (rank, obj)
                        break
                    break
    if best is None:
        raise ValueError("no parseable JSON object in:\n" + text[:600])
    return best[1]


def chat_json(messages, required=(), **kw):
    """Parse a JSON object out of a reply, retrying cleanly on prose or length truncation."""
    text, finish_reason = _chat_raw(messages, **kw)
    try:
        obj = _first_json_block(text, required=required)
        if all(k in obj for k in required):
            return obj
    except (ValueError, json.JSONDecodeError):
        pass

    base_max = kw.get("max_tokens", 4096)
    if finish_reason == "length":
        retry_tokens = min(max(base_max * 2, 32768), 65536)
        nudge = messages + [
            {"role": "assistant", "content": text[:1500] + "\n... [truncated]"},
            {"role": "user", "content":
                "Your previous JSON reply hit the token limit and was truncated before closing. "
                "Output ONLY the complete JSON object now (keep any Python code concise, under ~350 lines), "
                "double-quoted keys, no prose, no fences."},
        ]
    else:
        retry_tokens = min(max(base_max + 4096, 8192), 65536)
        nudge = messages + [
            {"role": "assistant", "content": text[:3000]},
            {"role": "user", "content":
                "Output ONLY the JSON object now, on one line, double-quoted keys. "
                "No prose, no fences, no explanation."},
        ]

    text2, finish_reason2 = _chat_raw(
        nudge, temperature=0.0,
        max_tokens=retry_tokens,
        timeout=kw.get("timeout", 300),
        model=kw.get("model"),
        reasoning_effort=kw.get("reasoning_effort"),
        reasoning_max_tokens=kw.get("reasoning_max_tokens"),
    )
    try:
        obj = _first_json_block(text2, required=required)
    except (ValueError, json.JSONDecodeError) as exc:
        if finish_reason2 == "length":
            raise ValueError(
                f"truncated JSON reply (finish_reason=length, len={len(text2)}ch, max_tokens={retry_tokens}): "
                + text2[:200]
            ) from exc
        raise
    missing = [k for k in required if k not in obj]
    if missing:
        if finish_reason2 == "length":
            raise ValueError(
                f"truncated JSON reply (finish_reason=length, len={len(text2)}ch, max_tokens={retry_tokens}): "
                + text2[:200]
            )
        raise ValueError(f"reply missing {missing}: {text2[:400]}")
    return obj
