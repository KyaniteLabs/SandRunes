#!/usr/bin/env python3
"""Read-only Pi / SandRunes session trace harvester (privacy-sanitized JSONL)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterable

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

HOME_PLACEHOLDER, TAILNET_IP_PLACEHOLDER, PRIVATE_IP_PLACEHOLDER = "<HOME>", "<TAILNET_IP>", "<PRIVATE_IP>"
TAILNET_HOST_PLACEHOLDER, TOKEN_PLACEHOLDER = "<TAILNET_HOST>", "<REDACTED_TOKEN>"
MIN_KV_DROP_INPUT, MAX_TRACE_TEXT_CHARS = 4096, 4000
ABORTED_STOP_REASONS = ("aborted", "abort", "cancelled", "canceled", "interrupted")
ERROR_STOP_REASONS, PASS_STOP_REASONS = ("error",), ("stop", "end", "endturn")
TAG_COMPACTION_KV_DROP, TAG_KV_DROP, TAG_BUDGET_EMPTY_STOP, TAG_TOOL_ERROR, TAG_ABORTED = (
    "compaction_kv_drop", "kv_drop", "budget_empty_stop", "tool_error", "aborted",
)
_HOME_RE = re.compile(r"/(?:home|Users)/[^/\s\"'`]+")
_DASH_HOME_RE = re.compile(r"--(?:home|Users)-[^/\s-]+-")
_TOKEN_RE = re.compile(r"Bearer\s+[A-Za-z0-9._\-]+|\bsk-[A-Za-z0-9._\-]{8,}|\bghp_[A-Za-z0-9._\-]{8,}|\bgho_[A-Za-z0-9._\-]{8,}")
_IPV4_RE = re.compile(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b")
_TSNET_RE = re.compile(r"\b[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.ts\.net\b")


def _ipv4_repl(match: re.Match[str]) -> str:
    a, b, c, d = (int(p) for p in match.groups())
    if not all(0 <= v <= 255 for v in (a, b, c, d)):
        return match.group(0)
    if a == 100 and 64 <= b <= 127:
        return TAILNET_IP_PLACEHOLDER
    if a == 10 or (a == 172 and 16 <= b <= 31) or (a == 192 and b == 168):
        return PRIVATE_IP_PLACEHOLDER
    return match.group(0)


def sanitize_text(text: Any) -> Any:
    if not isinstance(text, str):
        return text
    out = _TOKEN_RE.sub(TOKEN_PLACEHOLDER, text)
    out = _DASH_HOME_RE.sub(f"--{HOME_PLACEHOLDER}-", out)
    out = _HOME_RE.sub(HOME_PLACEHOLDER, out)
    return _TSNET_RE.sub(TAILNET_HOST_PLACEHOLDER, _IPV4_RE.sub(_ipv4_repl, out))


def _sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_obj(v) for k, v in obj.items()}
    return [_sanitize_obj(i) for i in obj] if isinstance(obj, list) else obj


def _first(mapping: Any, *keys: str) -> Any:
    if not isinstance(mapping, dict):
        return None
    return next((mapping[k] for k in keys if mapping.get(k) not in (None, "")), None)


def _as_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return int(value) if math.isfinite(float(value)) else 0
    if isinstance(value, str):
        try:
            p = float(value.strip())
            return int(p) if math.isfinite(p) else 0
        except (ValueError, OverflowError):
            return 0
    return 0


def _block_text(block: dict[str, Any]) -> str:
    return next((block[k] for k in ("text", "content", "thinking", "value") if isinstance(block.get(k), str)), "")


def _tool_result_is_error(block: dict[str, Any], message: dict[str, Any]) -> bool:
    if any(src.get(k) for src in (block, message) for k in ("isError", "is_error", "error")):
        return True
    return _block_text(block).strip().lower().startswith(("error:", "error ", "traceback"))


@dataclass
class Turn:
    role: str
    stop_reason: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0
    total_tokens: int = 0
    thinking_chars: int = 0
    text_chars: int = 0
    has_thinking: bool = False
    has_text: bool = False
    tool_calls: list[str] = field(default_factory=list)
    error: str = ""
    text: str = ""
    thinking: str = ""


@dataclass
class SessionSummary:
    session_id: str
    started_at: str
    provider: str
    model: str
    api: str
    turns: int
    tool_calls: int
    tool_errors: int
    compaction_count: int
    empty_stops: int
    kv_drops: int
    aborted_turns: int
    max_total_tokens: int
    total_output_tokens: int
    thinking_chars: int
    text_chars: int
    tool_result_chars: int
    cache_hit_ratio: float
    outcome: str
    failure_tags: list[str]
    source_path: str = ""


def _parse_lines(lines: Iterable[str], fallback_id: str = "") -> tuple[SessionSummary, list[Turn]]:
    session_id = started_at = provider = model = api = ""
    compaction_count = 0
    turns: list[Turn] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(obj, dict):
            continue
        lt = obj.get("type")
        if lt == "session":
            info = obj["session"] if isinstance(obj.get("session"), dict) else obj
            session_id = session_id or str(_first(info, "id", "sessionId", "session_id") or "")
            started_at = started_at or str(_first(info, "timestamp", "startedAt", "started_at", "time") or "")
            provider = provider or str(_first(info, "provider", "providerId") or "")
            model = model or str(_first(info, "model", "modelId") or "")
            api = api or str(_first(info, "api", "apiType") or "")
        elif lt == "model_change":
            model = str(_first(obj, "model", "modelId", "to") or model)
            provider = str(_first(obj, "provider") or provider)
            api = str(_first(obj, "api") or api)
        elif lt == "compaction":
            compaction_count += 1
        elif lt == "message":
            msg = obj["message"] if isinstance(obj.get("message"), dict) else obj
            role = str(_first(msg, "role") or _first(obj, "role") or "").strip()
            if not role:
                continue
            started_at = started_at or str(_first(obj, "timestamp", "time", "startedAt") or "")
            provider = provider or str(_first(msg, "provider") or "")
            model = model or str(_first(msg, "model") or "")
            api = api or str(_first(msg, "api") or "")
            usage = msg["usage"] if isinstance(msg.get("usage"), dict) else (msg["tokens"] if isinstance(msg.get("tokens"), dict) else {})
            blocks = [b for b in msg.get("content", []) if isinstance(b, dict)] if isinstance(msg.get("content"), list) else []
            th_c = tx_c = 0
            has_th = has_tx = res_err = False
            tcs, th_p, tx_p = [], [], []
            for blk in blocks:
                bt = str(blk.get("type") or "").strip()
                body = _block_text(blk)
                if bt == "thinking":
                    has_th, th_c = True, th_c + len(body)
                    th_p.append(body)
                elif bt == "toolCall":
                    tcs.append(str(_first(blk, "name", "toolName", "tool") or ""))
                elif bt == "toolResult":
                    if _tool_result_is_error(blk, msg):
                        res_err = True
                else:
                    if body.strip():
                        has_tx = True
                    tx_c += len(body)
                    tx_p.append(body)
            if role == "toolResult" and not blocks and _tool_result_is_error({}, msg):
                res_err = True
            err = str(_first(msg, "errorMessage", "error", "error_message") or "")
            turns.append(Turn(
                role=role, stop_reason=str(_first(msg, "stopReason", "stop_reason") or "").strip(),
                input_tokens=_as_int(_first(usage, "input", "inputTokens", "prompt")),
                output_tokens=_as_int(_first(usage, "output", "outputTokens", "completion")),
                cache_read=_as_int(_first(usage, "cacheRead", "cache_read", "cache_read_tokens")),
                cache_write=_as_int(_first(usage, "cacheWrite", "cache_write", "cache_write_tokens")),
                total_tokens=_as_int(_first(usage, "totalTokens", "total", "total_tokens")),
                thinking_chars=th_c, text_chars=tx_c, has_thinking=has_th, has_text=has_tx,
                tool_calls=tcs, error=err or ("tool_error" if res_err else ""),
                text="".join(tx_p), thinking="".join(th_p),
            ))
    return _summarize(session_id=session_id or fallback_id, started_at=started_at, provider=provider, model=model, api=api, compaction_count=compaction_count, turns=turns), turns


def _classify_outcome(assistant_turns: list[Turn], turns: list[Turn]) -> str:
    if not assistant_turns:
        return "stalled_in_tool" if any(t.role == "toolResult" for t in turns) else "empty_stop"
    fin = assistant_turns[-1]
    stop = fin.stop_reason.lower()
    if stop in ABORTED_STOP_REASONS:
        return "aborted"
    if stop in ERROR_STOP_REASONS or fin.error:
        return "error"
    if fin.has_text and stop in PASS_STOP_REASONS:
        return "pass"
    if fin.has_thinking and not fin.tool_calls and not fin.has_text:
        return "empty_stop"
    if fin.tool_calls and stop not in PASS_STOP_REASONS:
        return "stalled_in_tool"
    return "aborted" if any(t.stop_reason.lower() in ABORTED_STOP_REASONS for t in assistant_turns) else "empty_stop"


def _summarize(*, session_id: str, started_at: str, provider: str, model: str, api: str, compaction_count: int, turns: list[Turn]) -> SessionSummary:
    at = [t for t in turns if t.role == "assistant"]
    tt = [t for t in turns if t.role == "toolResult"]
    empty_stops = sum(1 for t in at if t.stop_reason == "stop" and t.has_thinking and not t.tool_calls and not t.has_text)
    kv_drops = sum(1 for i, t in enumerate(at) if i >= 1 and t.cache_read == 0 and t.input_tokens >= MIN_KV_DROP_INPUT)
    aborted = sum(1 for t in at if t.stop_reason.lower() in ABORTED_STOP_REASONS)
    tool_errors = sum(1 for t in tt if t.error)
    ratios = [t.cache_read / (t.cache_read + t.input_tokens) for t in at[1:] if (t.cache_read + t.input_tokens) > 0]
    tags: list[str] = []
    if kv_drops > 0:
        tags.append(TAG_COMPACTION_KV_DROP if compaction_count > 0 else TAG_KV_DROP)
    if empty_stops > 0:
        tags.append(TAG_BUDGET_EMPTY_STOP)
    if tool_errors > 0:
        tags.append(TAG_TOOL_ERROR)
    if aborted > 0:
        tags.append(TAG_ABORTED)
    return SessionSummary(
        session_id=session_id, started_at=started_at, provider=provider, model=model, api=api,
        turns=len(at), tool_calls=sum(len(t.tool_calls) for t in at), tool_errors=tool_errors,
        compaction_count=compaction_count, empty_stops=empty_stops, kv_drops=kv_drops, aborted_turns=aborted,
        max_total_tokens=max((t.total_tokens or (t.input_tokens + t.output_tokens) for t in at), default=0),
        total_output_tokens=sum(t.output_tokens for t in at), thinking_chars=sum(t.thinking_chars for t in at),
        text_chars=sum(t.text_chars for t in at), tool_result_chars=sum(len(t.text) for t in tt),
        cache_hit_ratio=round(sum(ratios) / len(ratios), 6) if ratios else 0.0,
        outcome=_classify_outcome(at, turns), failure_tags=tags,
    )


def summarize_file(path: str | os.PathLike[str]) -> tuple[SessionSummary, list[Turn]]:
    fp = Path(path)
    try:
        lines = fp.open("r", encoding="utf-8", errors="replace").readlines()
    except OSError:
        lines = []
    summary, turns = _parse_lines(lines, fallback_id=fp.stem)
    summary.source_path = str(fp)
    return summary, turns


def summarize_text(text: str, fallback_id: str = "") -> SessionSummary:
    return _parse_lines(text.splitlines(), fallback_id=fallback_id)[0]


def collect_session_files(paths: Iterable[str] | None = None, sessions_dir: str | os.PathLike[str] | None = None) -> list[Path]:
    found: dict[str, Path] = {}
    if sessions_dir and (base := Path(sessions_dir)).is_dir():
        for c in sorted(base.rglob("*.jsonl")):
            found.setdefault(str(c.resolve()), c)
    for raw in paths or []:
        if (c := Path(raw)).is_file():
            found.setdefault(str(c.resolve()), c)
    return list(found.values())


def _trace_record(summary: SessionSummary, turns: list[Turn]) -> dict[str, Any]:
    return {
        "session_id": summary.session_id,
        "turns": [
            {
                "index": i, "role": t.role, "stop_reason": t.stop_reason, "input_tokens": t.input_tokens,
                "output_tokens": t.output_tokens, "cache_read": t.cache_read, "cache_write": t.cache_write,
                "thinking_chars": t.thinking_chars, "text_chars": t.text_chars, "tools": list(t.tool_calls),
                "error": t.error, "text": t.text[:MAX_TRACE_TEXT_CHARS],
            }
            for i, t in enumerate(turns)
        ],
    }


def _write_jsonl_atomic(path: str | os.PathLike[str], records: list[dict[str, Any]]) -> None:
    content = "".join(json.dumps(r, ensure_ascii=True, sort_keys=True) + "\n" for r in records)
    _pb.atomic_write_text(Path(path), content)


def harvest(paths: Iterable[str] | None = None, sessions_dir: str | os.PathLike[str] | None = None, model_filter: str | None = None) -> list[dict[str, Any]]:
    needle = model_filter.lower() if model_filter else None
    out = []
    for fp in collect_session_files(paths, sessions_dir):
        summary, _ = summarize_file(fp)
        if not needle or needle in summary.model.lower():
            out.append(_sanitize_obj(asdict(summary)))
    return out


def _is_regression(record: dict[str, Any]) -> bool:
    return bool(record.get("failure_tags")) or record.get("outcome") != "pass"


def _format_human(records: list[dict[str, Any]]) -> str:
    lines = [f"sessions: {len(records)}  regressions: {sum(1 for r in records if _is_regression(r))}"]
    lines.extend(
        f"  {r.get('session_id') or '?'}  model={r.get('model') or '?'}  turns={r.get('turns')}  outcome={r.get('outcome')}  cache_hit={r.get('cache_hit_ratio'):.3f}  tags={','.join(r.get('failure_tags') or []) or '-'}"
        for r in records
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Harvest sanitized regression metrics from Pi session .jsonl traces.")
    ap.add_argument("paths", nargs="*")
    for flag, kw in (
        ("--sessions-dir", {"default": None}), ("--model-filter", {"default": None}), ("--out", {"default": None}),
        ("--include-traces", {"action": "store_true"}), ("--json", {"action": "store_true"}), ("--fail-on-regressions", {"action": "store_true"}),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args(argv)
    needle = args.model_filter.lower() if args.model_filter else None
    records, trace_recs = [], []
    for fp in collect_session_files(args.paths, args.sessions_dir):
        summary, turns = summarize_file(fp)
        if needle and needle not in summary.model.lower():
            continue
        records.append(_sanitize_obj(asdict(summary)))
        if args.include_traces:
            trace_recs.append(_sanitize_obj(_trace_record(summary, turns)))
    if args.out:
        _write_jsonl_atomic(args.out, records + trace_recs)
    print(json.dumps(records, ensure_ascii=True, sort_keys=True, indent=2) if args.json else _format_human(records))
    return 1 if (args.fail_on_regressions and any(_is_regression(r) for r in records)) else 0


if __name__ == "__main__":
    sys.exit(main())
