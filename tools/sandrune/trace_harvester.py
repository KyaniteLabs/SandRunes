#!/usr/bin/env python3
"""
Read-only Pi / SandRunes session trace harvester.

Parses Pi v3 session ``.jsonl`` transcripts into privacy-sanitized, per-session
regression metrics so that agent quality problems (KV-cache drops after
compaction, budget-cutoff empty stops, thinking bloat, tool errors, aborts) are
measured automatically instead of being noticed by hand, and exports structured
JSONL records ready for future evaluation or LoRA data mining.

Design invariants:
  * Pure Python standard library only (no third-party imports).
  * Strictly read-only on every input session file.
  * Every exported string field is scrubbed of private home paths, Tailnet /
    RFC-6598 and RFC-1918 addresses, ``.ts.net`` hostnames and bearer / ``sk-``
    / ``ghp_`` / ``gho_`` tokens before it leaves this module.
  * Malformed or truncated JSONL lines are skipped, never fatal, so a live
    session file can be harvested while it is still being written.
  * ``--out`` exports are written atomically via ``tmp + os.replace``.

Session line ``type`` values handled:
  ``session`` | ``model_change`` | ``thinking_level_change`` | ``compaction`` |
  ``message`` (``message.role`` in ``user | assistant | toolResult``).
"""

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

HOME_PLACEHOLDER = "<HOME>"
TAILNET_IP_PLACEHOLDER = "<TAILNET_IP>"
PRIVATE_IP_PLACEHOLDER = "<PRIVATE_IP>"
TAILNET_HOST_PLACEHOLDER = "<TAILNET_HOST>"
TOKEN_PLACEHOLDER = "<REDACTED_TOKEN>"

MIN_KV_DROP_INPUT = 4096
MAX_TRACE_TEXT_CHARS = 4000

ABORTED_STOP_REASONS = ("aborted", "abort", "cancelled", "canceled", "interrupted")
ERROR_STOP_REASONS = ("error",)
PASS_STOP_REASONS = ("stop", "end", "endturn")

_HOME_RE = re.compile(r"/(?:home|Users)/[^/\s\"'`]+")
# Pi encodes session directory names with dashes for path separators, e.g.
# "--home-alice-.t3-worktrees-proj--" / "--Users-bob-src--", so the leading
# "/home/<user>" is gone and _HOME_RE cannot see it. Scrub the dash-encoded
# form too: "--(?:home|Users)-<user>-" -> "--<HOME>-".
_DASH_HOME_RE = re.compile(r"--(?:home|Users)-[^/\s-]+-")
_TOKEN_RE = re.compile(
    r"Bearer\s+[A-Za-z0-9._\-]+"
    r"|\bsk-[A-Za-z0-9._\-]{8,}"
    r"|\bghp_[A-Za-z0-9._\-]{8,}"
    r"|\bgho_[A-Za-z0-9._\-]{8,}",
)
_IPV4_RE = re.compile(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b")
_TSNET_RE = re.compile(r"\b[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.ts\.net\b")

TAG_COMPACTION_KV_DROP = "compaction_kv_drop"
TAG_KV_DROP = "kv_drop"
TAG_BUDGET_EMPTY_STOP = "budget_empty_stop"
TAG_TOOL_ERROR = "tool_error"
TAG_ABORTED = "aborted"


def _ipv4_repl(match: re.Match[str]) -> str:
    a, b, c, d = (int(part) for part in match.groups())
    if not all(0 <= value <= 255 for value in (a, b, c, d)):
        return match.group(0)
    if a == 100 and 64 <= b <= 127:
        return TAILNET_IP_PLACEHOLDER
    if a == 10:
        return PRIVATE_IP_PLACEHOLDER
    if a == 172 and 16 <= b <= 31:
        return PRIVATE_IP_PLACEHOLDER
    if a == 192 and b == 168:
        return PRIVATE_IP_PLACEHOLDER
    return match.group(0)


def sanitize_text(text: Any) -> Any:
    """Scrub privacy-sensitive substrings from one string value.

    Non-string input is returned unchanged so this can be applied to a whole
    parsed record without a pre-pass.
    """
    if not isinstance(text, str):
        return text
    out = _TOKEN_RE.sub(TOKEN_PLACEHOLDER, text)
    out = _DASH_HOME_RE.sub("--" + HOME_PLACEHOLDER + "-", out)
    out = _HOME_RE.sub(HOME_PLACEHOLDER, out)
    out = _IPV4_RE.sub(_ipv4_repl, out)
    out = _TSNET_RE.sub(TAILNET_HOST_PLACEHOLDER, out)
    return out


def _sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, dict):
        return {key: _sanitize_obj(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_obj(item) for item in obj]
    return obj


def _first(mapping: Any, *keys: str) -> Any:
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        value = mapping.get(key)
        if value not in (None, ""):
            return value
    return None


def _as_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            parsed = float(text)
        except (ValueError, OverflowError):
            return 0
        if not math.isfinite(parsed):
            return 0
        try:
            return int(parsed)
        except (ValueError, OverflowError):
            return 0
    return 0


def _as_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, list):
        return [block for block in content if isinstance(block, dict)]
    return []


def _block_text(block: dict[str, Any]) -> str:
    for key in ("text", "content", "thinking", "value"):
        value = block.get(key)
        if isinstance(value, str):
            return value
    return ""


def _tool_result_is_error(block: dict[str, Any], message: dict[str, Any]) -> bool:
    for source in (block, message):
        if source.get("isError") or source.get("is_error") or source.get("error"):
            return True
    text = _block_text(block).strip().lower()
    return text.startswith(("error:", "error ", "traceback"))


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
    session_id = ""
    started_at = ""
    provider = ""
    model = ""
    api = ""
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

        line_type = obj.get("type")

        if line_type == "session":
            info = obj.get("session") if isinstance(obj.get("session"), dict) else obj
            session_id = session_id or str(_first(info, "id", "sessionId", "session_id") or "")
            started_at = started_at or str(
                _first(info, "timestamp", "startedAt", "started_at", "time") or ""
            )
            provider = provider or str(_first(info, "provider", "providerId") or "")
            model = model or str(_first(info, "model", "modelId") or "")
            api = api or str(_first(info, "api", "apiType") or "")
        elif line_type == "model_change":
            model = str(_first(obj, "model", "modelId", "to") or model)
            provider = str(_first(obj, "provider") or provider)
            api = str(_first(obj, "api") or api)
        elif line_type == "thinking_level_change":
            continue
        elif line_type == "compaction":
            compaction_count += 1
        elif line_type == "message":
            message = obj.get("message") if isinstance(obj.get("message"), dict) else obj
            role = str(_first(message, "role") or _first(obj, "role") or "").strip()
            if not role:
                continue
            if not started_at:
                started_at = str(_first(obj, "timestamp", "time", "startedAt") or "")
            if not provider:
                provider = str(_first(message, "provider") or "")
            if not model:
                model = str(_first(message, "model") or "")
            if not api:
                api = str(_first(message, "api") or "")

            usage = message.get("usage") if isinstance(message.get("usage"), dict) else {}
            if not usage and isinstance(message.get("tokens"), dict):
                usage = message["tokens"]

            blocks = _as_blocks(message.get("content"))
            thinking_chars = 0
            text_chars = 0
            has_thinking = False
            has_text = False
            tool_calls: list[str] = []
            thinking_parts: list[str] = []
            text_parts: list[str] = []
            result_chars = 0
            result_error = False

            for block in blocks:
                block_type = str(block.get("type") or "").strip()
                if block_type == "thinking":
                    has_thinking = True
                    body = _block_text(block)
                    thinking_chars += len(body)
                    thinking_parts.append(body)
                elif block_type == "toolCall":
                    name = str(_first(block, "name", "toolName", "tool") or "")
                    tool_calls.append(name)
                elif block_type == "toolResult":
                    body = _block_text(block)
                    result_chars += len(body)
                    if _tool_result_is_error(block, message):
                        result_error = True
                else:
                    body = _block_text(block)
                    if body.strip():
                        has_text = True
                    text_chars += len(body)
                    text_parts.append(body)

            if role == "toolResult" and not blocks:
                body = _block_text(message)
                result_chars += len(body)
                if _tool_result_is_error({}, message):
                    result_error = True

            stop_reason = str(_first(message, "stopReason", "stop_reason") or "").strip()
            error = str(_first(message, "errorMessage", "error", "error_message") or "")

            turn = Turn(
                role=role,
                stop_reason=stop_reason,
                input_tokens=_as_int(_first(usage, "input", "inputTokens", "prompt")),
                output_tokens=_as_int(_first(usage, "output", "outputTokens", "completion")),
                cache_read=_as_int(_first(usage, "cacheRead", "cache_read", "cache_read_tokens")),
                cache_write=_as_int(_first(usage, "cacheWrite", "cache_write", "cache_write_tokens")),
                total_tokens=_as_int(_first(usage, "totalTokens", "total", "total_tokens")),
                thinking_chars=thinking_chars,
                text_chars=text_chars,
                has_thinking=has_thinking,
                has_text=has_text,
                tool_calls=tool_calls,
                error=error,
                text="".join(text_parts),
                thinking="".join(thinking_parts),
            )
            if result_error:
                turn.tool_calls = list(turn.tool_calls)
                turn.error = turn.error or "tool_error"
            turns.append(turn)

    summary = _summarize(
        session_id=session_id or fallback_id,
        started_at=started_at,
        provider=provider,
        model=model,
        api=api,
        compaction_count=compaction_count,
        turns=turns,
    )
    return summary, turns


def _summarize(
    *,
    session_id: str,
    started_at: str,
    provider: str,
    model: str,
    api: str,
    compaction_count: int,
    turns: list[Turn],
) -> SessionSummary:
    assistant_turns = [turn for turn in turns if turn.role == "assistant"]
    tool_result_turns = [turn for turn in turns if turn.role == "toolResult"]

    tool_calls = sum(len(turn.tool_calls) for turn in assistant_turns)
    tool_errors = sum(1 for turn in tool_result_turns if turn.error)
    tool_result_chars = sum(len(turn.text) for turn in tool_result_turns)

    empty_stops = 0
    kv_drops = 0
    aborted_turns = 0
    for index, turn in enumerate(assistant_turns):
        if (
            turn.stop_reason == "stop"
            and turn.has_thinking
            and not turn.tool_calls
            and not turn.has_text
        ):
            empty_stops += 1
        if index >= 1 and turn.cache_read == 0 and turn.input_tokens >= MIN_KV_DROP_INPUT:
            kv_drops += 1
        if turn.stop_reason.lower() in ABORTED_STOP_REASONS:
            aborted_turns += 1

    max_total_tokens = 0
    total_output_tokens = 0
    thinking_chars = 0
    text_chars = 0
    for turn in assistant_turns:
        total = turn.total_tokens or (turn.input_tokens + turn.output_tokens)
        max_total_tokens = max(max_total_tokens, total)
        total_output_tokens += turn.output_tokens
        thinking_chars += turn.thinking_chars
        text_chars += turn.text_chars

    ratios = []
    for turn in assistant_turns[1:]:
        denom = turn.cache_read + turn.input_tokens
        if denom > 0:
            ratios.append(turn.cache_read / denom)
    cache_hit_ratio = sum(ratios) / len(ratios) if ratios else 0.0

    outcome = _classify_outcome(assistant_turns, turns)

    failure_tags: list[str] = []
    if compaction_count > 0 and kv_drops > 0:
        failure_tags.append(TAG_COMPACTION_KV_DROP)
    elif kv_drops > 0:
        failure_tags.append(TAG_KV_DROP)
    if empty_stops > 0:
        failure_tags.append(TAG_BUDGET_EMPTY_STOP)
    if tool_errors > 0:
        failure_tags.append(TAG_TOOL_ERROR)
    if aborted_turns > 0:
        failure_tags.append(TAG_ABORTED)

    return SessionSummary(
        session_id=session_id,
        started_at=started_at,
        provider=provider,
        model=model,
        api=api,
        turns=len(assistant_turns),
        tool_calls=tool_calls,
        tool_errors=tool_errors,
        compaction_count=compaction_count,
        empty_stops=empty_stops,
        kv_drops=kv_drops,
        aborted_turns=aborted_turns,
        max_total_tokens=max_total_tokens,
        total_output_tokens=total_output_tokens,
        thinking_chars=thinking_chars,
        text_chars=text_chars,
        tool_result_chars=tool_result_chars,
        cache_hit_ratio=round(cache_hit_ratio, 6),
        outcome=outcome,
        failure_tags=failure_tags,
    )


def _classify_outcome(assistant_turns: list[Turn], turns: list[Turn]) -> str:
    if not assistant_turns:
        return "stalled_in_tool" if any(t.role == "toolResult" for t in turns) else "empty_stop"

    final = assistant_turns[-1]
    stop = final.stop_reason.lower()
    if stop in ABORTED_STOP_REASONS:
        return "aborted"
    if stop in ERROR_STOP_REASONS or final.error:
        return "error"
    if final.has_text and stop in PASS_STOP_REASONS:
        return "pass"
    if final.has_thinking and not final.tool_calls and not final.has_text:
        return "empty_stop"
    if final.tool_calls and stop not in PASS_STOP_REASONS:
        return "stalled_in_tool"
    if any(turn.stop_reason.lower() in ABORTED_STOP_REASONS for turn in assistant_turns):
        return "aborted"
    return "empty_stop"


def summarize_file(path: str | os.PathLike[str]) -> tuple[SessionSummary, list[Turn]]:
    """Summarize one session .jsonl file (read-only, resilient to truncation)."""
    file_path = Path(path)
    try:
        with file_path.open("r", encoding="utf-8", errors="replace") as handle:
            lines = handle.readlines()
    except OSError:
        lines = []
    summary, turns = _parse_lines(lines, fallback_id=file_path.stem)
    summary.source_path = str(file_path)
    return summary, turns


def summarize_text(text: str, fallback_id: str = "") -> SessionSummary:
    """Summarize an in-memory session blob (newline-separated JSONL)."""
    summary, _ = _parse_lines(text.splitlines(), fallback_id=fallback_id)
    return summary


def collect_session_files(
    paths: Iterable[str] | None = None,
    sessions_dir: str | os.PathLike[str] | None = None,
) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()
    if sessions_dir:
        base = Path(sessions_dir)
        if base.is_dir():
            for candidate in sorted(base.rglob("*.jsonl")):
                key = str(candidate.resolve())
                if key not in seen:
                    seen.add(key)
                    found.append(candidate)
    for raw in paths or []:
        candidate = Path(raw)
        if candidate.is_file():
            key = str(candidate.resolve())
            if key not in seen:
                seen.add(key)
                found.append(candidate)
    return found


def _trace_record(summary: SessionSummary, turns: list[Turn]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for index, turn in enumerate(turns):
        entries.append(
            {
                "index": index,
                "role": turn.role,
                "stop_reason": turn.stop_reason,
                "input_tokens": turn.input_tokens,
                "output_tokens": turn.output_tokens,
                "cache_read": turn.cache_read,
                "cache_write": turn.cache_write,
                "thinking_chars": turn.thinking_chars,
                "text_chars": turn.text_chars,
                "tools": list(turn.tool_calls),
                "error": turn.error,
                "text": turn.text[:MAX_TRACE_TEXT_CHARS],
            }
        )
    return {"session_id": summary.session_id, "turns": entries}


def _write_jsonl_atomic(path: str | os.PathLike[str], records: list[dict[str, Any]]) -> None:
    target = Path(path)
    if target.parent and str(target.parent) not in ("", "."):
        target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=True, sort_keys=True))
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def harvest(
    paths: Iterable[str] | None = None,
    sessions_dir: str | os.PathLike[str] | None = None,
    model_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Return sanitized per-session summary records for every matching file."""
    records: list[dict[str, Any]] = []
    needle = model_filter.lower() if model_filter else None
    for file_path in collect_session_files(paths, sessions_dir):
        summary, _ = summarize_file(file_path)
        if needle and needle not in summary.model.lower():
            continue
        record = _sanitize_obj(asdict(summary))
        records.append(record)
    return records


def _is_regression(record: dict[str, Any]) -> bool:
    return bool(record.get("failure_tags")) or record.get("outcome") != "pass"


def _format_human(records: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    total = len(records)
    regressions = sum(1 for record in records if _is_regression(record))
    lines.append(f"sessions: {total}  regressions: {regressions}")
    for record in records:
        tags = ",".join(record.get("failure_tags") or []) or "-"
        lines.append(
            f"  {record.get('session_id') or '?'}  model={record.get('model') or '?'}  "
            f"turns={record.get('turns')}  outcome={record.get('outcome')}  "
            f"cache_hit={record.get('cache_hit_ratio'):.3f}  tags={tags}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Harvest sanitized regression metrics from Pi session .jsonl traces.",
    )
    parser.add_argument("paths", nargs="*", help="Explicit Pi session .jsonl files.")
    parser.add_argument(
        "--sessions-dir",
        default=None,
        help="Directory recursively scanned for *.jsonl session files.",
    )
    parser.add_argument(
        "--model-filter",
        default=None,
        help="Only include sessions whose model contains this substring (case-insensitive).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Atomically export sanitized per-session records to this JSONL file.",
    )
    parser.add_argument(
        "--include-traces",
        action="store_true",
        help="Also export sanitized turn-level trajectories to --out.",
    )
    parser.add_argument("--json", action="store_true", help="Print records as JSON to stdout.")
    parser.add_argument(
        "--fail-on-regressions",
        action="store_true",
        help="Exit non-zero when any session has failure tags or a non-pass outcome.",
    )
    args = parser.parse_args(argv)

    files = collect_session_files(args.paths, args.sessions_dir)
    needle = args.model_filter.lower() if args.model_filter else None

    records: list[dict[str, Any]] = []
    trace_records: list[dict[str, Any]] = []
    for file_path in files:
        summary, turns = summarize_file(file_path)
        if needle and needle not in summary.model.lower():
            continue
        records.append(_sanitize_obj(asdict(summary)))
        if args.include_traces:
            trace_records.append(_sanitize_obj(_trace_record(summary, turns)))

    if args.out:
        export: list[dict[str, Any]] = list(records)
        export.extend(trace_records)
        _write_jsonl_atomic(args.out, export)

    if args.json:
        print(json.dumps(records, ensure_ascii=True, sort_keys=True, indent=2))
    else:
        print(_format_human(records))

    if args.fail_on_regressions and any(_is_regression(record) for record in records):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
