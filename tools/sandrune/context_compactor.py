#!/usr/bin/env python3
"""SV-08 prefix-preserving context compaction for SandRunes."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys

from pathlib import Path
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA: str = "sandrune.context_compactor_sv08.v1"


def _char_len(message: dict) -> int:
    content = message.get("content")
    if content is None:
        return 0
    return len(content) if isinstance(content, str) else len(json.dumps(content, ensure_ascii=False, default=str))


def _total_chars(messages: list[dict]) -> int:
    return sum(_char_len(m) for m in messages)


def compact_messages(
    messages,
    *,
    max_chars: int,
    keep_recent_turns: int = 4,
    max_tool_chars: int = 800,
    pin_system: bool = True,
):
    """Compact ``messages`` under ``max_chars``; return ``(compacted, report)``."""
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError("messages must be a list of dicts")
    _pb.require_int(max_chars, "max_chars", min_value=1)
    _pb.require_int(keep_recent_turns, "keep_recent_turns", min_value=0)
    _pb.require_int(max_tool_chars, "max_tool_chars", min_value=1)

    working = copy.deepcopy(messages)
    before_chars = _total_chars(working)
    sys_end = 0
    while sys_end < len(working) and working[sys_end].get("role") == "system":
        sys_end += 1
    prefix_end = sys_end if pin_system else 0
    recent_start = max(prefix_end, len(working) - keep_recent_turns)
    middle = list(range(prefix_end, recent_start))

    dedup_count = 0
    seen: dict[str, int] = {}
    for idx in middle:
        content = working[idx].get("content")
        if working[idx].get("role") != "tool" or not isinstance(content, str):
            continue
        digest = hashlib.sha256(content.encode("utf-8", errors="surrogatepass")).hexdigest()
        if digest in seen:
            cand = f"[dedup sha256:{digest[:12]} earlier_msg={seen[digest]} chars={len(content)}]"
            if len(cand) < len(content):
                working[idx]["content"] = cand
                dedup_count += 1
        else:
            seen[digest] = idx

    truncated_count = 0
    if _total_chars(working) > max_chars:
        half = max_tool_chars // 2
        for idx in middle:
            content = working[idx].get("content")
            if working[idx].get("role") != "tool" or not isinstance(content, str) or len(content) <= max_tool_chars:
                continue
            marker = f"[truncated {len(content) - max_tool_chars} chars]"
            cand = (content[:half] + marker + content[len(content) - half:]) if half > 0 else (content[:half] + marker)
            if len(cand) < len(content):
                working[idx]["content"] = cand
                truncated_count += 1

    folded_turns = 0
    if middle and _total_chars(working) > max_chars:
        mid_chars = sum(_char_len(working[i]) for i in middle)
        roles = ",".join(sorted({str(working[i].get("role", "?")) for i in middle}))
        summary = f"[compacted {len(middle)} turns: roles={roles}]"
        if len(summary) < mid_chars:
            working[prefix_end:recent_start] = [{"role": "system", "content": summary}]
            folded_turns = len(middle)

    after_chars = _total_chars(working)
    report = {
        "schema": SCHEMA,
        "before_chars": before_chars,
        "after_chars": after_chars,
        "saved_chars": before_chars - after_chars,
        "within_budget": after_chars <= max_chars,
        "dedup_count": dedup_count,
        "truncated_count": truncated_count,
        "folded_turns": folded_turns,
        "prefix_preserved": bool(working[:sys_end] == messages[:sys_end]),
    }
    return working, report


def _main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in", dest="in_path", required=True, help="Path to a JSON file with a message list")
    parser.add_argument("--max-chars", type=int, required=True, help="Maximum total content characters")
    parser.add_argument("--keep-recent-turns", type=int, default=4)
    parser.add_argument("--max-tool-chars", type=int, default=800)
    parser.add_argument("--no-pin-system", action="store_true")
    parser.add_argument("--json", action="store_true", help="Print the report as JSON on stdout")
    args = parser.parse_args(argv)
    try:
        with open(args.in_path, "r", encoding="utf-8") as fh:
            messages = json.load(fh)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"error: cannot load {args.in_path}: {exc}", file=sys.stderr)
        return 2
    try:
        compacted, report = compact_messages(
            messages,
            max_chars=args.max_chars,
            keep_recent_turns=args.keep_recent_turns,
            max_tool_chars=args.max_tool_chars,
            pin_system=not args.no_pin_system,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"report": report, "messages": compacted}, sort_keys=True))
    else:
        print(
            f"schema={report['schema']} before={report['before_chars']} "
            f"after={report['after_chars']} saved={report['saved_chars']} "
            f"dedup={report['dedup_count']} truncated={report['truncated_count']} "
            f"folded={report['folded_turns']} prefix_preserved={report['prefix_preserved']}"
        )
        for msg in compacted:
            c = msg.get("content")
            p = c if isinstance(c, str) else json.dumps(c, default=str)
            print(f"  [{msg.get('role')}] {p[:117] + '...' if len(p) > 120 else p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
