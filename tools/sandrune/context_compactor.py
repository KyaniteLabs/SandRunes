#!/usr/bin/env python3
"""SV-08 prefix-preserving context compaction for SandRunes.

Compacts OpenAI-style message lists under a character budget while keeping
the KV prefix cache fully intact:

  * The pinned leading ``system`` prefix is never mutated (byte-identical).
  * The last ``keep_recent_turns`` messages are never mutated.
  * Duplicate older ``tool`` results are replaced with a compact dedup
    pointer (SHA-256 of the original content).
  * Oversized older ``tool`` results are truncated to head + tail + marker.
  * If still over budget, oldest middle turns are folded into one summary.

CLI usage:
    python3 -m tools.sandrune.context_compactor --in msgs.json --max-chars 4000 [--json]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys

SCHEMA: str = "sandrune.context_compactor_sv08.v1"


def _char_len(message: dict) -> int:
    content = message.get("content")
    if content is None:
        return 0
    if isinstance(content, str):
        return len(content)
    return len(json.dumps(content, ensure_ascii=False, default=str))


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
    """Compact ``messages`` under ``max_chars``; return ``(compacted, report)``.

    Raises ValueError on invalid input (fail closed).
    """
    if not isinstance(messages, list):
        raise ValueError("messages must be a list of dicts")
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("each message must be a dict")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
        raise ValueError("max_chars must be a positive integer")
    if isinstance(keep_recent_turns, bool) or not isinstance(keep_recent_turns, int) or keep_recent_turns < 0:
        raise ValueError("keep_recent_turns must be a non-negative integer")
    if isinstance(max_tool_chars, bool) or not isinstance(max_tool_chars, int) or max_tool_chars <= 0:
        raise ValueError("max_tool_chars must be a positive integer")

    working = copy.deepcopy(messages)
    before_chars = _total_chars(working)

    # Leading contiguous system messages (for truthful prefix_preserved reporting).
    sys_end = 0
    while sys_end < len(working) and working[sys_end].get("role") == "system":
        sys_end += 1

    # Pinned prefix: leading contiguous system messages (never touched when pinned).
    prefix_end = sys_end if pin_system else 0

    recent_start = max(prefix_end, len(working) - keep_recent_turns)
    middle = list(range(prefix_end, recent_start))

    # 1. Dedup identical older tool results (SHA-256 keyed pointer).
    dedup_count = 0
    seen: dict[str, int] = {}
    for idx in middle:
        msg = working[idx]
        if msg.get("role") != "tool":
            continue
        content = msg.get("content")
        if not isinstance(content, str):
            continue
        digest = hashlib.sha256(content.encode("utf-8", errors="surrogatepass")).hexdigest()
        if digest in seen:
            candidate = (
                f"[dedup sha256:{digest[:12]} earlier_msg={seen[digest]} chars={len(content)}]"
            )
            if len(candidate) < len(content):
                working[idx]["content"] = candidate
                dedup_count += 1
        else:
            seen[digest] = idx

    # 2. Truncate oversized older tool results if still over budget.
    truncated_count = 0
    if _total_chars(working) > max_chars:
        for idx in middle:
            msg = working[idx]
            if msg.get("role") != "tool":
                continue
            content = msg.get("content")
            if not isinstance(content, str) or len(content) <= max_tool_chars:
                continue
            head = max_tool_chars // 2
            tail = max_tool_chars // 2
            marker = f"[truncated {len(content) - max_tool_chars} chars]"
            if tail > 0:
                candidate = content[:head] + marker + content[len(content) - tail:]
            else:
                candidate = content[:head] + marker
            if len(candidate) < len(content):
                working[idx]["content"] = candidate
                truncated_count += 1

    # 3. Fold oldest middle turns into one compact summary if still over budget.
    folded_turns = 0
    if middle and _total_chars(working) > max_chars:
        middle_chars = sum(_char_len(working[idx]) for idx in middle)
        roles = ",".join(sorted({str(working[idx].get("role", "?")) for idx in middle}))
        summary_text = f"[compacted {len(middle)} turns: roles={roles}]"
        if len(summary_text) < middle_chars:
            summary = {"role": "system", "content": summary_text}
            working[prefix_end:recent_start] = [summary]
            folded_turns = len(middle)

    after_chars = _total_chars(working)
    prefix_preserved = working[:sys_end] == messages[:sys_end]

    report = {
        "schema": SCHEMA,
        "before_chars": before_chars,
        "after_chars": after_chars,
        "saved_chars": before_chars - after_chars,
        "within_budget": after_chars <= max_chars,
        "dedup_count": dedup_count,
        "truncated_count": truncated_count,
        "folded_turns": folded_turns,
        "prefix_preserved": bool(prefix_preserved),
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
            content = msg.get("content")
            preview = content if isinstance(content, str) else json.dumps(content, default=str)
            if len(preview) > 120:
                preview = preview[:117] + "..."
            print(f"  [{msg.get('role')}] {preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())