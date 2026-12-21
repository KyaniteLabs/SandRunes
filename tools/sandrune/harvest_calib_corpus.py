#!/usr/bin/env python3
"""Scrubbed local coding-transcript harvester for custom imatrix & d1-2b LoRA datasets.

Collects assistant/user coding turns from local JSONL session logs (Pi, Codex,
or custom JSONL files), redacts secrets/emails/host IPs/local home paths, and
writes:
  1. Plain-text calibration corpus (`imatrix_corpus.txt`) for `llama-imatrix`
     (Qwen4 / Cascade-3 / Inkling GSQ-RCO calibration), and
  2. Structured `(input -> decision)` JSONL (`d1_routing_samples.jsonl`) for
     fine-tuning a Jetson `d1-2b` task LoRA.

Pure stdlib Python, fail-closed on symlinks, zero network calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

SCHEMA = "sandrune.calib_harvest.v1"

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:sk|pk|ghp|gho|github_pat|AIza|xoxb|xoxp)[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*['\"]?[^\s'\",;]{8,}"), r"\1=[REDACTED]"),
    (re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"), "100.64.0.1"),
    (re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "user@example.invalid"),
    (re.compile(r"/(?:Users|home)/[A-Za-z0-9._\-]+"), "/home/user"),
)


def scrub_text(text: str) -> str:
    out = str(text or "")
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _extract_messages_from_jsonl(path: Path, max_bytes: int = 8 * 1024 * 1024) -> list[dict[str, str]]:
    if path.is_symlink() or not path.is_file():
        return []
    if path.stat().st_size > max_bytes:
        return []
    out: list[dict[str, str]] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        role = str(obj.get("role") or obj.get("type") or "").lower()
        content = obj.get("content") or obj.get("text") or ""
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(str(item.get("text") or item.get("thinking") or ""))
                else:
                    parts.append(str(item))
            content = "\n".join(p for p in parts if p)
        text = scrub_text(str(content)).strip()
        if len(text) >= 24:
            out.append({"role": role or "text", "text": text})
    return out


def classify_d1_action(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("error:", "undefined reference", "syntaxerror", "fatal:")):
        return "fail_compile"
    if any(k in low for k in ("assertionerror", "failed (", "test failed", "fail:")):
        return "fail_test"
    if any(k in low for k in ("timeout", "connection refused", "oom", "no space left")):
        return "fail_infra"
    if any(k in low for k in ("passed", "all checks passed", "ok (")):
        return "pass"
    return "code_edit"


def harvest_corpus(
    input_dirs: list[Path],
    output_dir: Path,
    *,
    max_chunks: int = 2000,
    max_chunk_chars: int = 2048,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[str] = set()
    chunks: list[str] = []
    d1_rows: list[dict[str, Any]] = []
    files_scanned = 0

    for root in input_dirs:
        if not root.exists():
            continue
        candidates = [root] if root.is_file() else sorted(root.rglob("*.jsonl"))
        for fp in candidates:
            if len(chunks) >= max_chunks:
                break
            files_scanned += 1
            for msg in _extract_messages_from_jsonl(fp):
                if len(chunks) >= max_chunks:
                    break
                piece = msg["text"][:max_chunk_chars]
                h = hashlib.sha256(piece.encode("utf-8")).hexdigest()[:16]
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                chunks.append(piece)
                d1_rows.append({
                    "state": {"excerpt": piece[:600], "role": msg["role"]},
                    "action": classify_d1_action(piece),
                })

    imatrix_path = output_dir / "imatrix_corpus.txt"
    d1_path = output_dir / "d1_routing_samples.jsonl"
    imatrix_path.write_text("\n\n<|sandrune_chunk|>\n\n".join(chunks) + ("\n" if chunks else ""), encoding="utf-8")
    d1_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=True, sort_keys=True) for r in d1_rows) + ("\n" if d1_rows else ""),
        encoding="utf-8",
    )
    return {
        "schema": SCHEMA,
        "files_scanned": files_scanned,
        "unique_chunks": len(chunks),
        "imatrix_bytes": imatrix_path.stat().st_size,
        "imatrix_path": str(imatrix_path),
        "d1_samples": len(d1_rows),
        "d1_path": str(d1_path),
        "mutually_exclusive_lora_rule": "Never stack Pi and T3 LoRAs simultaneously; share one imatrix base GGUF.",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Harvest scrubbed coding transcripts for imatrix & d1-2b LoRA")
    ap.add_argument("--in-dir", action="append", required=True, help="Directory or .jsonl file to scan")
    ap.add_argument("--out-dir", required=True, help="Output directory for imatrix_corpus.txt and d1_routing_samples.jsonl")
    ap.add_argument("--max-chunks", type=int, default=2000)
    args = ap.parse_args(argv)
    res = harvest_corpus([Path(p).expanduser() for p in args.in_dir], Path(args.out_dir).expanduser(), max_chunks=args.max_chunks)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
