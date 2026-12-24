#!/usr/bin/env python3
"""
SP-05: Persistent Corpus N-Gram Cache Builder, Updater, Query Engine, and
llama-lookup Flag Emitter for SandRunes.

Builds a bounded deterministic n-gram frequency table (orders 1..4 matching
common/ngram-cache.h LLAMA_NGRAM_MIN..LLAMA_NGRAM_MAX) from text/code files,
accepted completions, or raw token ID sequences. Persists crash-atomically in
two formats:
  1. JSON corpus table (sandrune.corpus_ngram.v1) for incremental updates & queries.
  2. Binary llama-lookup static cache format matching common_ngram_cache_load()
     in common/ngram-cache.cpp:
       repeated records of (int32[4] ngram padded with -1, int32 ntokens,
                            ntokens * (int32 token, int32 count)).

Pure Python 3 standard library -- zero third-party dependencies.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import os
from pathlib import Path
import re
import stat
import struct
import sys
from typing import Any, Callable, Iterable, Sequence

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import sandrune_common  # noqa: E402

SCHEMA_VERSION = "sandrune.corpus_ngram.v1"
LLAMA_NGRAM_MIN = 1
LLAMA_NGRAM_MAX = 4
LLAMA_TOKEN_NULL = -1
DEFAULT_MAX_ENTRIES = 65536
DEFAULT_MAX_NEXT_PER_KEY = 16
DEFAULT_MAX_FILE_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_VOCAB = 131072
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")
_MAX_INT32 = 2_147_483_647


def _reject_control_chars(value: str, label: str = "path") -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{label} contains invalid control characters")
    return value


def _check_no_symlink(path: Path, label: str = "path") -> Path:
    abs_path = path.absolute()
    if abs_path.is_symlink():
        raise ValueError(f"refusing symlink for {label}: {abs_path.name}")
    return abs_path


def _read_text_bounded(path: Path, max_bytes: int = DEFAULT_MAX_FILE_BYTES) -> str:
    abs_path = _check_no_symlink(path, label="input file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(abs_path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"input must be a regular file: {abs_path.name}")
        if st.st_size > max_bytes:
            raise ValueError(f"input exceeds max size ({max_bytes} bytes): {abs_path.name}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > max_bytes:
        raise ValueError(f"input exceeds max size ({max_bytes} bytes): {abs_path.name}")
    return raw.decode("utf-8", errors="replace")


def default_tokenize_text(text: str) -> list[str]:
    """Deterministic lexical tokenizer for code and prose."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return _TOKEN_RE.findall(text)


def _validate_int_range(value: Any, label: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    if value < low or value > high:
        raise ValueError(f"{label} must be in [{low}, {high}]")
    return value


def _encode_llama_ngram_key(key: tuple[int, ...]) -> bytes:
    if not (LLAMA_NGRAM_MIN <= len(key) <= LLAMA_NGRAM_MAX):
        raise ValueError(f"ngram key length must be in [{LLAMA_NGRAM_MIN}, {LLAMA_NGRAM_MAX}]")
    padded = [LLAMA_TOKEN_NULL] * LLAMA_NGRAM_MAX
    for i, tok in enumerate(key):
        if tok < 0 or tok > _MAX_INT32:
            raise ValueError(f"token id out of int32 non-negative range: {tok}")
        padded[i] = tok
    return struct.pack("<4i", *padded)


class CorpusNgramCache:
    """Bounded deterministic n-gram frequency table compatible with llama-lookup."""

    def __init__(
        self,
        *,
        ngram_max: int = LLAMA_NGRAM_MAX,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_next_per_key: int = DEFAULT_MAX_NEXT_PER_KEY,
        max_vocab: int = DEFAULT_MAX_VOCAB,
    ) -> None:
        self.ngram_max = _validate_int_range(ngram_max, "ngram_max", LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX)
        self.max_entries = _validate_int_range(max_entries, "max_entries", 1, 2_000_000)
        self.max_next_per_key = _validate_int_range(max_next_per_key, "max_next_per_key", 1, 256)
        self.max_vocab = _validate_int_range(max_vocab, "max_vocab", 1, 2_000_000)
        self._table: dict[tuple[int, ...], dict[int, int]] = {}
        self._token_to_id: dict[str, int] = {}
        self._id_to_token: list[str] = []
        self._sources_ingested = 0
        self._tokens_ingested = 0

    def _intern(self, tok_str: str) -> int | None:
        existing = self._token_to_id.get(tok_str)
        if existing is not None:
            return existing
        if len(self._id_to_token) >= self.max_vocab:
            return None
        tid = len(self._id_to_token)
        self._token_to_id[tok_str] = tid
        self._id_to_token.append(tok_str)
        return tid

    def encode_text(self, text: str, *, allow_new: bool = True) -> list[int]:
        """Map text to deterministic integer token IDs."""
        ids: list[int] = []
        for piece in default_tokenize_text(text):
            if allow_new:
                tid = self._intern(piece)
            else:
                tid = self._token_to_id.get(piece)
            if tid is not None:
                ids.append(tid)
        return ids

    def decode_token(self, token_id: int) -> str | None:
        if 0 <= token_id < len(self._id_to_token):
            return self._id_to_token[token_id]
        return None

    def _prune_next(self, counts: dict[int, int]) -> dict[int, int]:
        if len(counts) <= self.max_next_per_key:
            return counts
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        return dict(ranked[: self.max_next_per_key])

    def _prune_table(self) -> None:
        if len(self._table) <= self.max_entries:
            return
        ranked = sorted(
            self._table.items(),
            key=lambda item: (-sum(item[1].values()), -len(item[0]), item[0]),
        )
        self._table = dict(ranked[: self.max_entries])

    def update_from_token_ids(self, token_ids: Sequence[int]) -> int:
        """Ingest one sequence of non-negative int32 token IDs. Returns transitions added."""
        clean: list[int] = []
        for raw in token_ids:
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ValueError("token_ids must contain only integers")
            if raw < 0 or raw > _MAX_INT32:
                raise ValueError(f"token id out of range: {raw}")
            clean.append(raw)
        if len(clean) < 2:
            return 0
        added = 0
        n_tok = len(clean)
        # Store context prefix of length 1..ngram_max mapped to the following token.
        # Buckets touched this call that may exceed max_next_per_key are re-checked at the
        # end, so the trailing prune pass costs O(dirty) per sequence instead of a full
        # O(len(table)) scan; untouched buckets are already bounded by the previous pass.
        dirty: set[tuple[int, ...]] = set()
        for pos in range(1, n_tok):
            nxt = clean[pos]
            max_order = min(self.ngram_max, pos)
            for order in range(LLAMA_NGRAM_MIN, max_order + 1):
                key = tuple(clean[pos - order : pos])
                bucket = self._table.get(key)
                if bucket is None:
                    bucket = {}
                    self._table[key] = bucket
                bucket[nxt] = min(_MAX_INT32, bucket.get(nxt, 0) + 1)
                if len(bucket) > self.max_next_per_key * 2:
                    self._table[key] = self._prune_next(bucket)
                elif len(bucket) > self.max_next_per_key:
                    dirty.add(key)
                added += 1
        for key in dirty:
            bucket = self._table.get(key)
            if bucket is not None and len(bucket) > self.max_next_per_key:
                self._table[key] = self._prune_next(bucket)
        self._prune_table()
        self._sources_ingested += 1
        self._tokens_ingested += n_tok
        return added

    def update_from_texts(
        self,
        texts: Iterable[str],
        *,
        tokenize_fn: Callable[[str], Sequence[int]] | None = None,
    ) -> dict[str, int]:
        """Ingest text snippets or accepted completions incrementally."""
        items = 0
        transitions = 0
        for text in texts:
            if not isinstance(text, str):
                raise ValueError("texts must yield strings")
            if not text:
                continue
            ids = list(tokenize_fn(text)) if tokenize_fn is not None else self.encode_text(text, allow_new=True)
            transitions += self.update_from_token_ids(ids)
            items += 1
        return {"items": items, "transitions": transitions, "entries": len(self._table)}

    def update_from_files(
        self,
        paths: Iterable[str | Path],
        *,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        tokenize_fn: Callable[[str], Sequence[int]] | None = None,
    ) -> dict[str, int]:
        """Read bounded regular files (refusing symlinks) and ingest into the cache."""
        files_ok = 0
        transitions = 0
        for p in paths:
            path = Path(p)
            text = _read_text_bounded(path, max_bytes=max_file_bytes)
            ids = list(tokenize_fn(text)) if tokenize_fn is not None else self.encode_text(text, allow_new=True)
            transitions += self.update_from_token_ids(ids)
            files_ok += 1
        return {"files": files_ok, "transitions": transitions, "entries": len(self._table)}

    def query_ids(self, context_ids: Sequence[int], *, top_k: int = 5) -> list[dict[str, Any]]:
        """Query top-k next-token predictions using longest matching n-gram suffix."""
        k = _validate_int_range(top_k, "top_k", 1, 256)
        ctx = [int(t) for t in context_ids if not isinstance(t, bool) and isinstance(t, int) and t >= 0]
        if not ctx:
            return []
        max_order = min(self.ngram_max, len(ctx))
        for order in range(max_order, LLAMA_NGRAM_MIN - 1, -1):
            key = tuple(ctx[-order:])
            bucket = self._table.get(key)
            if not bucket:
                continue
            total = sum(bucket.values())
            if total <= 0:
                continue
            ranked = sorted(bucket.items(), key=lambda item: (-item[1], item[0]))[:k]
            return [
                {
                    "token_id": tid,
                    "token": self.decode_token(tid),
                    "count": cnt,
                    "prob": round(cnt / float(total), 6),
                    "order": order,
                }
                for tid, cnt in ranked
            ]
        return []

    def query_text(self, context_text: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        ids = self.encode_text(context_text, allow_new=False)
        return self.query_ids(ids, top_k=top_k)

    def stats(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION,
            "ngram_max": self.ngram_max,
            "entries": len(self._table),
            "max_entries": self.max_entries,
            "vocab_size": len(self._id_to_token),
            "sources_ingested": self._sources_ingested,
            "tokens_ingested": self._tokens_ingested,
        }

    def to_dict(self) -> dict[str, Any]:
        entries: list[dict[str, Any]] = []
        for key in sorted(self._table.keys(), key=lambda k: (len(k), k)):
            bucket = self._table[key]
            if not bucket:
                continue
            ranked = sorted(bucket.items(), key=lambda item: (-item[1], item[0]))
            entries.append({
                "key": list(key),
                "next": [[tid, cnt] for tid, cnt in ranked],
            })
        return {
            "schema": SCHEMA_VERSION,
            "ngram_max": self.ngram_max,
            "max_entries": self.max_entries,
            "max_next_per_key": self.max_next_per_key,
            "max_vocab": self.max_vocab,
            "metadata": {
                "sources_ingested": self._sources_ingested,
                "tokens_ingested": self._tokens_ingested,
                "entry_count": len(entries),
            },
            "vocab": list(self._id_to_token),
            "entries": entries,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CorpusNgramCache":
        if not isinstance(data, dict) or data.get("schema") != SCHEMA_VERSION:
            raise ValueError(f"unsupported corpus ngram schema: {data.get('schema') if isinstance(data, dict) else type(data).__name__}")
        cache = cls(
            ngram_max=int(data.get("ngram_max", LLAMA_NGRAM_MAX)),
            max_entries=int(data.get("max_entries", DEFAULT_MAX_ENTRIES)),
            max_next_per_key=int(data.get("max_next_per_key", DEFAULT_MAX_NEXT_PER_KEY)),
            max_vocab=int(data.get("max_vocab", DEFAULT_MAX_VOCAB)),
        )
        vocab = data.get("vocab")
        if isinstance(vocab, list):
            for idx, tok in enumerate(vocab[: cache.max_vocab]):
                if not isinstance(tok, str):
                    raise ValueError(f"vocab[{idx}] must be a string")
                cache._token_to_id[tok] = len(cache._id_to_token)
                cache._id_to_token.append(tok)
        raw_entries = data.get("entries")
        if not isinstance(raw_entries, list):
            raise ValueError("entries must be a list")
        for idx, item in enumerate(raw_entries):
            if not isinstance(item, dict):
                raise ValueError(f"entries[{idx}] must be an object")
            raw_key = item.get("key")
            raw_next = item.get("next")
            if not isinstance(raw_key, list) or not (LLAMA_NGRAM_MIN <= len(raw_key) <= LLAMA_NGRAM_MAX):
                raise ValueError(f"entries[{idx}].key invalid")
            key = tuple(_validate_int_range(t, f"entries[{idx}].key", 0, _MAX_INT32) for t in raw_key)
            if not isinstance(raw_next, list) or not raw_next:
                raise ValueError(f"entries[{idx}].next must be a non-empty list")
            bucket: dict[int, int] = {}
            for pair in raw_next:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError(f"entries[{idx}].next item must be [token_id, count]")
                tid = _validate_int_range(pair[0], "token_id", 0, _MAX_INT32)
                cnt = _validate_int_range(pair[1], "count", 1, _MAX_INT32)
                bucket[tid] = cnt
            cache._table[key] = cache._prune_next(bucket)
        cache._prune_table()
        meta = data.get("metadata")
        if isinstance(meta, dict):
            si = meta.get("sources_ingested")
            ti = meta.get("tokens_ingested")
            if isinstance(si, int) and not isinstance(si, bool) and si >= 0:
                cache._sources_ingested = si
            if isinstance(ti, int) and not isinstance(ti, bool) and ti >= 0:
                cache._tokens_ingested = ti
        return cache

    def serialize_llama_ngram_cache(self) -> bytes:
        """Serialize in exact common_ngram_cache_save() / common_ngram_cache_load() binary format."""
        chunks: list[bytes] = []
        for key in sorted(self._table.keys(), key=lambda k: (len(k), k)):
            bucket = self._table[key]
            if not bucket:
                continue
            ranked = sorted(bucket.items(), key=lambda item: (-item[1], item[0]))[: self.max_next_per_key]
            chunks.append(_encode_llama_ngram_key(key))
            chunks.append(struct.pack("<i", len(ranked)))
            for tid, cnt in ranked:
                if cnt <= 0:
                    continue
                chunks.append(struct.pack("<ii", tid, cnt))
        return b"".join(chunks)

    def save_atomic(self, json_path: str | Path, *, static_bin_path: str | Path | None = None) -> dict[str, str]:
        """Crash-atomically persist the JSON table and optional llama-lookup static binary cache."""
        jp = _check_no_symlink(Path(json_path), label="json_path")
        sandrune_common.atomic_write_json(jp, self.to_dict(), mode=0o600, refuse_symlink=True)
        out = {"json_path": str(jp)}
        if static_bin_path is not None:
            bp = _check_no_symlink(Path(static_bin_path), label="static_bin_path")
            sandrune_common.atomic_write_bytes(
                bp,
                self.serialize_llama_ngram_cache(),
                mode=0o600,
                refuse_symlink=True,
            )
            out["static_bin_path"] = str(bp)
        return out

    @classmethod
    def load(cls, json_path: str | Path) -> "CorpusNgramCache":
        jp = _check_no_symlink(Path(json_path), label="json_path")
        text = _read_text_bounded(jp, max_bytes=64 * 1024 * 1024)
        data = json.loads(text)
        return cls.from_dict(data)


def read_llama_ngram_cache(path: str | Path, *, max_bytes: int = 64 * 1024 * 1024) -> dict[tuple[int, ...], dict[int, int]]:
    """Parse a binary common_ngram_cache file back into {ngram_tuple: {token_id: count}}."""
    bp = _check_no_symlink(Path(path), label="static_bin_path")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(bp), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"cache must be a regular file: {bp.name}")
        if st.st_size > max_bytes:
            raise ValueError(f"cache exceeds max size ({max_bytes} bytes)")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > max_bytes:
        raise ValueError(f"cache exceeds max size ({max_bytes} bytes)")
    parsed: dict[tuple[int, ...], dict[int, int]] = {}
    offset = 0
    total = len(raw)
    hdr_size = struct.calcsize("<4ii")
    pair_size = struct.calcsize("<ii")
    while offset < total:
        if offset + hdr_size > total:
            raise ValueError("truncated common_ngram_cache record header")
        t0, t1, t2, t3, ntokens = struct.unpack_from("<4ii", raw, offset)
        offset += hdr_size
        if ntokens <= 0:
            raise ValueError(f"invalid ntokens={ntokens} in common_ngram_cache")
        key_items = [t for t in (t0, t1, t2, t3) if t != LLAMA_TOKEN_NULL]
        if not key_items:
            raise ValueError("empty ngram key in common_ngram_cache")
        end_pairs = offset + ntokens * pair_size
        if end_pairs > total:
            raise ValueError("truncated common_ngram_cache token count pairs")
        bucket: dict[int, int] = {}
        for _ in range(ntokens):
            tok, cnt = struct.unpack_from("<ii", raw, offset)
            offset += pair_size
            if cnt <= 0 or tok < 0:
                raise ValueError(f"invalid (token={tok}, count={cnt}) in common_ngram_cache")
            bucket[tok] = cnt
        parsed[tuple(key_items)] = bucket
    return parsed


def emit_lookup_flags(
    *,
    static_path: str | Path | None = None,
    dynamic_path: str | Path | None = None,
) -> list[str]:
    """Emit exact llama-server / llama-lookup CLI flags for static/dynamic ngram caches."""
    flags: list[str] = []
    if static_path is not None:
        s_raw = _reject_control_chars(str(static_path), "static_path")
        sp = _check_no_symlink(Path(s_raw), label="static_path")
        flags.extend(["--lookup-cache-static", str(sp)])
    if dynamic_path is not None:
        d_raw = _reject_control_chars(str(dynamic_path), "dynamic_path")
        dp = _check_no_symlink(Path(d_raw), label="dynamic_path")
        flags.extend(["--lookup-cache-dynamic", str(dp)])
    return flags


def _collect_input_files(paths: Sequence[str], exts: set[str] | None) -> list[Path]:
    found: OrderedDict[str, Path] = OrderedDict()
    for raw in paths:
        p = Path(raw)
        if p.is_symlink():
            raise ValueError(f"refusing symlink input: {p}")
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_symlink() or not child.is_file():
                    continue
                if exts and child.suffix.lower() not in exts:
                    continue
                found[str(child.resolve())] = child
        elif p.is_file():
            found[str(p.resolve())] = p
        else:
            raise ValueError(f"input path not found: {p}")
    return list(found.values())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SP-05 SandRunes persistent corpus n-gram cache tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build a corpus n-gram cache from files or directories")
    p_build.add_argument("inputs", nargs="+", help="Files or directories to ingest")
    p_build.add_argument("--out-json", required=True, help="Output JSON corpus table path")
    p_build.add_argument("--out-bin", default=None, help="Optional output llama-lookup static binary cache path")
    p_build.add_argument("--ngram-max", type=int, default=LLAMA_NGRAM_MAX)
    p_build.add_argument("--max-entries", type=int, default=DEFAULT_MAX_ENTRIES)
    p_build.add_argument("--ext", action="append", default=[], help="Restrict directory scan to extension (e.g. .py)")

    p_upd = sub.add_parser("update", help="Incrementally update an existing JSON cache")
    p_upd.add_argument("--cache-json", required=True)
    p_upd.add_argument("--out-bin", default=None)
    p_upd.add_argument("--text", action="append", default=[], help="Accepted completion text to ingest")
    p_upd.add_argument("inputs", nargs="*", help="Additional files/dirs to ingest")

    p_qry = sub.add_parser("query", help="Query top-k next tokens from a context string")
    p_qry.add_argument("--cache-json", required=True)
    p_qry.add_argument("--context", required=True)
    p_qry.add_argument("--top-k", type=int, default=5)

    p_flg = sub.add_parser("flags", help="Emit llama-server --lookup-cache-* flags")
    p_flg.add_argument("--static", dest="static_path", default=None)
    p_flg.add_argument("--dynamic", dest="dynamic_path", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "build":
        exts = {e if e.startswith(".") else f".{e}" for e in (s.lower() for s in args.ext)} or None
        files = _collect_input_files(args.inputs, exts)
        cache = CorpusNgramCache(ngram_max=args.ngram_max, max_entries=args.max_entries)
        ingest = cache.update_from_files(files)
        saved = cache.save_atomic(args.out_json, static_bin_path=args.out_bin)
        print(json.dumps({"ok": True, "ingest": ingest, "saved": saved, "stats": cache.stats()}, sort_keys=True))
        return 0
    if args.cmd == "update":
        cache = CorpusNgramCache.load(args.cache_json)
        res: dict[str, Any] = {}
        if args.inputs:
            res["files"] = cache.update_from_files(_collect_input_files(args.inputs, None))
        if args.text:
            res["texts"] = cache.update_from_texts(args.text)
        saved = cache.save_atomic(args.cache_json, static_bin_path=args.out_bin)
        print(json.dumps({"ok": True, "ingest": res, "saved": saved, "stats": cache.stats()}, sort_keys=True))
        return 0
    if args.cmd == "query":
        cache = CorpusNgramCache.load(args.cache_json)
        print(json.dumps({"results": cache.query_text(args.context, top_k=args.top_k)}, sort_keys=True))
        return 0
    if args.cmd == "flags":
        print(json.dumps({"flags": emit_lookup_flags(static_path=args.static_path, dynamic_path=args.dynamic_path)}))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
