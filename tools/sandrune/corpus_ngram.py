#!/usr/bin/env python3
"""SP-05: Persistent corpus n-gram cache builder, updater, query engine, and flag emitter."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import os
from pathlib import Path
import re
import stat
import struct
from typing import Any, Callable, Iterable, Sequence

import sys
try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA_VERSION = "sandrune.corpus_ngram.v1"
LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, LLAMA_TOKEN_NULL = 1, 4, -1
DEFAULT_MAX_ENTRIES, DEFAULT_MAX_NEXT_PER_KEY = 65536, 16
DEFAULT_MAX_FILE_BYTES, DEFAULT_MAX_VOCAB = 16 * 1024 * 1024, 131072
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")
_MAX_INT32 = 2_147_483_647


def _check_no_symlink(path: Path, label: str = "path") -> Path:
    abs_p = path.absolute()
    if abs_p.is_symlink():
        raise ValueError(f"refusing symlink for {label}: {abs_p.name}")
    return abs_p


def _read_regular_bounded(path: Path, max_bytes: int, label: str) -> bytes:
    abs_p = _check_no_symlink(path, label=label)
    fd = os.open(str(abs_p), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} must be a regular file: {abs_p.name}")
        if st.st_size > max_bytes:
            raise ValueError(f"{label} exceeds max size ({max_bytes} bytes): {abs_p.name}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > max_bytes:
        raise ValueError(f"{label} exceeds max size ({max_bytes} bytes): {abs_p.name}")
    return raw


def default_tokenize_text(text: str) -> list[str]:
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return _TOKEN_RE.findall(text)


def _validate_int_range(value: Any, label: str, low: int, high: int) -> int:
    return _pb.require_int(value, label, min_value=low, max_value=high)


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

    def __init__(self, *, ngram_max: int = LLAMA_NGRAM_MAX, max_entries: int = DEFAULT_MAX_ENTRIES, max_next_per_key: int = DEFAULT_MAX_NEXT_PER_KEY, max_vocab: int = DEFAULT_MAX_VOCAB) -> None:
        self.ngram_max = _validate_int_range(ngram_max, "ngram_max", LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX)
        self.max_entries = _validate_int_range(max_entries, "max_entries", 1, 2_000_000)
        self.max_next_per_key = _validate_int_range(max_next_per_key, "max_next_per_key", 1, 256)
        self.max_vocab = _validate_int_range(max_vocab, "max_vocab", 1, 2_000_000)
        self._table: dict[tuple[int, ...], dict[int, int]] = {}
        self._token_to_id: dict[str, int] = {}
        self._id_to_token: list[str] = []
        self._sources_ingested = self._tokens_ingested = 0

    def _intern(self, tok_str: str) -> int | None:
        if (tid := self._token_to_id.get(tok_str)) is not None:
            return tid
        if len(self._id_to_token) >= self.max_vocab:
            return None
        tid = len(self._id_to_token)
        self._token_to_id[tok_str] = tid
        self._id_to_token.append(tok_str)
        return tid

    def encode_text(self, text: str, *, allow_new: bool = True) -> list[int]:
        fn = self._intern if allow_new else self._token_to_id.get
        return [tid for piece in default_tokenize_text(text) if (tid := fn(piece)) is not None]

    def decode_token(self, token_id: int) -> str | None:
        return self._id_to_token[token_id] if 0 <= token_id < len(self._id_to_token) else None

    def _prune_next(self, counts: dict[int, int]) -> dict[int, int]:
        if len(counts) <= self.max_next_per_key:
            return counts
        return dict(sorted(counts.items(), key=lambda it: (-it[1], it[0]))[: self.max_next_per_key])

    def _prune_table(self) -> None:
        if len(self._table) > self.max_entries:
            self._table = dict(sorted(self._table.items(), key=lambda it: (-sum(it[1].values()), -len(it[0]), it[0]))[: self.max_entries])

    def update_from_token_ids(self, token_ids: Sequence[int]) -> int:
        clean = [_validate_int_range(raw, "token_ids", 0, _MAX_INT32) for raw in token_ids]
        if len(clean) < 2:
            return 0
        added, dirty = 0, set()
        for pos in range(1, len(clean)):
            nxt = clean[pos]
            for order in range(LLAMA_NGRAM_MIN, min(self.ngram_max, pos) + 1):
                key = tuple(clean[pos - order : pos])
                bucket = self._table.setdefault(key, {})
                bucket[nxt] = min(_MAX_INT32, bucket.get(nxt, 0) + 1)
                if len(bucket) > self.max_next_per_key * 2:
                    self._table[key] = self._prune_next(bucket)
                elif len(bucket) > self.max_next_per_key:
                    dirty.add(key)
                added += 1
        for key in dirty:
            if (b := self._table.get(key)) is not None and len(b) > self.max_next_per_key:
                self._table[key] = self._prune_next(b)
        self._prune_table()
        self._sources_ingested += 1
        self._tokens_ingested += len(clean)
        return added

    def update_from_texts(self, texts: Iterable[str], *, tokenize_fn: Callable[[str], Sequence[int]] | None = None) -> dict[str, int]:
        items = transitions = 0
        for text in texts:
            if not isinstance(text, str):
                raise ValueError("texts must yield strings")
            if text:
                transitions += self.update_from_token_ids(list(tokenize_fn(text)) if tokenize_fn else self.encode_text(text, allow_new=True))
                items += 1
        return {"items": items, "transitions": transitions, "entries": len(self._table)}

    def update_from_files(self, paths: Iterable[str | Path], *, max_file_bytes: int = DEFAULT_MAX_FILE_BYTES, tokenize_fn: Callable[[str], Sequence[int]] | None = None) -> dict[str, int]:
        files_ok = transitions = 0
        for p in paths:
            text = _read_regular_bounded(Path(p), max_file_bytes, "input file").decode("utf-8", errors="replace")
            transitions += self.update_from_token_ids(list(tokenize_fn(text)) if tokenize_fn else self.encode_text(text, allow_new=True))
            files_ok += 1
        return {"files": files_ok, "transitions": transitions, "entries": len(self._table)}

    def query_ids(self, context_ids: Sequence[int], *, top_k: int = 5) -> list[dict[str, Any]]:
        k = _validate_int_range(top_k, "top_k", 1, 256)
        ctx = [int(t) for t in context_ids if not isinstance(t, bool) and isinstance(t, int) and t >= 0]
        if not ctx:
            return []
        for order in range(min(self.ngram_max, len(ctx)), LLAMA_NGRAM_MIN - 1, -1):
            bucket = self._table.get(tuple(ctx[-order:]))
            if not bucket or (total := sum(bucket.values())) <= 0:
                continue
            return [
                {"token_id": tid, "token": self.decode_token(tid), "count": cnt, "prob": round(cnt / float(total), 6), "order": order}
                for tid, cnt in sorted(bucket.items(), key=lambda it: (-it[1], it[0]))[:k]
            ]
        return []

    def query_text(self, context_text: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        return self.query_ids(self.encode_text(context_text, allow_new=False), top_k=top_k)

    def stats(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION, "ngram_max": self.ngram_max, "entries": len(self._table),
            "max_entries": self.max_entries, "vocab_size": len(self._id_to_token),
            "sources_ingested": self._sources_ingested, "tokens_ingested": self._tokens_ingested,
        }

    def to_dict(self) -> dict[str, Any]:
        entries = [
            {"key": list(k), "next": [[tid, cnt] for tid, cnt in sorted(self._table[k].items(), key=lambda it: (-it[1], it[0]))]}
            for k in sorted(self._table, key=lambda k: (len(k), k)) if self._table[k]
        ]
        return {
            "schema": SCHEMA_VERSION, "ngram_max": self.ngram_max, "max_entries": self.max_entries,
            "max_next_per_key": self.max_next_per_key, "max_vocab": self.max_vocab,
            "metadata": {"sources_ingested": self._sources_ingested, "tokens_ingested": self._tokens_ingested, "entry_count": len(entries)},
            "vocab": list(self._id_to_token), "entries": entries,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CorpusNgramCache":
        if not isinstance(data, dict) or data.get("schema") != SCHEMA_VERSION:
            raise ValueError(f"unsupported corpus ngram schema: {data.get('schema') if isinstance(data, dict) else type(data).__name__}")
        cache = cls(
            ngram_max=int(data.get("ngram_max", LLAMA_NGRAM_MAX)), max_entries=int(data.get("max_entries", DEFAULT_MAX_ENTRIES)),
            max_next_per_key=int(data.get("max_next_per_key", DEFAULT_MAX_NEXT_PER_KEY)), max_vocab=int(data.get("max_vocab", DEFAULT_MAX_VOCAB)),
        )
        if isinstance(vocab := data.get("vocab"), list):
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
            rk, rn = item.get("key"), item.get("next")
            if not isinstance(rk, list) or not (LLAMA_NGRAM_MIN <= len(rk) <= LLAMA_NGRAM_MAX):
                raise ValueError(f"entries[{idx}].key invalid")
            if not isinstance(rn, list) or not rn:
                raise ValueError(f"entries[{idx}].next must be a non-empty list")
            key = tuple(_validate_int_range(t, f"entries[{idx}].key", 0, _MAX_INT32) for t in rk)
            bucket = {}
            for pair in rn:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError(f"entries[{idx}].next item must be [token_id, count]")
                bucket[_validate_int_range(pair[0], "token_id", 0, _MAX_INT32)] = _validate_int_range(pair[1], "count", 1, _MAX_INT32)
            cache._table[key] = cache._prune_next(bucket)
        cache._prune_table()
        if isinstance(meta := data.get("metadata"), dict):
            for attr, k in (("_sources_ingested", "sources_ingested"), ("_tokens_ingested", "tokens_ingested")):
                v = meta.get(k)
                if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                    setattr(cache, attr, v)
        return cache

    def serialize_llama_ngram_cache(self) -> bytes:
        chunks: list[bytes] = []
        for key in sorted(self._table, key=lambda k: (len(k), k)):
            if not (bucket := self._table[key]):
                continue
            ranked = [(t, c) for t, c in sorted(bucket.items(), key=lambda it: (-it[1], it[0]))[: self.max_next_per_key] if c > 0]
            chunks.append(_encode_llama_ngram_key(key) + struct.pack("<i", len(ranked)))
            chunks.extend(struct.pack("<ii", tid, cnt) for tid, cnt in ranked)
        return b"".join(chunks)

    def save_atomic(self, json_path: str | Path, *, static_bin_path: str | Path | None = None) -> dict[str, str]:
        jp = _check_no_symlink(Path(json_path), label="json_path")
        _pb.atomic_write_json(jp, self.to_dict(), mode=0o600, refuse_symlink=True)
        out = {"json_path": str(jp)}
        if static_bin_path is not None:
            bp = _check_no_symlink(Path(static_bin_path), label="static_bin_path")
            _pb.atomic_write_bytes(bp, self.serialize_llama_ngram_cache(), mode=0o600, refuse_symlink=True)
            out["static_bin_path"] = str(bp)
        return out

    @classmethod
    def load(cls, json_path: str | Path) -> "CorpusNgramCache":
        raw = _read_regular_bounded(Path(json_path), 64 * 1024 * 1024, "json_path")
        return cls.from_dict(json.loads(raw.decode("utf-8", errors="replace")))


def read_llama_ngram_cache(path: str | Path, *, max_bytes: int = 64 * 1024 * 1024) -> dict[tuple[int, ...], dict[int, int]]:
    raw = _read_regular_bounded(Path(path), max_bytes, "static_bin_path")
    parsed: dict[tuple[int, ...], dict[int, int]] = {}
    off, total, hdr_sz, pair_sz = 0, len(raw), struct.calcsize("<4ii"), struct.calcsize("<ii")
    while off < total:
        if off + hdr_sz > total:
            raise ValueError("truncated common_ngram_cache record header")
        t0, t1, t2, t3, ntok = struct.unpack_from("<4ii", raw, off)
        off += hdr_sz
        if ntok <= 0:
            raise ValueError(f"invalid ntokens={ntok} in common_ngram_cache")
        key_items = [t for t in (t0, t1, t2, t3) if t != LLAMA_TOKEN_NULL]
        if not key_items or off + ntok * pair_sz > total:
            raise ValueError("invalid or truncated common_ngram_cache record")
        bucket: dict[int, int] = {}
        for _ in range(ntok):
            tok, cnt = struct.unpack_from("<ii", raw, off)
            off += pair_sz
            if cnt <= 0 or tok < 0:
                raise ValueError(f"invalid (token={tok}, count={cnt}) in common_ngram_cache")
            bucket[tok] = cnt
        parsed[tuple(key_items)] = bucket
    return parsed


def emit_lookup_flags(*, static_path: str | Path | None = None, dynamic_path: str | Path | None = None) -> list[str]:
    flags: list[str] = []
    for flag, val, lbl in (("--lookup-cache-static", static_path, "static_path"), ("--lookup-cache-dynamic", dynamic_path, "dynamic_path")):
        if val is not None:
            flags.extend([flag, str(_check_no_symlink(Path(_pb.require_str(str(val), lbl)), label=lbl))])
    return flags


def _collect_input_files(paths: Sequence[str], exts: set[str] | None) -> list[Path]:
    found: OrderedDict[str, Path] = OrderedDict()
    for raw in paths:
        p = Path(raw)
        if p.is_symlink():
            raise ValueError(f"refusing symlink input: {p}")
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if not child.is_symlink() and child.is_file() and (not exts or child.suffix.lower() in exts):
                    found[str(child.resolve())] = child
        elif p.is_file():
            found[str(p.resolve())] = p
        else:
            raise ValueError(f"input path not found: {p}")
    return list(found.values())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SP-05 SandRunes persistent corpus n-gram cache tool")
    sub = parser.add_subparsers(dest="cmd", required=True)
    specs = {
        "build": (("inputs", {"nargs": "+"}), ("--out-json", {"required": True}), ("--out-bin", {"default": None}), ("--ngram-max", {"type": int, "default": LLAMA_NGRAM_MAX}), ("--max-entries", {"type": int, "default": DEFAULT_MAX_ENTRIES}), ("--ext", {"action": "append", "default": []})),
        "update": (("--cache-json", {"required": True}), ("--out-bin", {"default": None}), ("--text", {"action": "append", "default": []}), ("inputs", {"nargs": "*"})),
        "query": (("--cache-json", {"required": True}), ("--context", {"required": True}), ("--top-k", {"type": int, "default": 5})),
        "flags": (("--static", {"dest": "static_path", "default": None}), ("--dynamic", {"dest": "dynamic_path", "default": None})),
    }
    for name, flags in specs.items():
        p = sub.add_parser(name)
        for flag, kw in flags:
            p.add_argument(flag, **kw)
    args = parser.parse_args(argv)
    if args.cmd == "build":
        exts = {e if e.startswith(".") else f".{e}" for e in (s.lower() for s in args.ext)} or None
        cache = CorpusNgramCache(ngram_max=args.ngram_max, max_entries=args.max_entries)
        ingest = cache.update_from_files(_collect_input_files(args.inputs, exts))
        saved = cache.save_atomic(args.out_json, static_bin_path=args.out_bin)
        print(json.dumps({"ok": True, "ingest": ingest, "saved": saved, "stats": cache.stats()}, sort_keys=True))
    elif args.cmd == "update":
        cache = CorpusNgramCache.load(args.cache_json)
        res = {}
        if args.inputs:
            res["files"] = cache.update_from_files(_collect_input_files(args.inputs, None))
        if args.text:
            res["texts"] = cache.update_from_texts(args.text)
        saved = cache.save_atomic(args.cache_json, static_bin_path=args.out_bin)
        print(json.dumps({"ok": True, "ingest": res, "saved": saved, "stats": cache.stats()}, sort_keys=True))
    elif args.cmd == "query":
        print(json.dumps({"results": CorpusNgramCache.load(args.cache_json).query_text(args.context, top_k=args.top_k)}, sort_keys=True))
    elif args.cmd == "flags":
        print(json.dumps({"flags": emit_lookup_flags(static_path=args.static_path, dynamic_path=args.dynamic_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
