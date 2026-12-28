#!/usr/bin/env python3
"""
SandRunes Smart Fleet Router & Live SSE Telemetry Hub.

Features:
  - KV-prefix affinity LRU hashing (routes multi-turn conversations back to the
    same warm node/slot for lower TTFT).
  - Slot, thermal headroom, throughput (EWMA tok/s), and Direct-vs-DERP link scoring.
  - Strictly excludes client-only, offline, drained, thermally aborted, and
    open-circuit nodes from inference routing.
  - P0/P1/P2 priority gate so interactive UI/CLI prompts jump ahead of batch jobs.
  - Persistent HTTP/1.1 keep-alive pool via mesh.PinnedConnectionPool.
  - Automatic pre-first-byte failover with exponential-backoff half-open circuit breakers.
  - Bounded SSE pub/sub hub + 500-call ring buffer + 32-point tok/s sparkline.

Pure Python 3 standard library -- zero third-party dependencies.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import heapq
import hmac
import http.client
import http.server
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import queue
import re
import socket
import stat
import sys
import threading
import time
from typing import Any, Callable, Iterator, Sequence
from urllib.parse import parse_qs, urlsplit

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import mesh
import ollama_compat  # noqa: E402
import sandrune_common  # noqa: E402
from control_headers import (
    HDR_CLIENT as _HDR_CLIENT,
    HDR_PRIORITY as _HDR_PRIORITY,
    HDR_ROUTE as _HDR_ROUTE,
    LEGACY_HDR_CLIENT as _LEGACY_HDR_CLIENT,
    LEGACY_HDR_PRIORITY as _LEGACY_HDR_PRIORITY,
    LEGACY_HDR_ROUTE as _LEGACY_HDR_ROUTE,
    PRIORITY_ALIASES as _PRIORITY_ALIASES,
    normalize_priority,
    read_header as _read_hdr,
)

ROUTER_DEFAULT_PORT = 8088
MAX_RECENT_CALLS = 500
SPARK_LEN = 32
PREFIX_CACHE_MAX = 256
PREFIX_CACHE_TTL_S = 900.0
# SV-02 cache-aware peer scoring: a prefix key becomes "hot" after this many reuses and is
# skipped (within a bounded LRU scan window) when the affinity cache must evict.
HOT_PREFIX_MIN_HITS = 3
PREFIX_EVICT_SCAN_WINDOW = 16
PREFIX_REUSE_WEIGHT = 12.0
PREFIX_REUSE_MIN_SAMPLES = 3
_CHARS_PER_TOKEN = 4
_CASCADE_TASK_CLASS_DEFAULT = "default"
CASCADE_TASK_CLASS_DEFAULT = _CASCADE_TASK_CLASS_DEFAULT
_CASCADE_MAX_TIERS = 16
_CASCADE_MAX_CTX = 10_000_000
_CASCADE_CONFIG_MAX_BYTES = 1024 * 1024
_CASCADE_REFUSAL_PREFIXES = (
    "i'm sorry", "i am sorry", "i cannot", "i can't", "i'm unable", "i am unable",
    "i'm not able", "i am not able", "as an ai", "sorry, i can", "sorry, i cannot",
)
_CASCADE_MODULE_KEY = "_sandrune_mesh_router_cascade"
_CASCADE_ENV = "SANDRUNE_CASCADE_CONFIG"
_CASCADE_BODY_KEYS = frozenset({"prompt", "tiers", "prompt_tokens", "confidence", "task_class", "thresholds"})
_CASCADE_RECORD_KEYS = ("tier", "model", "escalated", "cost_saved_ratio", "reason", "attempts")
_KLOOP_MODULE_KEY = "_sandrune_mesh_router_kloop_adaptive"
_KLOOP_ENV = "SANDRUNE_ROUTER_KLOOP_ADAPTIVE"
_KLOOP_SAMPLE_LIMIT = 8192
_KLOOP_CODE_MARKERS = (
    "```", "def ", "class ", "function ", "import ", "return ", "const ",
    "struct ", "fn ", "select ", "traceback", "debug", "refactor", "algorithm",
    "compile", "unit test", "python", "rust", "typescript", "javascript",
    "sql", "c++", "cuda", "vulkan", "shader",
)
_KLOOP_MATH_MARKERS = (
    "prove ", "theorem", "integral", "derivative", "equation", "matrix",
    "eigen", "probability", "optimize", "solve ", "complexity", "big-o",
    "z3", "smt", "induction", "calculus", "linear algebra", "step by step",
    "calculate", "derive",
)
_KLOOP_SUMMARY_MARKERS = ("summarize", "summary", "translate", "tldr", "tl;dr")
_KLOOP_CODE_RE = re.compile("|".join(re.escape(m) for m in _KLOOP_CODE_MARKERS))
_KLOOP_MATH_RE = re.compile("|".join(re.escape(m) for m in _KLOOP_MATH_MARKERS))
_KLOOP_SUMMARY_RE = re.compile("|".join(re.escape(m) for m in _KLOOP_SUMMARY_MARKERS))
_DISAGG_MODULE_KEY = "_sandrune_mesh_router_disagg_pd"
_DISAGG_ENV = "SANDRUNE_ROUTER_DISAGG_PD"
_DISAGG_MIN_CHARS_ENV = "SANDRUNE_ROUTER_DISAGG_MIN_CHARS"
_DISAGG_MIN_CHARS_DEFAULT = 4096
_DISAGG_DEFAULT_KV_BYTES_PER_TOK_F16 = 65536.0
_DISAGG_DEFAULT_GEN_TOKENS = 128
_DISAGG_STAGE1_TIMEOUT_S = 30.0
_DISAGG_SLOT_TIMEOUT_S = 10.0
_RESULT_CACHE_ENV = "SANDRUNE_ROUTER_RESULT_CACHE"
_RESULT_CACHE_MAX_ENV = "SANDRUNE_ROUTER_RESULT_CACHE_MAX"
_RESULT_CACHE_TTL_ENV = "SANDRUNE_ROUTER_RESULT_CACHE_TTL_S"
RESULT_CACHE_DEFAULT_MAX = 512
RESULT_CACHE_DEFAULT_TTL_S = 300.0
RESULT_CACHE_MAX_CAP = 16384
RESULT_CACHE_MAX_TTL_S = 86400.0
RESULT_CACHE_MAX_ENTRY_BYTES = 1024 * 1024
_SHARED_PREFIX_N_ENV = "SANDRUNE_ROUTER_SHARED_PREFIX_N"
SHARED_PREFIX_N_MIN = 2
SHARED_PREFIX_N_MAX = 8
CIRCUIT_BASE_TTL_S = 30.0
CIRCUIT_MAX_TTL_S = 120.0
PRIORITY_MAP = {"P0": 0, "P1": 1, "P2": 2}
PRIORITY_ALIASES = _PRIORITY_ALIASES
TOPOLOGY_CACHE_TTL_S = 5.0
LAST_GOOD_TOPO_TTL_S = 30.0
MAX_SSE_SUBSCRIBERS = 32
MAX_STREAM_BYTES = 4 * 1024 * 1024
MAX_INFERENCE_BODY_BYTES = 4 * 1024 * 1024
MAX_CONTROL_BODY_BYTES = 512 * 1024
MAX_ERROR_BODY_BYTES = 64 * 1024
STREAM_DEADLINE_S = 300.0
MAX_CONTROL_ENTRIES = 128
ANTHROPIC_VERSION_DEFAULT = "2023-06-01"

_ANTHROPIC_STOP_REASON_BY_FINISH = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "tool_use": "tool_use",
    "stop_sequence": "stop_sequence",
}
_SYSTEMONE_TYPES = frozenset({"choice", "noul", "score"})
_SYSTEMONE_MAX_QUESTIONS = 64
_SYSTEMONE_MODEL_RE = re.compile(r"(?:^|[^a-z0-9])(?:lfm[23]-)?d1(?:-[a-z0-9]+)?(?:$|[^a-z0-9])|decision|systemone", re.I)
_UTILITY_ROLE_TAGS = frozenset({"utility", "systemone", "reranker", "compaction"})
_PLACEHOLDER_MODELS = frozenset({"", "auto", "local", "default"})
_INFERENCE_POST_PATHS = frozenset({
    "/v1/messages", "/v1/messages/count_tokens", "/v1/chat/completions", "/v1/completions",
    "/v1/responses", "/v1/responses/input_tokens", "/v1/embeddings", "/v1/systemone",
    "/v1/rerank", "/v1/reranking", "/v1/audio/speech", "/v1/audio/transcriptions", "/tts",
    "/api/chat", "/api/generate", "/api/embed", "/api/embeddings", "/api/show", "/api/pull",
    "/v1/sandrune/optimize", "/v1/sandrune/constrained-plan", "/v1/sandrune/fleet/plan",
    "/v1/sandrune/fleet/failover-drill", "/v1/route/explain",
})
_RAW_PROXY_PATHS = frozenset({
    "/v1/responses", "/v1/responses/input_tokens", "/v1/messages/count_tokens",
    "/v1/rerank", "/v1/reranking", "/v1/audio/speech", "/v1/audio/transcriptions", "/tts",
})
_SCHEMA_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)),
    "null": lambda v: v is None,
}
AUTO_ROUTE_ALIASES = frozenset({"auto", "sandrunes-auto"})
DEFAULT_SINGLE_SLOT_MODELS: frozenset[str] = frozenset()
_UTILITY_MODEL_TOKENS = ("d1-", "reranker", "compaction")


class _ClientDisconnected(Exception):
    """Internal signal when the downstream SSE client socket closes mid-stream."""


class _NativeMessagesUnsupported(Exception):
    """Selected backend returns 404/405 for native /v1/messages before first byte."""


class _UpstreamStatusCarrier(Exception):
    """Shared base for upstream HTTP error payloads forwarded verbatim."""

    def __init__(self, status: int, body: bytes, *, call_id: str = "", node: str = "", link_mode: str = "", failover: str = "") -> None:
        super().__init__(f"upstream HTTP {status}")
        self.status, self.body = int(status), bytes(body)
        self.call_id, self.node, self.link_mode, self.failover = call_id, node, link_mode, failover


class _MessagesUpstreamError(_UpstreamStatusCarrier):
    """Pass-through upstream HTTP error for native /v1/messages (not a fallback trigger)."""

    def __init__(self, status: int, headers: dict[str, str], body: bytes, *, call_id: str = "", node: str = "", link_mode: str = "", failover: str = "") -> None:
        super().__init__(status, body, call_id=call_id, node=node, link_mode=link_mode, failover=failover)
        self.headers = dict(headers)


class _UpstreamProxyStatusError(_UpstreamStatusCarrier, RuntimeError):
    """Carry real upstream 4xx status, Content-Type, and body through the router verbatim."""

    def __init__(self, status: int, body: bytes, *, content_type: str = "application/json; charset=utf-8", node: str = "", call_id: str = "", link_mode: str = "", failover: str = "") -> None:
        super().__init__(status, body, call_id=call_id, node=node, link_mode=link_mode, failover=failover)
        self.content_type = content_type


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _is_plain_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _finite_float(val: Any, *, allow_zero: bool) -> float | None:
    if not _is_real_number(val):
        return None
    try:
        fval = float(val)
    except OverflowError:
        return None
    if not math.isfinite(fval):
        return None
    return fval if (fval >= 0.0 if allow_zero else fval > 0.0) else None


def _positive_float(val: Any) -> float | None:
    return _finite_float(val, allow_zero=False)


def _nonneg_float(val: Any) -> float | None:
    return _finite_float(val, allow_zero=True)


def _opt_rounded(val: Any, ndigits: int = 3) -> float | None:
    fval = _finite_float(val, allow_zero=True)
    return round(fval, ndigits) if fval is not None else None


def _reject_json_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant {name} is not allowed")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _check_confidence(value: Any) -> float | None:
    if value is None:
        return None
    num = _nonneg_float(value)
    if num is None or num > 1.0:
        raise ValueError("confidence must be a number in [0, 1]")
    return num


def _check_prompt_text(name: str, value: Any, limit: int) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{name} must contain 1 to {limit} characters")
    if any((ord(ch) < 32 and ch not in ("\n", "\r", "\t")) or ord(ch) == 127 for ch in value):
        raise ValueError(f"{name} contains invalid control characters")
    return value


def estimate_prompt_tokens(text: str) -> int:
    """Deterministic heuristic token estimate (no tokenizer): ~4 chars per token, at least 1."""
    return max(1, -(-len(text) // _CHARS_PER_TOKEN))


def _estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    return estimate_prompt_tokens(_messages_to_prompt_text(messages))


def _load_sibling_module(module_key: str, filename: str):
    """Lazily load an optional sibling module in tools/sandrune without a hard import."""
    module = sys.modules.get(module_key)
    if module is not None:
        return module
    path = _HERE / filename
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(module_key, str(path))
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_key] = module
    spec.loader.exec_module(module)
    return module


def _cascade_module():
    """Lazily load the sibling cascade_router.py; never a hard import dependency of the router."""
    return _load_sibling_module(_CASCADE_MODULE_KEY, "cascade_router.py")


def _kloop_module():
    """Lazily load the sibling kloop_adaptive.py (MO-08)."""
    return _load_sibling_module(_KLOOP_MODULE_KEY, "kloop_adaptive.py")


def _disagg_module():
    """Lazily load the sibling disagg_pd.py (SV-03)."""
    return _load_sibling_module(_DISAGG_MODULE_KEY, "disagg_pd.py")


def _env_flag_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _parse_positive_int_env(name: str, default: int, maximum: int | None = None) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    if not raw.isascii() or not raw.isdigit():
        raise ValueError(f"{name} must be a positive integer")
    val = int(raw, 10)
    if val < 1:
        raise ValueError(f"{name} must be >= 1")
    return val if maximum is None else min(val, maximum)


def _parse_disagg_min_chars() -> int:
    return _parse_positive_int_env(_DISAGG_MIN_CHARS_ENV, _DISAGG_MIN_CHARS_DEFAULT)


def _parse_positive_float_env(name: str, default: float, maximum: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive number") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return min(val, maximum)


def _is_zero_temperature(body: dict[str, Any]) -> bool:
    fval = _nonneg_float(body.get("temperature"))
    return fval == 0.0


def _is_systemone_candidate(node: dict[str, Any]) -> bool:
    """Return True when a mesh node advertises decision/systemone capability or model naming."""
    arch = node.get("architecture")
    mod_lists = (node.get("output_modalities"), arch.get("output_modalities") if isinstance(arch, dict) else None)
    if any(isinstance(ml, list) and any(str(m).strip().lower() == "decisions" for m in ml) for ml in mod_lists):
        return True
    caps = node.get("capabilities")
    if isinstance(caps, list) and any(str(c).strip().lower() in ("decisions", "systemone") for c in caps):
        return True
    names = [str(node.get("active_model") or "")]
    if isinstance(node.get("models"), list):
        names.extend(str(m) for m in node["models"])
    return any(n and _SYSTEMONE_MODEL_RE.search(n) for n in names)


def _validate_systemone_body(body: Any) -> tuple[bool, str]:
    """Validate POST /v1/systemone payload shape per tools/server/server-decision.cpp."""
    if not isinstance(body, dict):
        return False, "request body must be a JSON object"
    if "state" not in body:
        return False, "'state' must be provided"
    questions = body.get("questions")
    if not isinstance(questions, dict) or not questions:
        return False, "'questions' must be a non-empty object"
    if len(questions) > _SYSTEMONE_MAX_QUESTIONS:
        return False, f"'questions' exceeds maximum count ({_SYSTEMONE_MAX_QUESTIONS})"
    for qid, qdef in questions.items():
        if not isinstance(qid, str) or not qid.strip():
            return False, "question ids must be non-empty strings"
        if not isinstance(qdef, dict):
            return False, f"question '{qid}' must be an object"
        qtype = qdef.get("type")
        if not isinstance(qtype, str) or qtype not in _SYSTEMONE_TYPES:
            return False, f"question '{qid}' type must be one of: choice, noul, score"
    return True, ""


def is_result_cacheable(endpoint: str, body: dict[str, Any]) -> bool:
    """SV-10: eligible iff non-streaming and deterministic (temp==0, embeddings, or systemone)."""
    if not isinstance(body, dict) or bool(body.get("stream", False)):
        return False
    if endpoint in ("/v1/embeddings", "/v1/systemone"):
        return True
    if endpoint in ("/v1/chat/completions", "/v1/completions"):
        return _is_zero_temperature(body)
    return False


def compute_result_cache_key(endpoint: str, body: dict[str, Any]) -> str:
    """SV-10: SHA-256 over canonicalized deterministic request parameters."""
    raw_n = body.get("n")
    fields = ("model", "messages", "prompt", "input", "max_tokens", "seed", "tools", "response_format", "stop")
    canonical: dict[str, Any] = {"endpoint": endpoint, **{k: body.get(k) for k in fields}}
    if endpoint == "/v1/systemone":
        for k in ("state", "questions", "files", "images", "audio"):
            canonical[k] = body.get(k)
    if raw_n not in (None, 1):
        canonical["n"] = raw_n
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class BoundedResultCache:
    """SV-10: thread-safe bounded LRU cache storing immutable JSON response bytes."""

    def __init__(
        self,
        *,
        max_entries: int = RESULT_CACHE_DEFAULT_MAX,
        ttl_s: float = RESULT_CACHE_DEFAULT_TTL_S,
    ) -> None:
        self._lock = threading.Lock()
        self._max_entries = max(1, min(int(max_entries), RESULT_CACHE_MAX_CAP))
        self._ttl_s = max(0.001, min(float(ttl_s), RESULT_CACHE_MAX_TTL_S))
        self._entries: OrderedDict[str, tuple[bytes, float, str]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.stores = 0
        self.evictions = 0

    def _evict_locked(self) -> None:
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
            self.evictions += 1

    def configure(self, *, max_entries: int, ttl_s: float) -> None:
        with self._lock:
            self._max_entries = max(1, min(int(max_entries), RESULT_CACHE_MAX_CAP))
            self._ttl_s = max(0.001, min(float(ttl_s), RESULT_CACHE_MAX_TTL_S))
            self._evict_locked()

    def get(self, key: str, *, now: float | None = None) -> tuple[bytes, str] | None:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                self.misses += 1
                return None
            payload, stored_at, model = item
            if (ts - stored_at) > self._ttl_s:
                self._entries.pop(key, None)
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return payload, model

    def put(self, key: str, payload: bytes, *, model: str = "", now: float | None = None) -> bool:
        if len(payload) > RESULT_CACHE_MAX_ENTRY_BYTES:
            return False
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = (bytes(payload), ts, _sanitize_text(model, 96))
            self.stores += 1
            self._evict_locked()
            return True

    def stats(self, *, enabled: bool) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": bool(enabled), "entries": len(self._entries),
                "max_entries": self._max_entries, "ttl_s": self._ttl_s,
                "hits": int(self.hits), "misses": int(self.misses),
                "stores": int(self.stores), "evictions": int(self.evictions),
            }


def _parse_shared_prefix_n(body: dict[str, Any]) -> int | None:
    """SV-07: return validated n in [2, 8] for non-streaming Best-of-N, else None."""
    if bool(body.get("stream", False)):
        return None
    raw_n = body.get("n")
    if raw_n is None or raw_n == 1:
        return None
    if not _is_plain_int(raw_n):
        raise ValueError("n must be an integer")
    if raw_n < SHARED_PREFIX_N_MIN or raw_n > SHARED_PREFIX_N_MAX:
        raise ValueError(f"shared-prefix n must be in [{SHARED_PREFIX_N_MIN}, {SHARED_PREFIX_N_MAX}]")
    return raw_n


def _messages_to_prompt_text(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str) and content:
            parts.append(content)
        elif content is not None and content != "":
            try:
                parts.append(json.dumps(content, ensure_ascii=True, default=str))
            except (TypeError, ValueError):
                pass
        rc_txt = msg.get("reasoning_content") or msg.get("thinking")
        if isinstance(rc_txt, str) and rc_txt:
            parts.append(rc_txt)
        tcs = msg.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            try:
                parts.append(json.dumps(tcs, ensure_ascii=True, separators=(",", ":"), default=str))
            except (TypeError, ValueError):
                pass
        tc_id = msg.get("tool_call_id")
        if isinstance(tc_id, str) and tc_id:
            parts.append(tc_id)
    return "\n".join(parts)


def _completions_prompt_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        return "\n".join(str(p) for p in prompt if isinstance(p, str))
    return ""


def _classify_kloop_prompt(text: str) -> dict[str, Any]:
    """Bounded O(1) single-pass classifier mapping prompt text to MO-08 kloop_adaptive features."""
    prompt_tokens = estimate_prompt_tokens(text) if text else 0
    sample = text[:_KLOOP_SAMPLE_LIMIT].lower()
    if _KLOOP_CODE_RE.search(sample):
        task_class, has_code_or_math = "code", True
    elif _KLOOP_MATH_RE.search(sample):
        task_class, has_code_or_math = "math", True
    elif _KLOOP_SUMMARY_RE.search(sample):
        task_class, has_code_or_math = "summarization", False
    else:
        task_class, has_code_or_math = "chat", False
    return {
        "task_class": task_class,
        "prompt_tokens": min(prompt_tokens, 10_000_000),
        "has_code_or_math": has_code_or_math,
    }


def _sanitize_kloop_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Bound a MO-08 kloop_plan telemetry record to plain, finite, JSON-safe fields."""
    lat_f, p_tok = _opt_rounded(plan.get("latency_ms"), 3), plan.get("prompt_tokens")
    return {
        "plan_name": _sanitize_text(plan.get("plan_name"), 32), "plan_index": int(plan["plan_index"]) if _is_plain_int(plan.get("plan_index")) else 0,
        "pass_spec": _sanitize_text(plan.get("pass_spec"), 32), "loop_passes": int(plan["loop_passes"]) if _is_plain_int(plan.get("loop_passes")) else 0,
        "score": int(plan["score"]) if _is_plain_int(plan.get("score")) else 0, "task_class": _sanitize_text(plan.get("task_class"), 32),
        "prompt_tokens": int(p_tok) if _is_plain_int(p_tok) and p_tok >= 0 else 0, "latency_ms": lat_f if lat_f is not None else 0.0,
    }


def _sanitize_disagg_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Bound a SV-03 disagg_pd telemetry record to plain, finite, JSON-safe fields."""
    xfer = meta.get("kv_transfer_bytes")
    return {
        "mode": _sanitize_text(meta.get("mode"), 32), "prefill_node": _sanitize_text(meta.get("prefill_node"), 64),
        "prefill_node_id": _sanitize_text(meta.get("prefill_node_id"), 64), "decode_node": _sanitize_text(meta.get("decode_node"), 64),
        "decode_node_id": _sanitize_text(meta.get("decode_node_id"), 64), "prefill_ms": _opt_rounded(meta.get("prefill_ms"), 3),
        "decode_ms": _opt_rounded(meta.get("decode_ms"), 3), "transfer_kv_dtype": _sanitize_text(meta.get("transfer_kv_dtype"), 16),
        "kv_transfer_bytes": int(xfer) if _is_plain_int(xfer) and xfer >= 0 else 0,
        "est_speedup": _opt_rounded(meta.get("est_speedup"), 3), "slot_transfer": bool(meta.get("slot_transfer", False)),
    }


def _node_to_compute_node(mod: Any, node: dict[str, Any], ewma_tps: float | None) -> Any:
    """Convert a router peer dict to a disagg_pd.ComputeNode with safe defaults."""
    nid = str(node.get("id") or node.get("node_id") or "").strip()
    decode_tps = _positive_float(node.get("decode_tps")) or _positive_float(ewma_tps) or 40.0
    prefill_tps = _positive_float(node.get("prefill_tps")) or max(100.0, decode_tps * 8.0)
    free_vram = next((node[k] for k in ("free_vram_bytes", "vram_free_bytes", "memory_free_bytes") if _is_plain_int(node.get(k)) and node[k] > 0), 16 * 1024 * 1024 * 1024)
    transport, link_mode = str(node.get("transport") or "lan").lower(), str(node.get("link_mode") or "unknown").lower()
    is_local, is_relay = transport == "loopback" or bool(node.get("is_local")), link_mode.startswith("relay:")
    net_bw = _positive_float(node.get("net_bw_gbps")) or (40.0 if is_local else 0.1 if is_relay else 1.0 if transport == "lan" else 0.5)
    rtt_ms = _nonneg_float(node.get("rtt_ms"))
    if rtt_ms is None:
        rtt_ms = _nonneg_float(node.get("latency_ms"))
    if rtt_ms is None:
        rtt_ms = 0.5 if is_local else 60.0 if is_relay else 2.0 if transport == "lan" else 15.0
    raw_dtypes = node.get("kv_dtypes_supported")
    valid = [str(d).strip().lower() for d in raw_dtypes if isinstance(d, str) and str(d).strip().lower() in mod.KV_COMPRESSION_RATIOS] if isinstance(raw_dtypes, (list, tuple)) else []
    return mod.ComputeNode(
        node_id=nid, prefill_tps=prefill_tps, decode_tps=decode_tps, free_vram_bytes=free_vram,
        net_bw_gbps=net_bw, rtt_ms=rtt_ms, kv_dtypes_supported=tuple(dict.fromkeys(valid)) if valid else mod.DEFAULT_KV_DTYPES,
    )


def _cascade_tiers_from_list(mod: Any, raw: Any) -> list[Any]:
    """Build CascadeTier objects from a JSON list (same shape as cascade_router.load_tiers)."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("tiers must be a non-empty JSON list of tier objects")
    if len(raw) > _CASCADE_MAX_TIERS:
        raise ValueError(f"tiers exceeds the maximum of {_CASCADE_MAX_TIERS} entries")
    tiers = []
    for idx, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValueError(f"tiers[{idx}] must be a JSON object")
        unknown = sorted(str(k) for k in entry if k not in mod.REQUIRED_TIER_KEYS)
        if unknown:
            raise ValueError(f"tiers[{idx}] has unknown keys: {', '.join(unknown)}")
        missing = sorted(mod.REQUIRED_TIER_KEYS - entry.keys())
        if missing:
            raise ValueError(f"tiers[{idx}] is missing required keys: {', '.join(missing)}")
        max_ctx = entry["max_ctx"]
        if not _is_plain_int(max_ctx) or not 1 <= max_ctx <= _CASCADE_MAX_CTX:
            raise ValueError(f"tiers[{idx}].max_ctx must be an integer in [1, {_CASCADE_MAX_CTX}]")
        tiers.append(mod.CascadeTier(
            name=entry["name"], model=entry["model"],
            cost_per_tok=entry["cost_per_tok"], max_ctx=max_ctx,
        ))
    mod._check_tiers(tiers)
    return tiers


def _cascade_refusal(text: str) -> bool:
    """Heuristic refusal signal from the cheap tier: a short answer that opens with a decline."""
    stripped = text.strip().lower()
    return bool(stripped) and len(stripped) <= 1024 and stripped.startswith(_CASCADE_REFUSAL_PREFIXES)


def _normalize_affinity_model(model: str) -> str:
    """Map placeholder model names to the generic KV-affinity bucket."""
    low = str(model or "").strip().lower()
    return "" if low in _PLACEHOLDER_MODELS else low


def _node_model_match_rank(node: dict[str, Any], req_m: str) -> int:
    """Return 2 on exact model match, 1 on forward family/prefix token match, 0 on mismatch."""
    req_clean = str(req_m or "").strip().lower()
    if not req_clean:
        return 0
    all_models = [str(m).strip().lower() for m in (node.get("models") or []) if str(m).strip()]
    active_low = str(node.get("active_model") or "").strip().lower()
    if active_low and active_low not in all_models:
        all_models.append(active_low)
    if req_clean in all_models:
        return 2
    req_base = req_clean.split("/")[-1].removesuffix(".gguf")
    req_toks = [t for t in re.split(r"[-._:]+", req_base) if t]
    if not req_toks:
        return 0
    for m in all_models:
        m_base = m.split("/")[-1].removesuffix(".gguf")
        if m_base == req_base:
            return 2
        m_toks = [t for t in re.split(r"[-._:]+", m_base) if t]
        if len(m_toks) >= len(req_toks) and m_toks[:len(req_toks)] == req_toks:
            if len(m_toks) > len(req_toks) and re.fullmatch(r"v\d[a-z0-9]*|\d+(?:\.\d+)*", m_toks[len(req_toks)]):
                continue
            return 1
    return 0


def _resolve_json_pointer(root: dict[str, Any], ref: str) -> dict[str, Any] | None:
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return None
    cur: Any = root
    for seg in ref[2:].split("/"):
        key = seg.replace("~1", "/").replace("~0", "~")
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur if isinstance(cur, dict) else None


def _validate_json_schema_value(
    val: Any,
    schema: dict[str, Any],
    depth: int = 0,
    root_schema: dict[str, Any] | None = None,
) -> bool:
    """Validate a parsed JSON value against a subset of JSON Schema Draft 7 / OpenAI strict schema."""
    if depth > 32 or not isinstance(schema, dict):
        return True
    root = schema if root_schema is None else root_schema
    ref = schema.get("$ref")
    if isinstance(ref, str):
        target = _resolve_json_pointer(root, ref)
        if target is None or not _validate_json_schema_value(val, target, depth + 1, root):
            return False
    if "enum" in schema and isinstance(schema["enum"], list) and val not in schema["enum"]:
        return False
    if "const" in schema and val != schema["const"]:
        return False
    for comb_key, pred in (("allOf", lambda m, n: m == n), ("anyOf", lambda m, _n: m >= 1), ("oneOf", lambda m, _n: m == 1)):
        subs = schema.get(comb_key)
        if isinstance(subs, list) and subs:
            matches = sum(1 for sub in subs if isinstance(sub, dict) and _validate_json_schema_value(val, sub, depth + 1, root))
            if not pred(matches, len(subs)):
                return False
    expected_type = schema.get("type")
    if expected_type is not None:
        allowed = [expected_type] if isinstance(expected_type, str) else (list(expected_type) if isinstance(expected_type, list) else [])
        if allowed and not any(_SCHEMA_TYPE_CHECKS.get(tn, lambda _v: False)(val) for tn in allowed):
            return False
    if _is_real_number(val):
        min_v, max_v = schema.get("minimum"), schema.get("maximum")
        if (_is_real_number(min_v) and val < min_v) or (_is_real_number(max_v) and val > max_v):
            return False
    if isinstance(val, str):
        min_l, max_l = schema.get("minLength"), schema.get("maxLength")
        if (isinstance(min_l, int) and len(val) < min_l) or (isinstance(max_l, int) and len(val) > max_l):
            return False
    elif isinstance(val, dict):
        req_keys = schema.get("required")
        if isinstance(req_keys, list) and any(isinstance(rk, str) and rk not in val for rk in req_keys):
            return False
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        addl = schema.get("additionalProperties", True)
        for k, v in val.items():
            sub_s = props.get(k)
            if isinstance(sub_s, dict):
                if not _validate_json_schema_value(v, sub_s, depth + 1, root):
                    return False
            elif addl is False or (isinstance(addl, dict) and not _validate_json_schema_value(v, addl, depth + 1, root)):
                return False
    elif isinstance(val, list):
        min_i, max_i = schema.get("minItems"), schema.get("maxItems")
        if (isinstance(min_i, int) and len(val) < min_i) or (isinstance(max_i, int) and len(val) > max_i):
            return False
        item_schema = schema.get("items")
        if isinstance(item_schema, dict) and not all(_validate_json_schema_value(e, item_schema, depth + 1, root) for e in val):
            return False
    return True


def _validate_response_format(text: str, response_format: Any) -> bool:
    """Validate text against OpenAI response_format (`json_object` / `json_schema`)."""
    if not isinstance(response_format, dict):
        return True
    rf_type = str(response_format.get("type") or "").strip().lower()
    if rf_type in ("", "text"):
        return True
    stripped = (text or "").strip()
    if not stripped:
        return False
    try:
        parsed = json.loads(stripped, parse_constant=_reject_json_constant)
    except ValueError:
        return False
    if rf_type == "json_object":
        return isinstance(parsed, dict)
    if rf_type == "json_schema":
        js = response_format.get("json_schema")
        schema = js.get("schema") if isinstance(js, dict) else response_format.get("schema")
        return _validate_json_schema_value(parsed, schema, 0, schema) if isinstance(schema, dict) else True
    return True


def _assemble_tool_call_delta(store_by_idx: dict[int, dict[str, Any]], raw_tcs: Any, *, preserve_dict_args: bool = False) -> bool:
    """Accumulate OpenAI streamed `delta.tool_calls` fragments in index order."""
    if not isinstance(raw_tcs, list) or not raw_tcs:
        return False
    saw = False
    for pos, tc in enumerate(raw_tcs):
        if not isinstance(tc, dict):
            continue
        saw = True
        idx = tc.get("index") if _is_plain_int(tc.get("index")) else pos
        slot = store_by_idx.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
        if tc.get("id"):
            slot["id"] = str(tc["id"])
        if tc.get("type"):
            slot["type"] = str(tc["type"])
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        if fn.get("name"):
            slot["function"]["name"] += str(fn["name"])
        if fn.get("arguments") is not None:
            if isinstance(fn["arguments"], dict):
                slot["function"]["arguments"] = fn["arguments"] if preserve_dict_args else json.dumps(fn["arguments"], ensure_ascii=True)
            else:
                slot["function"]["arguments"] = str(slot["function"]["arguments"]) + str(fn["arguments"])
    return saw


def _tool_calls_are_valid(tool_calls: list[dict[str, Any]]) -> bool:
    if not tool_calls:
        return False
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict) or not str(fn.get("name") or "").strip():
            return False
        raw_args = fn.get("arguments", "")
        try:
            parsed = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args if isinstance(raw_args, dict) else None)
        except ValueError:
            return False
        if not isinstance(parsed, dict):
            return False
    return True


_HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9!#$%&'*+.^_`|~-]{1,64}$")


def _sanitize_text(value: Any, max_len: int = 160) -> str:
    if value is None:
        return ""
    return "".join(ch if 32 <= ord(ch) < 127 else " " for ch in str(value)).strip()[:max_len]


def _sanitize_header_value(value: Any, max_len: int = 160) -> str:
    return _sanitize_text(value, max_len).replace("\r", "").replace("\n", "")


def _sanitize_cascade(cascade: dict[str, Any]) -> dict[str, Any]:
    """Bound a cascade telemetry record to plain, finite, sanitised fields (strict JSON safe)."""
    out: dict[str, Any] = {}
    for key in _CASCADE_RECORD_KEYS:
        if key not in cascade:
            continue
        val = cascade[key]
        if key in ("tier", "reason"):
            out[key] = _sanitize_text(val, 64)
        elif key == "model":
            out[key] = _sanitize_text(val, 96)
        elif key == "escalated":
            out[key] = bool(val)
        elif key == "cost_saved_ratio":
            num = float(val) if _is_real_number(val) else 0.0
            out[key] = round(num, 6) if math.isfinite(num) else 0.0
        elif key == "attempts" and isinstance(val, list):
            out[key] = [
                {"tier": _sanitize_text(a.get("tier"), 64), "model": _sanitize_text(a.get("model"), 96), "node": _sanitize_text(a.get("node"), 64), "reason": _sanitize_text(a.get("reason"), 64), "escalated": bool(a.get("escalated"))}
                for a in val[:_CASCADE_MAX_TIERS] if isinstance(a, dict)
            ]
    return out


def _utc_iso(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if ts is None else ts))


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return round(s[idx], 2)


def _topology_has_serving(topo: dict[str, Any] | None) -> bool:
    nodes = topo.get("nodes") if isinstance(topo, dict) else None
    return isinstance(nodes, list) and any(
        isinstance(n, dict) and n.get("role") == "serving" and n.get("online") for n in nodes
    )


def _affinity_value(value: Any, max_len: int) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value[:max_len]
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    except (TypeError, ValueError):
        encoded = str(value)
    return encoded[:max_len]


def compute_prefix_hash(
    messages: list[dict[str, Any]] | None,
    *,
    system: Any = None,
    tools: Any = None,
) -> str:
    """Stable prefix hash over system + first user message + tools for KV-cache affinity."""
    parts: list[str] = []
    if system is not None and system != "":
        sys_s = _affinity_value(system, 8192)
        if sys_s:
            parts.append(f"system:{sys_s}")
    if messages and isinstance(messages, list):
        for msg in messages[:4]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").strip().lower()
            if role in ("system", "user"):
                parts.append(f"{role}:{_affinity_value(msg.get('content'), 4096)}")
                if role == "user":
                    break
    if tools is not None and tools != []:
        tools_s = _affinity_value(tools, 32768)
        if tools_s:
            parts.append(f"tools:{tools_s}")
    if not parts:
        return ""
    return hashlib.blake2b("\n".join(parts).encode("utf-8", "replace"), digest_size=12).hexdigest()


def _extract_openai_usage(usage: Any, prompt_toks: int = 0, comp_toks: int = 0, cached_toks: int = 0, *, overwrite: bool = False) -> tuple[int, int, int]:
    if not isinstance(usage, dict):
        return prompt_toks, comp_toks, cached_toks
    p = int(usage.get("prompt_tokens") or (0 if overwrite else prompt_toks))
    c = int(usage.get("completion_tokens") or (0 if overwrite else comp_toks))
    pd = usage.get("prompt_tokens_details")
    k = int(pd.get("cached_tokens") or (0 if overwrite else cached_toks)) if isinstance(pd, dict) else (0 if overwrite else cached_toks)
    return p, c, k


def _merge_anthropic_usage(usage: Any, state: dict[str, int]) -> None:
    """Fold Anthropic usage fields (including cache_read_input_tokens) into telemetry counters."""
    if not isinstance(usage, dict):
        return
    for src, dst in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"), ("cache_read_input_tokens", "cached_tokens")):
        val = usage.get(src)
        if _is_plain_int(val) and val >= 0:
            state[dst] = max(state.get(dst, 0), val)


def _capture_upstream_headers(resp: http.client.HTTPResponse) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in ("Content-Type", "anthropic-version", "anthropic-beta"):
        val = resp.getheader(name)
        if val:
            out[name.lower()] = _sanitize_text(val, 160)
    return out


def _anthropic_stop_reason(finish_reason: str | None) -> str:
    """Map an upstream OpenAI finish_reason to its Anthropic stop_reason verbatim-equivalent."""
    return _ANTHROPIC_STOP_REASON_BY_FINISH.get(str(finish_reason or "").strip().lower(), "end_turn")


def _anthropic_flat_text(content: Any) -> str:
    """Flatten an Anthropic content field (plain string or content-block list) to text."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(
        str(block["text"])
        for block in content
        if isinstance(block, dict) and isinstance(block.get("text"), str) and block.get("text")
    )


def anthropic_messages_to_openai(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Translate an Anthropic /v1/messages body into OpenAI chat messages for upstream mesh peers."""
    msgs: list[dict[str, Any]] = []
    sys_txt = _anthropic_flat_text(body.get("system"))
    if sys_txt:
        msgs.append({"role": "system", "content": sys_txt})
    raw = body.get("messages")
    if not isinstance(raw, list) or not raw:
        raise ValueError("messages must be a non-empty array")
    for m in raw:
        if not isinstance(m, dict):
            raise ValueError("each message must be an object")
        role = str(m.get("role") or "").strip().lower()
        if role not in ("user", "assistant"):
            raise ValueError("message roles must be user or assistant")
        raw_content = m.get("content")
        if not (isinstance(raw_content, list) and any(isinstance(b, dict) and b.get("type") in ("thinking", "tool_use", "tool_result") for b in raw_content)):
            msgs.append({"role": role, "content": _anthropic_flat_text(raw_content)})
            continue
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls_out: list[dict[str, Any]] = []
        tool_results_out: list[dict[str, Any]] = []
        for idx_b, block in enumerate(raw_content):
            if not isinstance(block, dict):
                continue
            btype = str(block.get("type") or "").strip().lower()
            if btype == "text" and isinstance(block.get("text"), str) and block["text"]:
                text_parts.append(block["text"])
            elif btype == "thinking" and isinstance(block.get("thinking"), str) and block["thinking"]:
                thinking_parts.append(block["thinking"])
            elif btype == "tool_use" and role == "assistant":
                inp = block.get("input")
                args_str = json.dumps(inp if inp is not None else {}, ensure_ascii=True) if not isinstance(inp, str) else inp
                tool_calls_out.append({
                    "id": str(block.get("id") or f"toolu_{idx_b}"),
                    "type": "function",
                    "function": {"name": str(block.get("name") or ""), "arguments": args_str},
                })
            elif btype == "tool_result" and role == "user":
                tool_results_out.append({
                    "role": "tool",
                    "tool_call_id": str(block.get("tool_use_id") or ""),
                    "content": _anthropic_flat_text(block.get("content")),
                })
        if role == "assistant":
            asst_msg: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts)}
            if thinking_parts:
                asst_msg["reasoning_content"] = "\n".join(thinking_parts)
            if tool_calls_out:
                asst_msg["tool_calls"] = tool_calls_out
            msgs.append(asst_msg)
        else:
            msgs.extend(tool_results_out)
            if text_parts or not tool_results_out:
                msgs.append({"role": "user", "content": "\n".join(text_parts)})
    return msgs


def anthropic_tools_to_openai(tools: Any) -> list[dict[str, Any]]:
    """Translate Anthropic `tools` definitions into OpenAI function-tool descriptors."""
    if not isinstance(tools, list):
        return []
    out: list[dict[str, Any]] = []
    for item in tools:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function" and isinstance(item.get("function"), dict):
            out.append(dict(item))
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        fn_obj: dict[str, Any] = {"name": name}
        if isinstance(item.get("description"), str) and item["description"]:
            fn_obj["description"] = item["description"]
        schema = item.get("input_schema")
        fn_obj["parameters"] = dict(schema) if isinstance(schema, dict) else {"type": "object", "properties": {}}
        out.append({"type": "function", "function": fn_obj})
    return out


class PriorityGate:
    """Thread-safe priority gate letting P0 interactive calls preempt queued P2 batch calls."""

    def __init__(self, max_concurrent: int = 8) -> None:
        self._max = max(1, int(max_concurrent))
        self._active = 0
        self._seq = itertools.count()
        self._waiters: list[tuple[int, int]] = []
        self._cond = threading.Condition()

    def acquire(self, priority: str = "P1", timeout_s: float = 30.0) -> bool:
        ticket = (PRIORITY_MAP.get(normalize_priority(priority), 1), next(self._seq))
        deadline = time.monotonic() + max(0.1, float(timeout_s))
        with self._cond:
            if self._active < self._max and not self._waiters:
                self._active += 1
                return True
            heapq.heappush(self._waiters, ticket)
            while True:
                if self._active < self._max and self._waiters and self._waiters[0] == ticket:
                    heapq.heappop(self._waiters)
                    self._active += 1
                    if self._active < self._max and self._waiters:
                        self._cond.notify_all()
                    return True
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    try:
                        self._waiters.remove(ticket)
                        heapq.heapify(self._waiters)
                    except ValueError:
                        pass
                    if self._active < self._max and self._waiters:
                        self._cond.notify_all()
                    return False
                self._cond.wait(timeout=rem)

    def release(self) -> None:
        with self._cond:
            if self._active > 0:
                self._active -= 1
            self._cond.notify_all()


class MeshTelemetryHub:
    """Thread-safe active/recent call ledger + bounded SSE pub/sub fan-out."""

    def __init__(self, maxlen: int = MAX_RECENT_CALLS) -> None:
        self._lock = threading.Lock()
        self._seq = itertools.count(1)
        self.active_calls: dict[str, dict[str, Any]] = {}
        self.recent_calls: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._subscribers: set[queue.Queue[tuple[str, dict[str, Any]]]] = set()
        self._ewma_tps: dict[str, float] = {}

    def subscribe(self, max_subscribers: int = MAX_SSE_SUBSCRIBERS) -> queue.Queue[tuple[str, dict[str, Any]]]:
        q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue(maxsize=64)
        with self._lock:
            if len(self._subscribers) >= max(1, int(max_subscribers)):
                raise RuntimeError("too_many_sse_subscribers")
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue[tuple[str, dict[str, Any]]]) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait((event_type, payload))
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait((event_type, payload))
                except queue.Full:
                    pass

    def start_call(
        self, *, route: str, node_id: str, node_name: str, model: str, priority: str = "P1",
        client: str = "ui", stream: bool = True, link_mode: str = "unknown", failover: str = "", prompt_preview: str = "",
    ) -> str:
        call_id = f"c-{int(time.time())}-{next(self._seq):04d}"
        rec: dict[str, Any] = {
            "call_id": call_id, "ts": _utc_iso(), "started_at": time.monotonic(),
            "route": _sanitize_text(route or "auto", 48), "node_id": _sanitize_text(node_id, 48),
            "node": _sanitize_text(node_name, 64), "model": _sanitize_text(model, 96),
            "priority": _sanitize_text(priority or "P1", 8), "client": _sanitize_text(client or "ui", 32),
            "stream": bool(stream), "link_mode": _sanitize_text(link_mode or "unknown", 24),
            "failover": _sanitize_text(failover, 96), "prompt_preview": _sanitize_text(prompt_preview, 96),
            "status": 0, "ttft_ms": None, "latency_ms": 0.0, "tok_per_sec": None,
            "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "error": "",
        }
        with self._lock:
            self.active_calls[call_id] = rec
            pub = {k: v for k, v in rec.items() if k != "started_at"}
        self.publish("call_start", pub)
        return call_id

    def finish_call(
        self, call_id: str, *, status: int = 200, node_id: str | None = None, node_name: str | None = None,
        model: str | None = None, link_mode: str | None = None, failover: str | None = None,
        ttft_ms: float | None = None, latency_ms: float | None = None, tok_per_sec: float | None = None,
        prompt_tokens: int = 0, completion_tokens: int = 0, cached_tokens: int = 0, error: str = "",
        cascade: dict[str, Any] | None = None, kloop_plan: dict[str, Any] | None = None, disagg_pd: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            rec = self.active_calls.pop(call_id, None)
            if rec is None:
                return None
            elapsed_ms = (time.monotonic() - float(rec.pop("started_at", time.monotonic()))) * 1000.0
            rec["status"] = int(status)
            for field, value, limit in (("node_id", node_id, 48), ("node", node_name, 64), ("model", model, 96), ("link_mode", link_mode, 24), ("failover", failover, 96)):
                if value is not None:
                    rec[field] = _sanitize_text(value, limit)
            for key, payload, sanitizer in (("cascade", cascade, _sanitize_cascade), ("kloop_plan", kloop_plan, _sanitize_kloop_plan), ("disagg_pd", disagg_pd, _sanitize_disagg_meta)):
                if isinstance(payload, dict):
                    rec[key] = sanitizer(payload)
            rec["ttft_ms"] = _opt_rounded(ttft_ms, 1) if ttft_ms is not None and math.isfinite(float(ttft_ms)) else None
            rec["latency_ms"] = round(float(latency_ms) if latency_ms is not None else elapsed_ms, 1)
            tps = _nonneg_float(tok_per_sec)
            rec["tok_per_sec"] = round(tps, 2) if tps is not None else None
            rec["prompt_tokens"], rec["completion_tokens"], rec["cached_tokens"] = max(0, int(prompt_tokens)), max(0, int(completion_tokens)), max(0, int(cached_tokens))
            rec["error"] = _sanitize_text(error, 160)
            self.recent_calls.appendleft(rec)
            if tps is not None and tps > 0 and rec["node_id"]:
                prev = self._ewma_tps.get(rec["node_id"])
                self._ewma_tps[rec["node_id"]] = tps if prev is None else (0.7 * prev + 0.3 * tps)
            pub = dict(rec)
        self.publish("call_done", pub)
        return pub

    def get_ewma_tps(self, node_id: str) -> float | None:
        with self._lock:
            val = self._ewma_tps.get(node_id)
            return round(val, 2) if val is not None else None

    def cascade_summary(self) -> dict[str, Any]:
        """SV-09 cascade telemetry over the recent-call window (calls, escalations, saved cost)."""
        with self._lock:
            recent = [c["cascade"] for c in self.recent_calls if isinstance(c.get("cascade"), dict)]
        escalations = sum(1 for c in recent if c.get("escalated"))
        saved = [
            float(c["cost_saved_ratio"])
            for c in recent
            if not c.get("escalated") and _is_real_number(c.get("cost_saved_ratio")) and math.isfinite(float(c["cost_saved_ratio"]))
        ]
        return {
            "calls": len(recent),
            "escalations": escalations,
            "avg_cost_saved_ratio": round(sum(saved) / len(saved), 4) if saved else 0.0,
        }

    def kpi_summary(self) -> dict[str, Any]:
        with self._lock:
            recent = list(self.recent_calls)
            active_n = len(self.active_calls)
            ewma_map = {k: round(v, 2) for k, v in self._ewma_tps.items()}
        ok_n = err_n = fo_n = p_tok = c_tok = k_tok = 0
        tps_vals: list[float] = []
        per_node: dict[str, list[float]] = {}
        for c in recent:
            st = int(c.get("status") or 0)
            if 200 <= st < 400:
                ok_n += 1
            elif st >= 400:
                err_n += 1
            if c.get("failover"):
                fo_n += 1
            p_tok += int(c.get("prompt_tokens") or 0)
            c_tok += int(c.get("completion_tokens") or 0)
            k_tok += int(c.get("cached_tokens") or 0)
            tv = c.get("tok_per_sec")
            if isinstance(tv, (int, float)) and tv > 0:
                fv = float(tv)
                tps_vals.append(fv)
                nid = str(c.get("node_id") or "")
                if nid:
                    per_node.setdefault(nid, []).append(fv)
        return {
            "active": active_n, "window_calls": len(recent), "ok": ok_n, "errors": err_n, "failovers": fo_n,
            "prompt_tokens": p_tok, "completion_tokens": c_tok, "cached_tokens": k_tok,
            "p50_tps": _percentile(tps_vals, 50), "latest_tps": round(tps_vals[0], 2) if tps_vals else None,
            "spark_tps": [round(v, 2) for v in reversed(tps_vals)][-SPARK_LEN:], "per_node_ewma_tps": ewma_map,
            "per_node_stats": {nid: {"p50_tps": _percentile(vals, 50), "p95_tps": _percentile(vals, 95), "count": len(vals)} for nid, vals in per_node.items()},
        }

    def snapshot_payload(self) -> dict[str, Any]:
        with self._lock:
            active = [{k: v for k, v in c.items() if k != "started_at"} for c in self.active_calls.values()]
            recent = list(self.recent_calls)
        return {"server_time": _utc_iso(), "active": active, "recent": recent, "totals": self.kpi_summary()}


class MeshRouter:
    """
    Smart SandRunes Fleet Router with KV-prefix affinity, slot/thermal/link scoring,
    priority queueing, persistent keep-alive pooling, circuit breakers, and live telemetry.
    """

    def __init__(
        self, *, hub: MeshTelemetryHub | None = None, circuit_base_ttl_s: float = CIRCUIT_BASE_TTL_S,
        max_concurrent: int = 8, control_state_path: Path | None = None, cascade_config_path: str | Path | None = None,
        kloop_adaptive: bool | None = None, disagg_pd: bool | None = None, disagg_min_chars: int | None = None,
        result_cache: bool | None = None, result_cache_max: int | None = None,
        result_cache_ttl_s: float | None = None, shared_prefix_n: bool | None = None,
    ) -> None:
        self.hub = hub if hub is not None else MeshTelemetryHub()
        self.pool = mesh.PinnedConnectionPool(idle_ttl_s=4.0, max_per_key=4, max_keys=64)
        self.gate = PriorityGate(max_concurrent=max_concurrent)
        self._lock, self._persist_lock = threading.Lock(), threading.Lock()
        self._circuit_base_ttl = max(1.0, float(circuit_base_ttl_s))
        self.disabled_nodes: set[str] = set()
        self.circuit_breakers: dict[str, dict[str, Any]] = {}
        self.route_overrides: dict[str, str] = {}
        self._prefix_affinity: OrderedDict[tuple[str, str], tuple[str, float]] = OrderedDict()
        # SV-02: per-key reuse counts (hot-prefix eviction protection) and per-node prefix-hit stats.
        self._prefix_key_hits: dict[tuple[str, str], int] = {}
        self._prefix_node_stats: OrderedDict[str, dict[str, int]] = OrderedDict()
        self._control_state_path = Path(control_state_path) if control_state_path is not None else None
        self._kloop_override, self._disagg_override, self._disagg_min_chars_override = kloop_adaptive, disagg_pd, disagg_min_chars
        self._kloop_stats: dict[str, Any] = {"calls": 0, "tier_counts": {"easy": 0, "medium": 0, "hard": 0}, "errors": 0}
        self._disagg_stats: dict[str, int] = {"evaluated": 0, "disaggregated": 0, "colocated": 0, "fallbacks": 0}
        self._result_cache_override, self._result_cache_max_override, self._result_cache_ttl_override = result_cache, result_cache_max, result_cache_ttl_s
        self._result_cache = BoundedResultCache(
            max_entries=int(result_cache_max) if result_cache_max is not None else RESULT_CACHE_DEFAULT_MAX,
            ttl_s=float(result_cache_ttl_s) if result_cache_ttl_s is not None else RESULT_CACHE_DEFAULT_TTL_S,
        )
        self._result_cache_errors = 0
        self._shared_prefix_n_override = shared_prefix_n
        self._shared_prefix_n_stats: dict[str, int] = {"calls": 0, "branches": 0, "errors": 0}
        # SV-09: optional cheap-first cascade tiers; fail closed on a missing/symlink/corrupt config.
        self.cascade_tiers: tuple[Any, ...] | None = None
        self.cascade_config_path: Path | None = self._load_cascade_tiers(cascade_config_path)
        if self._control_state_path is not None:
            self._load_control_state()

    def _flag_enabled(self, override: bool | None, env_name: str) -> bool:
        return bool(override) if override is not None else _env_flag_enabled(env_name)

    def _kloop_enabled(self) -> bool:
        return self._flag_enabled(self._kloop_override, _KLOOP_ENV)

    def _disagg_enabled(self) -> bool:
        return self._flag_enabled(self._disagg_override, _DISAGG_ENV)

    def _result_cache_enabled(self) -> bool:
        return self._flag_enabled(self._result_cache_override, _RESULT_CACHE_ENV)

    def _shared_prefix_n_enabled(self) -> bool:
        return self._flag_enabled(self._shared_prefix_n_override, _SHARED_PREFIX_N_ENV)

    def _configure_result_cache_from_env(self) -> bool:
        """Apply env/override bounds to the SV-10 cache; return False (fail closed) on invalid config."""
        if not self._result_cache_enabled():
            return False
        try:
            max_entries = (
                _parse_positive_int_env(_RESULT_CACHE_MAX_ENV, RESULT_CACHE_DEFAULT_MAX, RESULT_CACHE_MAX_CAP)
                if self._result_cache_max_override is None
                else max(1, min(int(self._result_cache_max_override), RESULT_CACHE_MAX_CAP))
            )
            ttl_s = (
                _parse_positive_float_env(_RESULT_CACHE_TTL_ENV, RESULT_CACHE_DEFAULT_TTL_S, RESULT_CACHE_MAX_TTL_S)
                if self._result_cache_ttl_override is None
                else max(0.001, min(float(self._result_cache_ttl_override), RESULT_CACHE_MAX_TTL_S))
            )
        except (ValueError, TypeError):
            with self._lock:
                self._result_cache_errors += 1
            return False
        self._result_cache.configure(max_entries=max_entries, ttl_s=ttl_s)
        return True

    def result_cache_stats(self) -> dict[str, Any]:
        """SV-10: snapshot of bounded deterministic result cache counters."""
        snap = self._result_cache.stats(enabled=self._result_cache_enabled())
        with self._lock:
            snap["errors"] = int(self._result_cache_errors)
        return snap

    def shared_prefix_n_stats(self) -> dict[str, Any]:
        """SV-07: snapshot of shared-prefix Best-of-N counters."""
        with self._lock:
            return {"enabled": self._shared_prefix_n_enabled(), **{k: int(v) for k, v in self._shared_prefix_n_stats.items()}}

    def result_cache_lookup(self, endpoint: str, body: dict[str, Any]) -> tuple[str | None, bytes | None]:
        """SV-10: check cache for eligible request; returns (cache_key_or_None, hit_bytes_or_None)."""
        if not self._configure_result_cache_from_env() or not is_result_cacheable(endpoint, body):
            return None, None
        try:
            key = compute_result_cache_key(endpoint, body)
        except (TypeError, ValueError):
            with self._lock:
                self._result_cache_errors += 1
            return None, None
        hit = self._result_cache.get(key)
        return (key, None) if hit is None else (key, hit[0])

    def result_cache_store(self, key: str | None, payload: bytes, *, model: str = "") -> None:
        """SV-10: store immutable serialized JSON bytes for a previous cache miss."""
        if key and self._result_cache_enabled():
            self._result_cache.put(key, payload, model=model)

    def kloop_stats(self) -> dict[str, Any]:
        """MO-08: snapshot of adaptive .kloop tier classification counters."""
        with self._lock:
            return {
                "enabled": self._kloop_enabled(),
                "calls": int(self._kloop_stats["calls"]),
                "tier_counts": dict(self._kloop_stats["tier_counts"]),
                "errors": int(self._kloop_stats["errors"]),
            }

    def disagg_stats(self) -> dict[str, Any]:
        """SV-03: snapshot of disaggregated prefill/decode routing counters."""
        with self._lock:
            return {"enabled": self._disagg_enabled(), **{k: int(v) for k, v in self._disagg_stats.items()}}

    def _inc_disagg_stat(self, key: str) -> None:
        with self._lock:
            self._disagg_stats[key] = int(self._disagg_stats.get(key, 0)) + 1

    # ------------------------------------------------------------------ shared peer HTTP helpers

    @staticmethod
    def _close_conn_resp(pool: Any, conn: http.client.HTTPConnection | None, resp: http.client.HTTPResponse | None) -> None:
        if resp is not None:
            try:
                resp.close()
            except OSError:
                pass
        if conn is not None:
            if pool is not None:
                pool.discard(conn)
            else:
                try:
                    conn.close()
                except OSError:
                    pass

    @staticmethod
    def _resolve_peer_auth(cand: dict[str, Any], saved_by_id: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        nid = str(cand.get("id") or cand.get("node_id") or "")
        pinned = mesh.resolve_and_pin_mesh_host(
            str(cand["host"]),
            int(cand["port"]),
            scheme=str(cand.get("scheme", "http")),
        )
        token = None
        sp = saved_by_id.get(nid)
        if sp and sp.get("token"):
            token, quarantined = mesh._token_allowed_for_pinned(sp, pinned)
            if quarantined:
                raise ValueError("saved bearer token quarantined due to IP/scheme mismatch")
        return pinned, token

    def _open_peer_post(
        self,
        *,
        cand: dict[str, Any],
        endpoint: str,
        raw_payload: bytes,
        saved_by_id: dict[str, Any],
        timeout_s: float,
        accept: str,
        extra_headers: dict[str, str] | None = None,
        pooled: bool = True,
    ) -> tuple[dict[str, Any], http.client.HTTPConnection, http.client.HTTPResponse]:
        """Resolve, pin, authenticate, and POST via keep-alive pool with a single stale-FIN retry."""
        pinned, token = self._resolve_peer_auth(cand, saved_by_id)
        headers = {
            "Content-Type": "application/json",
            "Accept": accept,
            "Content-Length": str(len(raw_payload)),
            "Connection": "keep-alive" if pooled else "close",
        }
        if extra_headers:
            for k, v in extra_headers.items():
                headers[_sanitize_text(k, 64)] = _sanitize_text(v, 160)
        if pinned["pinned_ip"] != pinned["host"]:
            headers["Host"] = pinned["host_header"]
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if not pooled:
            conn = mesh.open_connection_for_pinned(pinned, timeout_s=timeout_s)
            try:
                conn.request("POST", endpoint, body=raw_payload, headers=headers)
                resp = conn.getresponse()
                return pinned, conn, resp
            except Exception:
                self._close_conn_resp(None, conn, None)
                raise
        conn, from_pool = self.pool.acquire_ex(pinned, timeout_s=timeout_s)
        try:
            try:
                conn.request("POST", endpoint, body=raw_payload, headers=headers)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException):
                if not from_pool:
                    raise
                self.pool.discard(conn)
                conn = mesh.open_connection_for_pinned(pinned, timeout_s=timeout_s)
                from_pool = False
                conn.request("POST", endpoint, body=raw_payload, headers=headers)
                resp = conn.getresponse()
            return pinned, conn, resp
        except Exception:
            self._close_conn_resp(self.pool, conn, None)
            raise

    @staticmethod
    def _read_error_body(resp: http.client.HTTPResponse, conn: http.client.HTTPConnection, limit: int) -> bytes:
        has_body = bool(resp.chunked) or (resp.length is not None and resp.length > 0)
        if not has_body:
            return b""
        if conn.sock is not None:
            try:
                conn.sock.settimeout(1.0)
            except OSError:
                pass
        try:
            return resp.read(limit)
        except (OSError, http.client.HTTPException):
            return b""

    @staticmethod
    def _set_rem_timeout(conn: http.client.HTTPConnection, deadline: float, timeout_s: float) -> None:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise OSError("stream deadline exceeded")
        if conn.sock is not None:
            try:
                conn.sock.settimeout(min(float(timeout_s), max(0.05, rem)))
            except OSError:
                pass

    @classmethod
    def _iter_sse_lines(
        cls,
        resp: http.client.HTTPResponse,
        conn: http.client.HTTPConnection,
        deadline: float,
        timeout_s: float,
        byte_cap: int,
    ) -> Iterator[bytes]:
        total = 0
        while True:
            cls._set_rem_timeout(conn, deadline, timeout_s)
            line = resp.readline(65536)
            if not line:
                break
            total += len(line)
            if total > byte_cap:
                raise OSError("stream byte limit exceeded")
            yield line

    @classmethod
    def _read_bounded_body(
        cls, resp: http.client.HTTPResponse, conn: http.client.HTTPConnection,
        deadline: float | None, timeout_s: float, byte_cap: int,
        chunk_size: int = 65536, on_chunk: Callable[[bytes], None] | None = None,
        limit_msg: str = "stream byte limit exceeded",
    ) -> bytes:
        buf = bytearray()
        total = 0
        while True:
            if deadline is not None:
                cls._set_rem_timeout(conn, deadline, timeout_s)
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            total += len(chunk)
            if total > byte_cap:
                raise OSError(limit_msg)
            if on_chunk is not None:
                on_chunk(chunk)
            else:
                buf.extend(chunk)
        return bytes(buf)

    def _prepare_routed_candidates(
        self, *, nodes: list[dict[str, Any]], requested_model: str, route: str, priority: str,
        timeout_s: float, trusted_only: bool, messages: list[dict[str, Any]] | None = None,
        prefix_hash: str | None = None, exclude_utility: bool = True,
        no_node_msg: str = "no healthy serving mesh nodes available", gate_timeout_cap: float = 30.0,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        trusted_nodes = [n for n in nodes if mesh.is_trusted_mesh_node(n)] if trusted_only else nodes
        candidates = self.select_candidates(trusted_nodes, messages=messages, requested_model=requested_model, route=route, prefix_hash=prefix_hash, exclude_utility=exclude_utility)
        if not candidates:
            raise RuntimeError(no_node_msg)
        if not self.gate.acquire(priority=priority, timeout_s=min(timeout_s, gate_timeout_cap)):
            raise RuntimeError("router concurrency queue timed out")
        return trusted_nodes, candidates

    @staticmethod
    def _stage_headers(kloop_plan: dict[str, Any] | None, is_disagg_stage2: bool, disagg_ctx: dict[str, Any] | None) -> dict[str, str]:
        hdrs: dict[str, str] = {}
        if kloop_plan is not None:
            hdrs["X-Sandrune-Kloop-Plan"] = _sanitize_text(kloop_plan.get("plan_name"), 32)
        if is_disagg_stage2 and disagg_ctx is not None:
            hdrs.update({"X-Sandrune-Disagg-Stage": "decode", "X-Sandrune-Prefill-Node": _sanitize_text(disagg_ctx["prefill_node"], 64), "X-Sandrune-Prefill-Ms": f"{float(disagg_ctx['prefill_ms']):.2f}"})
        return hdrs

    def _build_disagg_meta(self, disagg_ctx: dict[str, Any], *, prefill_ms: float, decode_ms: float | None = None, slot_transfer: bool | None = None) -> dict[str, Any]:
        receipt = disagg_ctx["receipt"]
        return {
            "mode": "disaggregated",
            "prefill_node": disagg_ctx["prefill_node"], "prefill_node_id": disagg_ctx["prefill_node_id"],
            "decode_node": disagg_ctx["decode_node"], "decode_node_id": disagg_ctx["decode_node_id"],
            "prefill_ms": round(float(prefill_ms), 2) if decode_ms is not None else prefill_ms,
            **({"decode_ms": round(float(decode_ms), 2)} if decode_ms is not None else {}),
            "transfer_kv_dtype": receipt["transfer_kv_dtype"], "kv_transfer_bytes": receipt["kv_transfer_bytes"],
            "est_speedup": receipt["speedup_vs_colocated"],
            "slot_transfer": bool(disagg_ctx["slot_transfer"] if slot_transfer is None else slot_transfer),
        }

    # ------------------------------------------------------------------ MO-08 / SV-03

    def _evaluate_kloop_plan(self, prompt_text: str) -> dict[str, Any] | None:
        """MO-08: classify prompt text into a .kloop tier when SANDRUNE_ROUTER_KLOOP_ADAPTIVE=1."""
        if not self._kloop_enabled():
            return None
        mod = _kloop_module()
        if mod is None:
            with self._lock:
                self._kloop_stats["errors"] += 1
            return None
        t0 = time.monotonic()
        try:
            feats = _classify_kloop_prompt(prompt_text)
            plan = mod.select_kloop_plan(feats, plans=3)
        except Exception:
            with self._lock:
                self._kloop_stats["errors"] += 1
            return None
        tier = str(plan.plan_name)
        with self._lock:
            self._kloop_stats["calls"] += 1
            self._kloop_stats["tier_counts"][tier] = int(self._kloop_stats["tier_counts"].get(tier, 0)) + 1
        return {
            "plan_name": tier, "plan_index": int(plan.plan_index), "pass_spec": str(plan.pass_spec),
            "loop_passes": int(plan.loop_passes), "score": int(plan.score), "task_class": feats["task_class"],
            "prompt_tokens": int(feats["prompt_tokens"]), "latency_ms": round((time.monotonic() - t0) * 1000.0, 3),
        }

    def _plan_disagg_pd(self, candidates: list[dict[str, Any]], prompt_text: str, body: dict[str, Any]) -> dict[str, Any] | None:
        """SV-03: ask disagg_pd whether disaggregated P/D beats colocated over the link."""
        if not self._disagg_enabled():
            return None
        try:
            min_chars = int(self._disagg_min_chars_override) if self._disagg_min_chars_override is not None else _parse_disagg_min_chars()
            if min_chars < 1:
                raise ValueError("disagg_min_chars must be >= 1")
        except ValueError:
            self._inc_disagg_stat("fallbacks")
            return None
        if len(prompt_text) <= min_chars:
            return None
        by_id = {nid: c for c in candidates if (nid := str(c.get("id") or c.get("node_id") or "").strip())}
        if len(by_id) < 2:
            return None
        mod = _disagg_module()
        if mod is None:
            self._inc_disagg_stat("fallbacks")
            return None
        self._inc_disagg_stat("evaluated")
        try:
            compute_nodes = [_node_to_compute_node(mod, node, self.hub.get_ewma_tps(nid)) for nid, node in by_id.items()]
            raw_gen = body.get("max_tokens")
            gen_tokens = raw_gen if _is_plain_int(raw_gen) and raw_gen > 0 else _DISAGG_DEFAULT_GEN_TOKENS
            kv_bpt = _positive_float(body.get("kv_bytes_per_token_f16")) or _DISAGG_DEFAULT_KV_BYTES_PER_TOK_F16
            shared_dtypes = set.intersection(*(set(cn.kv_dtypes_supported) for cn in compute_nodes))
            if not shared_dtypes:
                self._inc_disagg_stat("colocated")
                return None
            xfer_dtype = "q8_0" if "q8_0" in shared_dtypes else sorted(shared_dtypes)[0]
            req = mod.PrefillDecodeRequest(prompt_tokens=estimate_prompt_tokens(prompt_text), expected_gen_tokens=gen_tokens, kv_bytes_per_token_f16=kv_bpt, preferred_kv_dtype=xfer_dtype)
            receipt = mod.plan_prefill_decode_split(compute_nodes, req, transfer_kv_dtype=xfer_dtype)
        except (ValueError, RuntimeError, OverflowError):
            self._inc_disagg_stat("fallbacks")
            return None
        if receipt.get("mode") != "disaggregated":
            self._inc_disagg_stat("colocated")
            return None
        p_nid, d_nid = str(receipt.get("prefill_node") or ""), str(receipt.get("decode_node") or "")
        if not p_nid or not d_nid or p_nid == d_nid or p_nid not in by_id or d_nid not in by_id:
            self._inc_disagg_stat("fallbacks")
            return None
        return {"prefill_node": by_id[p_nid], "decode_node": by_id[d_nid], "receipt": receipt}

    def _try_slot_kv_transfer(self, *, p_cand: dict[str, Any], d_cand: dict[str, Any], saved_by_id: dict[str, Any], call_id: str, timeout_s: float) -> bool:
        """Best-effort llama-server /slots/{id}?action=save -> restore KV handoff."""
        if not (p_cand.get("slot_state_api") and d_cand.get("slot_state_api")):
            return False
        p_slot = p_cand.get("prefill_slot_id", 0) if _is_plain_int(p_cand.get("prefill_slot_id", 0)) and p_cand.get("prefill_slot_id", 0) >= 0 else 0
        d_slot = d_cand.get("decode_slot_id", 0) if _is_plain_int(d_cand.get("decode_slot_id", 0)) and d_cand.get("decode_slot_id", 0) >= 0 else 0
        payload = json.dumps({"filename": f"sr_{hashlib.sha256(call_id.encode('utf-8')).hexdigest()[:16]}.kv"}, ensure_ascii=True).encode("utf-8")
        slot_timeout = min(float(timeout_s), _DISAGG_SLOT_TIMEOUT_S)

        def _post_slot(cand: dict[str, Any], path: str) -> bool:
            conn: http.client.HTTPConnection | None = None
            resp: http.client.HTTPResponse | None = None
            try:
                _pinned, conn, resp = self._open_peer_post(cand=cand, endpoint=path, raw_payload=payload, saved_by_id=saved_by_id, timeout_s=slot_timeout, accept="application/json", pooled=False)
                ok = 200 <= resp.status < 300
                try:
                    resp.read(4096)
                except (OSError, http.client.HTTPException):
                    pass
                return ok
            except (OSError, http.client.HTTPException, ValueError, KeyError):
                return False
            finally:
                self._close_conn_resp(None, conn, resp)

        return _post_slot(p_cand, f"/slots/{p_slot}?action=save") and _post_slot(d_cand, f"/slots/{d_slot}?action=restore")

    def _execute_disagg_stage1_prefill(
        self, *, endpoint: str, p_cand: dict[str, Any], d_cand: dict[str, Any], body: dict[str, Any],
        model_use: str, saved_by_id: dict[str, Any], kloop_plan: dict[str, Any] | None, call_id: str, timeout_s: float,
    ) -> dict[str, Any]:
        """SV-03 Stage 1: warm the prompt KV cache on the prefill peer (max_tokens=1, cache_prompt=True)."""
        stage1_timeout = min(float(timeout_s), _DISAGG_STAGE1_TIMEOUT_S)
        raw_payload = json.dumps({**body, "model": model_use, "max_tokens": 1, "stream": False, "cache_prompt": True}, ensure_ascii=True).encode("utf-8")
        extra = {"X-Sandrune-Disagg-Stage": "prefill", **({"X-Sandrune-Kloop-Plan": _sanitize_text(kloop_plan.get("plan_name"), 32)} if kloop_plan is not None else {})}
        t_p0 = time.monotonic()
        conn: http.client.HTTPConnection | None = None
        resp: http.client.HTTPResponse | None = None
        try:
            pinned, conn, resp = self._open_peer_post(cand=p_cand, endpoint=endpoint, raw_payload=raw_payload, saved_by_id=saved_by_id, timeout_s=stage1_timeout, accept="application/json", extra_headers=extra)
            if resp.status >= 400:
                code = resp.status
                resp.close()
                resp = None
                raise OSError(f"prefill peer HTTP {code}")
            raw_resp = resp.read(MAX_ERROR_BODY_BYTES)
            mesh.drain_and_release_pooled_conn(self.pool, pinned, conn, resp, reusable=True)
            conn = resp = None
        finally:
            self._close_conn_resp(self.pool, conn, resp)
        prefill_ms = (time.monotonic() - t_p0) * 1000.0
        prompt_toks = cached_toks = 0
        try:
            parsed = json.loads(raw_resp.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            parsed = None
        if isinstance(parsed, dict):
            prompt_toks, _c, cached_toks = _extract_openai_usage(parsed.get("usage"), overwrite=True)
            prompt_toks, cached_toks = max(0, prompt_toks), max(0, cached_toks)
        slot_ok = self._try_slot_kv_transfer(p_cand=p_cand, d_cand=d_cand, saved_by_id=saved_by_id, call_id=call_id, timeout_s=stage1_timeout)
        return {"prefill_ms": prefill_ms, "prompt_tokens": prompt_toks, "cached_tokens": cached_toks, "slot_transfer": slot_ok}

    def _run_disagg_prefill(
        self, *, endpoint: str, candidates: list[dict[str, Any]], prompt_text: str, body: dict[str, Any],
        model: str, saved_by_id: dict[str, Any], prefix_hash: str, kloop_plan: dict[str, Any] | None,
        route: str, priority: str, client: str, prompt_preview: str, timeout_s: float,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None, str]:
        """Run optional SV-03 Stage 1 prefill; returns (reordered_candidates, disagg_ctx, last_err)."""
        disagg_plan = self._plan_disagg_pd(candidates, prompt_text, body)
        if disagg_plan is None:
            return candidates, None, ""
        p_cand, d_cand = disagg_plan["prefill_node"], disagg_plan["decode_node"]
        p_nid, d_nid = str(p_cand.get("id") or p_cand.get("node_id") or ""), str(d_cand.get("id") or d_cand.get("node_id") or "")
        p_name, d_name = str(p_cand.get("name") or p_cand.get("host") or ""), str(d_cand.get("name") or d_cand.get("host") or "")
        p_model = model if model and model != "auto" else (p_cand.get("active_model") or "local")
        p_call_id = self.hub.start_call(route=route, node_id=p_nid, node_name=p_name, model=p_model, priority=priority, client=client, stream=False, link_mode=str(p_cand.get("link_mode") or "unknown"), prompt_preview=prompt_preview)
        try:
            s1 = self._execute_disagg_stage1_prefill(endpoint=endpoint, p_cand=p_cand, d_cand=d_cand, body=body, model_use=p_model, saved_by_id=saved_by_id, kloop_plan=kloop_plan, call_id=p_call_id, timeout_s=timeout_s)
            self.record_success(p_nid, prefix_hash=prefix_hash, model=p_model, prefix_hit=False)
            disagg_ctx = {
                "prefill_node": p_name, "prefill_node_id": p_nid, "decode_node": d_name, "decode_node_id": d_nid,
                "prefill_ms": s1["prefill_ms"], "prefill_prompt_tokens": s1["prompt_tokens"],
                "prefill_cached_tokens": s1["cached_tokens"], "slot_transfer": s1["slot_transfer"], "receipt": disagg_plan["receipt"],
            }
            self.hub.finish_call(p_call_id, status=200, latency_ms=s1["prefill_ms"], prompt_tokens=s1["prompt_tokens"], cached_tokens=s1["cached_tokens"], kloop_plan=kloop_plan, disagg_pd=self._build_disagg_meta(disagg_ctx, prefill_ms=s1["prefill_ms"]))
            return [d_cand] + [c for c in candidates if str(c.get("id") or c.get("node_id") or "") != d_nid], disagg_ctx, ""
        except (OSError, http.client.HTTPException, ValueError, RuntimeError) as exc:
            last_err = _sanitize_text(exc, 120)
            self.record_failure(p_nid, last_err)
            self._inc_disagg_stat("fallbacks")
            self.hub.finish_call(p_call_id, status=502, error=last_err, kloop_plan=kloop_plan)
            # Fail closed cleanly to colocated routing, preferring the decode peer over the failed prefill peer.
            return [d_cand] + [c for c in candidates if str(c.get("id") or c.get("node_id") or "") not in (d_nid, p_nid)] + [p_cand], None, last_err

    # ------------------------------------------------------------------ state / control / scoring

    def _load_cascade_tiers(self, cascade_config_path: str | Path | None) -> Path | None:
        """Resolve and load cascade tiers (explicit path, else SANDRUNE_CASCADE_CONFIG); None when unset."""
        raw: Any = cascade_config_path if cascade_config_path is not None else (os.environ.get(_CASCADE_ENV) or "").strip() or None
        if raw is None:
            return None
        if not isinstance(raw, (str, os.PathLike)) or not str(raw).strip():
            raise ValueError("cascade_config_path must be a non-empty path")
        path = Path(str(raw))
        abs_path = path.absolute()
        # Walk every path component without following symlinks to reject symlinked ancestors or leaf.
        cur = Path(abs_path.anchor)
        for part in abs_path.parts[1:]:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"cascade config must not traverse a symlink: {cur}")
        try:
            fd = os.open(str(abs_path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        except OSError as exc:
            raise ValueError(f"cascade config not found or unreadable ({path}): {exc}") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"cascade config must be a regular file: {path}")
            if st.st_size > _CASCADE_CONFIG_MAX_BYTES:
                raise ValueError(f"cascade config exceeds {_CASCADE_CONFIG_MAX_BYTES} bytes: {path}")
            with os.fdopen(fd, "rb") as fh:
                fd = -1
                raw_bytes = fh.read(_CASCADE_CONFIG_MAX_BYTES + 1)
        except OSError as exc:
            raise ValueError(f"invalid cascade config {path}: {exc}") from exc
        finally:
            if fd >= 0:
                os.close(fd)
        if len(raw_bytes) > _CASCADE_CONFIG_MAX_BYTES:
            raise ValueError(f"cascade config exceeds {_CASCADE_CONFIG_MAX_BYTES} bytes: {path}")
        mod = _cascade_module()
        if mod is None:
            raise RuntimeError("SandRunes cascade router module unavailable")
        try:
            data = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_json_constant, object_pairs_hook=_reject_duplicate_json_keys)
            tiers = _cascade_tiers_from_list(mod, data)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ValueError(f"invalid cascade config {path}: {exc}") from exc
        self.cascade_tiers = tuple(tiers)
        return path

    def _load_control_state(self) -> None:
        if self._control_state_path is None:
            return
        try:
            with open(self._control_state_path, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
        except (OSError, ValueError):
            return
        if not isinstance(saved, dict):
            return
        if isinstance(saved.get("disabled_nodes"), list):
            self.disabled_nodes = set(list(dict.fromkeys(_sanitize_text(x, 64) for x in saved["disabled_nodes"] if isinstance(x, str) and _sanitize_text(x, 64)))[:MAX_CONTROL_ENTRIES])
        if isinstance(saved.get("route_overrides"), dict):
            pairs = [(_sanitize_text(k, 32).lower(), _sanitize_text(v, 64)) for k, v in saved["route_overrides"].items() if isinstance(k, str) and isinstance(v, str)]
            self.route_overrides = dict([(k, v) for k, v in pairs if k and v][:MAX_CONTROL_ENTRIES])

    def _persist_control_state(self) -> None:
        if self._control_state_path is None:
            return
        with self._persist_lock:
            with self._lock:
                payload = {"disabled_nodes": sorted(self.disabled_nodes), "route_overrides": dict(self.route_overrides)}
            try:
                sandrune_common.atomic_write_json(self._control_state_path, payload, mode=0o600, refuse_symlink=True)
            except (OSError, ValueError) as exc:
                print(f"WARN: could not persist mesh control state to {self._control_state_path}: {exc}", file=sys.stderr)

    def control_state(self) -> dict[str, Any]:
        now = time.monotonic()
        # Non-reentrant self._lock: gather nested snapshots before acquiring it.
        prefix_cache, kloop, disagg = self.prefix_cache_state(), self.kloop_stats(), self.disagg_stats()
        rc, spn = self.result_cache_stats(), self.shared_prefix_n_stats()
        with self._lock:
            cb_out = {nid: {**cb, "half_open": now >= float(cb.get("until", 0.0)), "remaining_s": round(max(0.0, float(cb.get("until", 0.0)) - now), 1)} for nid, cb in self.circuit_breakers.items()}
            return {
                "disabled_nodes": sorted(self.disabled_nodes), "circuit_breakers": cb_out,
                "route_overrides": dict(self.route_overrides), "circuit_ttl_s": self._circuit_base_ttl,
                "prefix_cache": prefix_cache, "kloop_adaptive": kloop, "disagg_pd": disagg,
                "result_cache": rc, "result_cache_hits": rc["hits"], "result_cache_misses": rc["misses"],
                "shared_prefix_n": spn, "shared_prefix_n_calls": spn["calls"], "shared_prefix_n_branches": spn["branches"],
                "cascade": {"configured": self.cascade_tiers is not None, "config_path": str(self.cascade_config_path) if self.cascade_config_path else None, "tiers": [t.name for t in self.cascade_tiers] if self.cascade_tiers else []},
            }

    def record_failure(self, node_id: str, error: str) -> None:
        if not node_id:
            return
        now = time.monotonic()
        with self._lock:
            prev = self.circuit_breakers.get(node_id)
            failures = (int(prev["failures"]) + 1) if prev else 1
            ttl = min(CIRCUIT_MAX_TTL_S, self._circuit_base_ttl * (2 ** min(failures - 1, 2)))
            self.circuit_breakers[node_id] = {
                "opened_at": now,
                "until": now + ttl,
                "failures": failures,
                "last_error": _sanitize_text(error, 120),
            }
        self.hub.publish("control", self.control_state())

    def _evict_prefix_entries_locked(self) -> None:
        while len(self._prefix_affinity) > PREFIX_CACHE_MAX:
            victim: tuple[str, str] | None = None
            for idx, key in enumerate(self._prefix_affinity):
                if idx >= PREFIX_EVICT_SCAN_WINDOW:
                    break
                if self._prefix_key_hits.get(key, 0) < HOT_PREFIX_MIN_HITS:
                    victim = key
                    break
            if victim is None:
                victim = next(iter(self._prefix_affinity))
            self._prefix_affinity.pop(victim, None)
            self._prefix_key_hits.pop(victim, None)

    def _record_prefix_node_stats_locked(self, node_id: str, prefix_hit: bool) -> None:
        if not node_id:
            return
        stats = self._prefix_node_stats.get(node_id)
        if stats is None:
            stats = {"hits": 0, "routes": 0}
            self._prefix_node_stats[node_id] = stats
        self._prefix_node_stats.move_to_end(node_id)
        stats["routes"] = min(2**31 - 1, stats["routes"] + 1)
        if prefix_hit:
            stats["hits"] = min(2**31 - 1, stats["hits"] + 1)
        while len(self._prefix_node_stats) > MAX_CONTROL_ENTRIES:
            self._prefix_node_stats.popitem(last=False)

    def record_success(self, node_id: str, prefix_hash: str = "", model: str = "", prefix_hit: bool = False) -> None:
        """Clear the circuit for node_id and warm prefix affinity."""
        if type(prefix_hit) is not bool:
            raise ValueError("prefix_hit must be a bool")
        changed = False
        now = time.monotonic()
        with self._lock:
            if node_id in self.circuit_breakers:
                self.circuit_breakers.pop(node_id, None)
                changed = True
            if prefix_hash:
                # Store the exact-model key and generic bucket so "auto"/"local"/"" hit warm nodes.
                model_key = _normalize_affinity_model(model)
                keys = [(prefix_hash, model_key)]
                if model_key:
                    keys.append((prefix_hash, ""))
                for key in keys:
                    self._prefix_key_hits[key] = min(255, self._prefix_key_hits.get(key, 0) + 1)
                    self._prefix_affinity[key] = (node_id, now)
                    self._prefix_affinity.move_to_end(key)
                self._evict_prefix_entries_locked()
            self._record_prefix_node_stats_locked(node_id, prefix_hit)
        if changed:
            self.hub.publish("control", self.control_state())

    def lookup_prefix_node(self, prefix_hash: str, model: str = "") -> str | None:
        if not prefix_hash:
            return None
        key = (prefix_hash, _normalize_affinity_model(model))
        now = time.monotonic()
        with self._lock:
            entry = self._prefix_affinity.get(key)
            if entry is None:
                return None
            nid, ts = entry
            if (now - ts) > PREFIX_CACHE_TTL_S:
                self._prefix_affinity.pop(key, None)
                self._prefix_key_hits.pop(key, None)
                return None
            self._prefix_affinity.move_to_end(key)
            return nid

    def prefix_cache_state(self) -> dict[str, Any]:
        """SV-02: bounded snapshot of prefix-affinity reuse for operators and tests."""
        with self._lock:
            hits, entries = dict(self._prefix_key_hits), len(self._prefix_affinity)
            per_node = {nid: dict(stats) for nid, stats in self._prefix_node_stats.items()}
        return {
            "entries": entries, "max_entries": PREFIX_CACHE_MAX,
            "hot_entries": sum(1 for n in hits.values() if n >= HOT_PREFIX_MIN_HITS),
            "hot_key_hits": sum(n for n in hits.values() if n >= HOT_PREFIX_MIN_HITS),
            "total_hits": sum(hits.values()), "hot_min_hits": HOT_PREFIX_MIN_HITS, "per_node": per_node,
        }

    def _prefix_reuse_ratio_locked(self, node_id: str) -> float | None:
        stats = self._prefix_node_stats.get(node_id)
        if not stats or stats["routes"] < PREFIX_REUSE_MIN_SAMPLES:
            return None
        return stats["hits"] / stats["routes"]

    def apply_control(self, payload: dict[str, Any]) -> dict[str, Any]:
        action = str(payload.get("action") or "").strip().lower()
        with self._lock:
            if action == "drain":
                nid = _sanitize_text(payload.get("node_id") or "", 64)
                if not nid:
                    raise ValueError("node_id is required for drain")
                if bool(payload.get("disabled", True)):
                    if nid not in self.disabled_nodes and len(self.disabled_nodes) >= MAX_CONTROL_ENTRIES:
                        raise ValueError(f"disabled_nodes limit exceeded (max {MAX_CONTROL_ENTRIES})")
                    self.disabled_nodes.add(nid)
                else:
                    self.disabled_nodes.discard(nid)
            elif action == "clear_circuit":
                nid = _sanitize_text(payload.get("node_id") or "all", 64)
                if nid == "all":
                    self.circuit_breakers.clear()
                else:
                    self.circuit_breakers.pop(nid, None)
            elif action == "set_override":
                route = _sanitize_text(payload.get("route") or "default", 32).lower()
                target = str(payload.get("target") or "auto").strip()
                if not route:
                    raise ValueError("route must not be empty")
                if target in ("", "auto", "none"):
                    self.route_overrides.pop(route, None)
                else:
                    if route not in self.route_overrides and len(self.route_overrides) >= MAX_CONTROL_ENTRIES:
                        raise ValueError(f"route_overrides limit exceeded (max {MAX_CONTROL_ENTRIES})")
                    self.route_overrides[route] = _sanitize_text(target, 64)
            elif action == "reset_overrides":
                self.disabled_nodes.clear()
                self.circuit_breakers.clear()
                self.route_overrides.clear()
            else:
                raise ValueError(f"unknown router control action: {action!r}")
        self._persist_control_state()
        state = self.control_state()
        self.hub.publish("control", state)
        return {"ok": True, "action": action, "control": state}

    def score_candidate(self, node: dict[str, Any], *, prefix_node_id: str | None = None, requested_model: str = "", now: float | None = None) -> float | None:
        """Score an eligible serving node; return None if it must be excluded."""
        ts = time.monotonic() if now is None else now
        if str(node.get("role") or "") != "serving" or node.get("status") != "online" or not node.get("online"):
            return None
        nid, alt_nid = str(node.get("id") or node.get("node_id") or ""), str(node.get("node_id") or "")
        ids = list(dict.fromkeys(i for i in (nid, alt_nid) if i))
        with self._lock:
            if any(i in self.disabled_nodes for i in ids):
                return None
            half_open = False
            for i in ids:
                cb = self.circuit_breakers.get(i)
                if cb is not None:
                    if ts < float(cb.get("until", 0.0)):
                        return None
                    half_open = True
        t_c, t_abt = node.get("thermal_c"), node.get("thermal_abort_c")
        if _is_real_number(t_c) and _is_real_number(t_abt) and t_c >= t_abt:
            return None
        score = 50.0 - (10.0 if half_open else 0.0)
        req_m = requested_model.strip().lower()
        if req_m and req_m not in _PLACEHOLDER_MODELS:
            mr = _node_model_match_rank(node, req_m)
            score += 40.0 if mr == 2 else 20.0 if mr == 1 else 0.0
        slots_tot, slots_busy = int(node.get("slots_total") or 0), int(node.get("slots_busy") or 0)
        has_free_slot = True
        if slots_tot > 0:
            free = max(0, slots_tot - slots_busy)
            has_free_slot = free > 0
            score += 25.0 * (free / slots_tot) if has_free_slot else -40.0
        t_rej = node.get("thermal_reject_c")
        is_warm_hot = _is_real_number(t_c) and _is_real_number(t_rej) and t_c >= t_rej
        score -= 30.0 if is_warm_hot else 0.0
        if prefix_node_id and prefix_node_id in ids and has_free_slot and not is_warm_hot:
            score += 35.0
        ewma = self.hub.get_ewma_tps(nid)
        if ewma is not None and ewma > 0:
            score += min(20.0, ewma / 4.0)
        with self._lock:
            reuse = self._prefix_reuse_ratio_locked(nid)
        if reuse is not None and reuse > 0:
            score += PREFIX_REUSE_WEIGHT * reuse
        transport, link_mode = str(node.get("transport") or "lan").lower(), str(node.get("link_mode") or "unknown").lower()
        if transport == "loopback" or node.get("is_local"):
            score += 10.0
        elif link_mode.startswith("relay:"):
            score -= 25.0
        elif link_mode in ("direct", "self") or transport == "lan":
            score += 6.0
        lat = _nonneg_float(node.get("latency_ms"))
        return round(score - (min(15.0, lat / 25.0) if lat is not None else 0.0), 3)

    def select_candidates(
        self, nodes: list[dict[str, Any]], *, messages: list[dict[str, Any]] | None = None,
        requested_model: str = "", route: str = "default", prefix_hash: str | None = None,
        system: Any = None, tools: Any = None, exclude_utility: bool = True,
    ) -> list[dict[str, Any]]:
        if prefix_hash is None:
            prefix_hash = compute_prefix_hash(messages, system=system, tools=tools)
        prefix_nid, now = self.lookup_prefix_node(prefix_hash, requested_model), time.monotonic()
        with self._lock:
            override_target = self.route_overrides.get(route.lower()) or self.route_overrides.get("default")
        req_m = requested_model.strip().lower()
        explicit_model = bool(req_m and req_m not in _PLACEHOLDER_MODELS)
        util_tokens = ("d1-", "d1_", "reranker", "bge-reranker", "compaction")
        scored: list[tuple[float, dict[str, Any]]] = []
        for node in nodes:
            if exclude_utility and not explicit_model:
                if node.get("chat_eligible") is False or node.get("is_utility") is True or str(node.get("role_tag") or node.get("utility_role") or "").strip().lower() in _UTILITY_ROLE_TAGS:
                    continue
                n_low, a_low = str(node.get("name") or "").strip().lower(), str(node.get("active_model") or "").strip().lower()
                m_list = [str(m).strip().lower() for m in (node.get("models") or []) if m]
                if any(tok in n_low or tok in a_low for tok in util_tokens) or (m_list and all(any(tok in m for tok in util_tokens) for m in m_list)):
                    continue
            sc = self.score_candidate(node, prefix_node_id=prefix_nid, requested_model=requested_model, now=now)
            if sc is None:
                continue
            ids = {str(v) for v in (node.get("id"), node.get("node_id")) if v}
            if override_target and (override_target in ids or str(node.get("name") or "") == override_target) and (not explicit_model or _node_model_match_rank(node, req_m) > 0):
                sc += 1000.0
            scored.append((sc, node))
        if explicit_model:
            exact = [pair for pair in scored if _node_model_match_rank(pair[1], req_m) == 2]
            partial = [pair for pair in scored if _node_model_match_rank(pair[1], req_m) == 1]
            # Fail closed: never route an explicit model request to an unrelated model.
            scored = exact or partial
        scored.sort(key=lambda pair: -pair[0])
        return [n for _, n in scored]

    # ------------------------------------------------------------------ SV-09 cascade

    def _cascade_begin(self, req_model: str, messages: list[dict[str, Any]], *, escalate: bool = False, confidence: float | None = None) -> dict[str, Any] | None:
        tiers, low = self.cascade_tiers, str(req_model or "").strip().lower()
        if tiers is None:
            if low == "cascade":
                raise RuntimeError("cascade routing requested but no cascade tiers are configured")
            return None
        if low not in ("cascade", "auto"):
            return None
        if type(escalate) is not bool:
            raise ValueError("escalate must be a bool")
        conf_val = _check_confidence(confidence)
        mod = _cascade_module()
        if mod is None:
            raise RuntimeError("SandRunes cascade router module unavailable")
        prompt_tokens = _estimate_messages_tokens(messages)
        initial = mod.route_initial(tiers, prompt_tokens=prompt_tokens, task_class=CASCADE_TASK_CLASS_DEFAULT, force_heavy=escalate)
        return {"module": mod, "prompt_tokens": prompt_tokens, "confidence": conf_val, "tier": initial.selected_tier, "model": initial.model, "initial": initial, "escalated": False, "attempts": []}

    def _cascade_evaluate(self, ctx: dict[str, Any], *, content: str, reasoning: str, finish_reason: str, has_tool_calls: bool = False, response_format: Any = None) -> Any:
        text = (content or "").strip()
        schema_valid = True if has_tool_calls else (bool(text) and not _cascade_refusal(text) and _validate_response_format(text, response_format))
        confidence = ctx["confidence"] if ctx["confidence"] is not None else 1.0
        return ctx["module"].evaluate_escalation(
            self.cascade_tiers, current_tier=ctx["tier"], confidence=confidence,
            task_class=CASCADE_TASK_CLASS_DEFAULT, prompt_tokens=ctx["prompt_tokens"],
            finish_reason=finish_reason or "stop", schema_valid=schema_valid,
        )

    def plan_cascade(self, body: dict[str, Any]) -> dict[str, Any]:
        """Pure planning decision for POST /v1/cascade/plan (no node is contacted)."""
        mod = _cascade_module()
        if mod is None:
            raise RuntimeError("SandRunes cascade router module unavailable")
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
        unknown = sorted(str(k) for k in body if k not in _CASCADE_BODY_KEYS)
        if unknown:
            raise ValueError(f"body has unknown keys: {', '.join(unknown)}")
        prompt = _check_prompt_text("prompt", body.get("prompt"), 32768)
        tiers_raw = body.get("tiers")
        if tiers_raw is None:
            if self.cascade_tiers is None:
                raise ValueError(f"cascade_not_configured: supply 'tiers' or set {_CASCADE_ENV} on the router")
            tiers, source = self.cascade_tiers, "config"
        else:
            tiers, source = tuple(_cascade_tiers_from_list(mod, tiers_raw)), "request"
        prompt_tokens = estimate_prompt_tokens(prompt) if body.get("prompt_tokens") is None else body["prompt_tokens"]
        if not _is_plain_int(prompt_tokens) or not 0 <= prompt_tokens <= 10**9:
            raise ValueError("prompt_tokens must be an integer in [0, 1000000000]")
        confidence = _check_confidence(body.get("confidence"))
        task_class = CASCADE_TASK_CLASS_DEFAULT if body.get("task_class") is None else body["task_class"]
        if not isinstance(task_class, str) or not task_class.strip() or len(task_class) > 64 or any(ord(ch) < 32 or ord(ch) == 127 for ch in task_class):
            raise ValueError("task_class must be a short printable string")
        thresholds = body.get("thresholds")
        if thresholds is not None and not isinstance(thresholds, dict):
            raise ValueError("thresholds must be a JSON object or null")
        initial = mod.route_initial(tiers, prompt_tokens=prompt_tokens, task_class=task_class)
        decision = mod.evaluate_escalation(tiers, current_tier=initial.selected_tier, confidence=float(confidence), task_class=task_class, prompt_tokens=prompt_tokens, thresholds=thresholds) if confidence is not None else initial
        return {
            "schema": mod.SCHEMA, "tier": decision.selected_tier, "model": decision.model,
            "escalated": decision.escalated, "cost_saved_ratio": 0.0 if decision.escalated else initial.est_compute_saved_ratio,
            "reason": decision.reason, "confidence": decision.confidence, "threshold": decision.threshold,
            "task_class": decision.task_class, "prompt_tokens": prompt_tokens, "initial_tier": initial.selected_tier, "tiers_source": source,
        }

    # ------------------------------------------------------------------ inference routing

    @staticmethod
    def _parse_sse_json(line: bytes) -> dict[str, Any] | str | None:
        text = line.decode("utf-8", "replace").strip()
        if not text.startswith("data:"):
            return None
        data_s = text[5:].strip()
        if data_s == "[DONE]":
            return "[DONE]"
        try:
            ev = json.loads(data_s)
        except ValueError:
            return None
        return ev if isinstance(ev, dict) else None

    def _finish_disconnected(
        self, call_id: str, *, t0: float, first_tok_ms: float | None, prompt_toks: int, comp_toks: int,
        cached_toks: int, nid: str, nname: str, model_use: str, link_mode: str, failover_tag: str,
        kloop_plan: dict[str, Any] | None = None, extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        finished = self.hub.finish_call(
            call_id, status=499, ttft_ms=first_tok_ms, latency_ms=(time.monotonic() - t0) * 1000.0,
            prompt_tokens=prompt_toks, completion_tokens=comp_toks, cached_tokens=cached_toks,
            error="client_disconnected", kloop_plan=kloop_plan,
        )
        return {
            "ok": False, "client_disconnected": True, "call_id": call_id, "node_id": nid, "node": nname,
            "model": model_use, "link_mode": link_mode, "failover": failover_tag, "telemetry": finished,
            **(extra or {}),
        }

    def _finalize_stream_success(
        self, *, call_id: str, nid: str, nname: str, model_use: str, link_mode: str, failover_tag: str,
        prefix_hash: str, prefix_hit: bool, t0: float, first_tok_ms: float | None, prompt_toks: int,
        comp_toks: int, cached_toks: int, stream_chunks: int, cascade_rec: dict[str, Any] | None = None,
        kloop_plan: dict[str, Any] | None = None, disagg_ctx: dict[str, Any] | None = None,
        is_disagg_stage2: bool = False, extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        lat_ms = (time.monotonic() - t0) * 1000.0
        eff_toks = comp_toks if comp_toks > 0 else stream_chunks
        tps = (eff_toks / max(0.001, (lat_ms - (first_tok_ms or 0.0)) / 1000.0)) if eff_toks > 0 else None
        self.record_success(nid, prefix_hash=prefix_hash, model=model_use, prefix_hit=prefix_hit)
        disagg_meta: dict[str, Any] | None = None
        if is_disagg_stage2 and disagg_ctx is not None:
            self._inc_disagg_stat("disaggregated")
            disagg_meta = self._build_disagg_meta(disagg_ctx, prefill_ms=disagg_ctx["prefill_ms"], decode_ms=lat_ms)
            prompt_toks = prompt_toks or int(disagg_ctx.get("prefill_prompt_tokens") or 0)
            cached_toks = cached_toks or int(disagg_ctx.get("prefill_cached_tokens") or 0)
        finished = self.hub.finish_call(
            call_id, status=200, ttft_ms=first_tok_ms, latency_ms=lat_ms, tok_per_sec=tps,
            prompt_tokens=prompt_toks, completion_tokens=eff_toks, cached_tokens=cached_toks,
            cascade=cascade_rec, kloop_plan=kloop_plan, disagg_pd=disagg_meta,
        )
        result: dict[str, Any] = {
            "ok": True, "call_id": call_id, "node_id": nid, "node": nname, "model": model_use,
            "link_mode": link_mode, "failover": failover_tag, "telemetry": finished,
            "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks or eff_toks, "cached_tokens": cached_toks},
            **(extra or {}),
        }
        if cascade_rec is not None:
            result["cascade"] = _sanitize_cascade(cascade_rec)
        if kloop_plan is not None:
            result["kloop_plan"] = _sanitize_kloop_plan(kloop_plan)
        if disagg_meta is not None:
            result["disagg_pd"] = _sanitize_disagg_meta(disagg_meta)
        return result

    def _check_stream_http_status(
        self, resp: http.client.HTTPResponse, conn: http.client.HTTPConnection, *,
        call_id: str, nname: str, kloop_plan: dict[str, Any] | None = None,
    ) -> None:
        if resp.status >= 500:
            code = resp.status
            resp.close()
            raise OSError(f"upstream HTTP {code}")
        if resp.status >= 400:
            err_txt = self._read_error_body(resp, conn, 4096).decode("utf-8", "replace")
            code = resp.status
            resp.close()
            self.hub.finish_call(call_id, status=code, error=err_txt[:120], kloop_plan=kloop_plan)
            raise RuntimeError(f"mesh peer {nname} returned HTTP {code}")

    def _eval_cascade_step(
        self, cascade: dict[str, Any], *, trusted_nodes: list[dict[str, Any]], messages: list[dict[str, Any]],
        route: str, content: str, reasoning: str, finish_reason: str, has_tool_calls: bool, response_format: Any,
        call_id: str, model_use: str, nname: str, t0: float, first_tok_ms: float | None,
        prompt_toks: int, comp_toks: int, cached_toks: int, stream_chunks: int,
    ) -> tuple[dict[str, Any], list[dict[str, Any]] | None, str]:
        decision = self._cascade_evaluate(cascade, content=content, reasoning=reasoning, finish_reason=finish_reason, has_tool_calls=has_tool_calls, response_format=response_format)
        next_cands: list[dict[str, Any]] = []
        if decision.escalated:
            nm = str(decision.model or "").strip().lower()
            next_cands = [n for n in self.select_candidates(trusted_nodes, messages=messages, requested_model=decision.model, route=route) if _node_model_match_rank(n, nm) > 0]
        esc_now = decision.escalated and bool(next_cands)
        reason = decision.reason if (not decision.escalated or esc_now) else "escalation_unavailable"
        cascade["attempts"].append({"tier": cascade["tier"], "model": model_use, "node": nname, "reason": reason, "escalated": esc_now})
        if esc_now:
            cascade["escalated"] = True
            rec = {"tier": cascade["tier"], "model": model_use, "escalated": True, "cost_saved_ratio": 0.0, "reason": reason, "attempts": list(cascade["attempts"])}
            self.hub.publish("cascade", {"call_id": call_id, "node": nname, **_sanitize_cascade(rec)})
            lat_ms, eff = (time.monotonic() - t0) * 1000.0, comp_toks if comp_toks > 0 else stream_chunks
            tps = (eff / max(0.001, (lat_ms - (first_tok_ms or 0.0)) / 1000.0)) if eff > 0 else None
            self.hub.finish_call(call_id, status=200, ttft_ms=first_tok_ms, latency_ms=lat_ms, tok_per_sec=tps, prompt_tokens=prompt_toks, completion_tokens=eff, cached_tokens=cached_toks, cascade=rec)
            cascade["tier"], cascade["model"] = decision.selected_tier, decision.model
            return rec, next_cands, decision.model
        req_esc = bool(cascade.get("escalated"))
        rec = {"tier": cascade["tier"], "model": model_use, "escalated": req_esc, "cost_saved_ratio": 0.0 if req_esc else cascade["initial"].est_compute_saved_ratio, "reason": reason, "attempts": list(cascade["attempts"])}
        self.hub.publish("cascade", {"call_id": call_id, "node": nname, **_sanitize_cascade(rec)})
        return rec, None, model_use

    def _begin_stream_call(
        self, cand: dict[str, Any], primary_name: str, cur_idx: int, req_model: str, *,
        route: str, priority: str, client: str, stream: bool, prompt_preview: str,
        deadline_s: float, max_bytes: int, disagg_ctx: dict[str, Any] | None = None,
    ) -> tuple[str, str, str, str, str, str, bool, float, float, int]:
        nid, nname = str(cand.get("id") or ""), str(cand.get("name") or cand.get("host") or "")
        link_mode = str(cand.get("link_mode") or "unknown")
        model_use = req_model if req_model and req_model != "auto" else (cand.get("active_model") or "local")
        failover_tag = f"{primary_name}->{nname}" if cur_idx > 0 else ""
        is_s2 = disagg_ctx is not None and cur_idx == 0 and str(cand.get("id") or cand.get("node_id") or "") == disagg_ctx["decode_node_id"]
        call_id = self.hub.start_call(route=route, node_id=nid, node_name=nname, model=model_use, priority=priority, client=client, stream=stream, link_mode=link_mode, failover=failover_tag, prompt_preview=prompt_preview)
        t0 = time.monotonic()
        return call_id, nid, nname, link_mode, model_use, failover_tag, is_s2, t0, t0 + max(0.05, float(deadline_s)), max(1, int(max_bytes))

    def stream_chat_routed(
        self, *, nodes: list[dict[str, Any]], body: dict[str, Any], route: str = "auto", priority: str = "P1",
        client: str = "router", on_event: Callable[[dict[str, Any]], None] | None = None, saved_path: Path | None = None,
        timeout_s: float = 90.0, trusted_only: bool = True, max_stream_bytes: int = MAX_STREAM_BYTES,
        stream_deadline_s: float = STREAM_DEADLINE_S, escalate: bool = False, confidence: float | None = None,
    ) -> dict[str, Any]:
        """Execute an OpenAI-compatible chat completion across ranked mesh candidates."""
        messages = body.get("messages") if isinstance(body.get("messages"), list) else []
        req_model, prompt_text = str(body.get("model") or ""), _messages_to_prompt_text(messages)
        prompt_preview = next((str(m.get("content") or "")[:96] for m in reversed(messages) if isinstance(m, dict) and str(m.get("role") or "") == "user"), "")
        prefix_hash, kloop_plan = compute_prefix_hash(messages), self._evaluate_kloop_plan(prompt_text)
        cascade = self._cascade_begin(req_model, messages, escalate=escalate, confidence=confidence)
        current_model = cascade["model"] if cascade is not None else req_model
        prefix_nid = self.lookup_prefix_node(prefix_hash, current_model)
        trusted_nodes, candidates = self._prepare_routed_candidates(nodes=nodes, requested_model=current_model, route=route, priority=priority, timeout_s=timeout_s, trusted_only=trusted_only, messages=messages)
        try:
            saved_by_id = {sp["id"]: sp for sp in mesh.load_saved_peers(saved_path)}
            disagg_ctx: dict[str, Any] | None = None
            last_err = ""
            if cascade is None:
                candidates, disagg_ctx, last_err = self._run_disagg_prefill(
                    endpoint="/v1/chat/completions", candidates=candidates, prompt_text=prompt_text, body=body, model=current_model,
                    saved_by_id=saved_by_id, prefix_hash=prefix_hash, kloop_plan=kloop_plan, route=route, priority=priority,
                    client=client, prompt_preview=prompt_preview, timeout_s=timeout_s,
                )
            primary_name = str(candidates[0].get("name") or candidates[0].get("host") or "")
            idx = 0
            while idx < len(candidates):
                cur_idx, cand = idx, candidates[idx]
                idx += 1
                call_id, nid, nname, link_mode, model_use, failover_tag, is_s2, t0, deadline, byte_cap = self._begin_stream_call(
                    cand, primary_name, cur_idx, current_model, route=route, priority=priority, client=client,
                    stream=bool(body.get("stream", True)), prompt_preview=prompt_preview, deadline_s=stream_deadline_s,
                    max_bytes=max_stream_bytes, disagg_ctx=disagg_ctx,
                )
                first_tok_ms: float | None = None
                content_parts: list[str] = []
                reasoning_parts: list[str] = []
                tool_calls_by_idx: dict[int, dict[str, Any]] = {}
                pending_deltas: list[dict[str, Any]] = []
                forward_events = on_event if cascade is None else None
                upstream_finish = ""
                saw_tool_calls = emitted_any = False
                stream_chunks = prompt_toks = comp_toks = cached_toks = 0
                conn: http.client.HTTPConnection | None = None
                resp: http.client.HTTPResponse | None = None
                try:
                    stream_opts = {**(body["stream_options"] if isinstance(body.get("stream_options"), dict) else {}), "include_usage": True}
                    out_body = {**body, "model": model_use, "stream": True, "stream_options": stream_opts, **({"cache_prompt": True} if is_s2 else {})}
                    pinned, conn, resp = self._open_peer_post(
                        cand=cand, endpoint="/v1/chat/completions", raw_payload=json.dumps(out_body, ensure_ascii=True).encode("utf-8"),
                        saved_by_id=saved_by_id, timeout_s=timeout_s, accept="text/event-stream",
                        extra_headers=self._stage_headers(kloop_plan, is_s2, disagg_ctx),
                    )
                    try:
                        self._check_stream_http_status(resp, conn, call_id=call_id, nname=nname)
                    except (OSError, RuntimeError):
                        resp = None
                        raise
                    for line in self._iter_sse_lines(resp, conn, deadline, timeout_s, byte_cap):
                        ev = self._parse_sse_json(line)
                        if ev == "[DONE]":
                            break
                        if not isinstance(ev, dict):
                            continue
                        prompt_toks, comp_toks, cached_toks = _extract_openai_usage(ev.get("usage"), prompt_toks, comp_toks, cached_toks)
                        choices = ev.get("choices")
                        ch0 = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
                        if ch0 is None:
                            continue
                        if isinstance(ch0.get("finish_reason"), str) and ch0["finish_reason"]:
                            upstream_finish = ch0["finish_reason"]
                        delta = ch0.get("delta")
                        if not isinstance(delta, dict):
                            continue
                        if first_tok_ms is None and (delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls")):
                            first_tok_ms = (time.monotonic() - t0) * 1000.0
                        has_tok = False
                        for rk in ("reasoning_content", "thinking"):
                            if isinstance(delta.get(rk), str) and delta[rk]:
                                reasoning_parts.append(delta[rk])
                                has_tok = True
                        if _assemble_tool_call_delta(tool_calls_by_idx, delta.get("tool_calls")):
                            saw_tool_calls = has_tok = emitted_any = True
                        if delta.get("content"):
                            if forward_events is None:
                                content_parts.append(str(delta["content"]))
                            has_tok = emitted_any = True
                        if has_tok:
                            stream_chunks += 1
                        if forward_events is not None:
                            try:
                                forward_events(delta)
                            except OSError as exc:
                                raise _ClientDisconnected(str(exc)) from exc
                        elif has_tok and cascade is not None:
                            pending_deltas.append(dict(delta))
                    mesh.drain_and_release_pooled_conn(self.pool, pinned, conn, resp, reusable=True)
                    conn = resp = None
                    assembled_tcs = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
                    if saw_tool_calls and not upstream_finish:
                        upstream_finish = "tool_calls"
                    cascade_rec: dict[str, Any] | None = None
                    if cascade is not None:
                        cascade_rec, next_cands, next_model = self._eval_cascade_step(
                            cascade, trusted_nodes=trusted_nodes, messages=messages, route=route, content="".join(content_parts),
                            reasoning="".join(reasoning_parts), finish_reason=upstream_finish, has_tool_calls=bool(assembled_tcs) and _tool_calls_are_valid(assembled_tcs),
                            response_format=body.get("response_format"), call_id=call_id, model_use=model_use, nname=nname,
                            t0=t0, first_tok_ms=first_tok_ms, prompt_toks=prompt_toks, comp_toks=comp_toks, cached_toks=cached_toks, stream_chunks=stream_chunks,
                        )
                        if next_cands is not None:
                            self.record_success(nid, prefix_hash=prefix_hash, model=model_use, prefix_hit=(prefix_nid == nid))
                            current_model = next_model
                            prefix_nid = self.lookup_prefix_node(prefix_hash, current_model)
                            candidates, idx = list(next_cands), 0
                            primary_name = str(candidates[0].get("name") or candidates[0].get("host") or "")
                            continue
                    if forward_events is None and on_event is not None:
                        for delta in pending_deltas:
                            try:
                                on_event(delta)
                            except OSError as exc:
                                raise _ClientDisconnected(str(exc)) from exc
                    return self._finalize_stream_success(
                        call_id=call_id, nid=nid, nname=nname, model_use=model_use, link_mode=link_mode, failover_tag=failover_tag,
                        prefix_hash=prefix_hash, prefix_hit=(prefix_nid == nid), t0=t0, first_tok_ms=first_tok_ms,
                        prompt_toks=prompt_toks, comp_toks=comp_toks, cached_toks=cached_toks, stream_chunks=stream_chunks,
                        cascade_rec=cascade_rec, kloop_plan=kloop_plan, disagg_ctx=disagg_ctx, is_disagg_stage2=is_s2,
                        extra={"content": "".join(content_parts), "reasoning_content": "".join(reasoning_parts), "tool_calls": assembled_tcs, "finish_reason": upstream_finish},
                    )
                except _ClientDisconnected:
                    eff = comp_toks if comp_toks > 0 else stream_chunks
                    return self._finish_disconnected(
                        call_id, t0=t0, first_tok_ms=first_tok_ms, prompt_toks=prompt_toks, comp_toks=eff, cached_toks=cached_toks,
                        nid=nid, nname=nname, model_use=model_use, link_mode=link_mode, failover_tag=failover_tag,
                        extra={"content": "", "reasoning_content": "".join(reasoning_parts), "finish_reason": upstream_finish, "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks or eff, "cached_tokens": cached_toks}},
                    )
                except (OSError, http.client.HTTPException, ValueError) as exc:
                    last_err = _sanitize_text(exc, 120)
                    if is_s2 and not emitted_any:
                        self._inc_disagg_stat("fallbacks")
                        disagg_ctx = None
                    self.record_failure(nid, last_err)
                    self.hub.finish_call(call_id, status=502, error=last_err, kloop_plan=kloop_plan)
                    if emitted_any:
                        raise RuntimeError(f"stream interrupted on {nname}: {last_err}") from exc
                finally:
                    self._close_conn_resp(self.pool, conn, resp)
            raise RuntimeError(f"all mesh candidates failed: {last_err}")
        finally:
            self.gate.release()

    def stream_messages_routed(
        self, *, nodes: list[dict[str, Any]], body: dict[str, Any], raw_body: bytes | None = None,
        anthropic_version: str = ANTHROPIC_VERSION_DEFAULT, anthropic_beta: str = "", route: str = "auto",
        priority: str = "P1", client: str = "router",
        on_stream_start: Callable[[dict[str, str], dict[str, str]], None] | None = None,
        on_stream_chunk: Callable[[bytes], None] | None = None, saved_path: Path | None = None,
        timeout_s: float = 90.0, trusted_only: bool = True, max_stream_bytes: int = MAX_STREAM_BYTES,
        stream_deadline_s: float = STREAM_DEADLINE_S,
    ) -> dict[str, Any]:
        """Pass an Anthropic /v1/messages request through natively to a healthy mesh peer."""
        messages = body.get("messages") if isinstance(body.get("messages"), list) else []
        req_model, want_stream = str(body.get("model") or ""), bool(body.get("stream", False))
        prompt_preview = next((_anthropic_flat_text(m.get("content"))[:96] for m in reversed(messages) if isinstance(m, dict) and str(m.get("role") or "").lower() == "user"), "")
        prefix_hash = compute_prefix_hash(messages, system=body.get("system"), tools=body.get("tools"))
        _trusted, candidates = self._prepare_routed_candidates(nodes=nodes, requested_model=req_model, route=route, priority=priority, timeout_s=timeout_s, trusted_only=trusted_only, messages=messages, prefix_hash=prefix_hash)
        raw_payload = bytes(raw_body) if isinstance(raw_body, (bytes, bytearray)) and raw_body else json.dumps(body, ensure_ascii=True).encode("utf-8")
        try:
            saved_by_id = {sp["id"]: sp for sp in mesh.load_saved_peers(saved_path)}
            last_err = ""
            last_upstream_error: _MessagesUpstreamError | None = None
            primary_name = str(candidates[0].get("name") or candidates[0].get("host") or "")
            anth_hdrs = {**({"anthropic-version": _sanitize_text(anthropic_version, 64)} if anthropic_version else {}), **({"anthropic-beta": _sanitize_text(anthropic_beta, 160)} if anthropic_beta else {})}
            for idx, cand in enumerate(candidates):
                call_id, nid, nname, link_mode, model_use, failover_tag, _is_s2, t0, deadline, byte_cap = self._begin_stream_call(
                    cand, primary_name, idx, req_model, route=route, priority=priority, client=client,
                    stream=want_stream, prompt_preview=prompt_preview, deadline_s=stream_deadline_s, max_bytes=max_stream_bytes,
                )
                first_tok_ms: float | None = None
                stream_chunks = 0
                usage_counts = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
                emitted_any = False
                meta = {"call_id": call_id, "node": nname, "link_mode": link_mode, "failover": failover_tag}
                conn: http.client.HTTPConnection | None = None
                resp: http.client.HTTPResponse | None = None
                try:
                    pinned, conn, resp = self._open_peer_post(cand=cand, endpoint="/v1/messages", raw_payload=raw_payload, saved_by_id=saved_by_id, timeout_s=timeout_s, accept="text/event-stream" if want_stream else "application/json", extra_headers=anth_hdrs)
                    status_code, up_headers = resp.status, _capture_upstream_headers(resp)
                    if status_code in (404, 405):
                        self._close_conn_resp(self.pool, conn, resp)
                        conn = resp = None
                        self.hub.finish_call(call_id, status=status_code, error="native_messages_unsupported")
                        raise _NativeMessagesUnsupported(f"mesh peer {nname} does not support native /v1/messages (HTTP {status_code})")
                    if status_code >= 400:
                        err_body = self._read_error_body(resp, conn, MAX_ERROR_BODY_BYTES)
                        self._close_conn_resp(self.pool, conn, resp)
                        conn = resp = None
                        self.hub.finish_call(call_id, status=status_code, error=err_body[:120].decode("utf-8", "replace"))
                        up_err = _MessagesUpstreamError(status_code, up_headers, err_body, call_id=call_id, node=nname, link_mode=link_mode, failover=failover_tag)
                        if status_code >= 500:
                            last_err, last_upstream_error = f"upstream HTTP {status_code}", up_err
                            self.record_failure(nid, last_err)
                            continue
                        raise up_err
                    out_body = b""
                    if want_stream:
                        started = saw_stop = False
                        pending_event = ""
                        for line in self._iter_sse_lines(resp, conn, deadline, timeout_s, byte_cap):
                            if not started:
                                if on_stream_start is not None:
                                    try:
                                        on_stream_start(up_headers, meta)
                                    except OSError as exc:
                                        raise _ClientDisconnected(str(exc)) from exc
                                started = True
                            if on_stream_chunk is not None:
                                try:
                                    on_stream_chunk(line)
                                except OSError as exc:
                                    raise _ClientDisconnected(str(exc)) from exc
                                emitted_any = True
                            text = line.decode("utf-8", "replace").strip()
                            if text.startswith("event:"):
                                pending_event = text[6:].strip()
                            elif text.startswith("data:"):
                                ev = self._parse_sse_json(line)
                                if isinstance(ev, dict):
                                    et = str(ev.get("type") or pending_event or "").strip()
                                    if et == "message_start" and isinstance(ev.get("message"), dict):
                                        _merge_anthropic_usage(ev["message"].get("usage"), usage_counts)
                                    elif et == "message_delta":
                                        _merge_anthropic_usage(ev.get("usage"), usage_counts)
                                    elif et == "content_block_delta" and isinstance(ev.get("delta"), dict):
                                        piece = ev["delta"].get("text") or ev["delta"].get("thinking") or ev["delta"].get("partial_json") or ""
                                        if isinstance(piece, str) and piece:
                                            first_tok_ms = first_tok_ms if first_tok_ms is not None else (time.monotonic() - t0) * 1000.0
                                            stream_chunks += 1
                                    elif et == "message_stop":
                                        saw_stop = True
                            elif text == "" and saw_stop:
                                break
                        if not started and on_stream_start is not None:
                            try:
                                on_stream_start(up_headers, meta)
                            except OSError as exc:
                                raise _ClientDisconnected(str(exc)) from exc
                    else:
                        out_body = self._read_bounded_body(resp, conn, deadline, timeout_s, byte_cap)
                        try:
                            parsed = json.loads(out_body.decode("utf-8"))
                        except (UnicodeDecodeError, ValueError):
                            parsed = None
                        if isinstance(parsed, dict):
                            _merge_anthropic_usage(parsed.get("usage"), usage_counts)
                    mesh.drain_and_release_pooled_conn(self.pool, pinned, conn, resp, reusable=True)
                    conn = resp = None
                    extra = {"native": True, "streaming": want_stream, **({"status": 200, "headers": up_headers, "body": out_body} if not want_stream else {})}
                    return self._finalize_stream_success(
                        call_id=call_id, nid=nid, nname=nname, model_use=model_use, link_mode=link_mode, failover_tag=failover_tag,
                        prefix_hash=prefix_hash, prefix_hit=False, t0=t0, first_tok_ms=first_tok_ms if want_stream else None,
                        prompt_toks=usage_counts["prompt_tokens"], comp_toks=usage_counts["completion_tokens"],
                        cached_toks=usage_counts["cached_tokens"], stream_chunks=stream_chunks if want_stream else 0, extra=extra,
                    )
                except (_NativeMessagesUnsupported, _MessagesUpstreamError):
                    raise
                except _ClientDisconnected:
                    return self._finish_disconnected(
                        call_id, t0=t0, first_tok_ms=first_tok_ms, prompt_toks=usage_counts["prompt_tokens"],
                        comp_toks=usage_counts["completion_tokens"] or stream_chunks, cached_toks=usage_counts["cached_tokens"],
                        nid=nid, nname=nname, model_use=model_use, link_mode=link_mode, failover_tag=failover_tag,
                        extra={"native": True, "streaming": want_stream},
                    )
                except (OSError, http.client.HTTPException, ValueError) as exc:
                    last_err = _sanitize_text(exc, 120)
                    self.record_failure(nid, last_err)
                    self.hub.finish_call(call_id, status=502, error=last_err)
                    if emitted_any:
                        raise RuntimeError(f"stream interrupted on {nname}: {last_err}") from exc
                finally:
                    self._close_conn_resp(self.pool, conn, resp)
            if last_upstream_error is not None:
                raise last_upstream_error
            raise RuntimeError(f"all mesh candidates failed: {last_err}")
        finally:
            self.gate.release()

    def stream_completions_routed(
        self, *, nodes: list[dict[str, Any]], body: dict[str, Any], route: str = "auto", priority: str = "P1",
        client: str = "router", on_event: Callable[[dict[str, Any]], None] | None = None, saved_path: Path | None = None,
        timeout_s: float = 90.0, trusted_only: bool = True, max_stream_bytes: int = MAX_STREAM_BYTES,
        stream_deadline_s: float = STREAM_DEADLINE_S,
    ) -> dict[str, Any]:
        """Execute an OpenAI-compatible /v1/completions request with MO-08 and SV-03 support."""
        req_model, prompt_text = str(body.get("model") or ""), _completions_prompt_text(body.get("prompt"))
        prefix_hash = compute_prefix_hash([{"role": "user", "content": prompt_text}]) if prompt_text else ""
        kloop_plan, prefix_nid = self._evaluate_kloop_plan(prompt_text), self.lookup_prefix_node(prefix_hash, req_model)
        _trusted, candidates = self._prepare_routed_candidates(nodes=nodes, requested_model=req_model, route=route, priority=priority, timeout_s=timeout_s, trusted_only=trusted_only, prefix_hash=prefix_hash)
        want_stream = bool(body.get("stream", False))
        try:
            saved_by_id = {sp["id"]: sp for sp in mesh.load_saved_peers(saved_path)}
            candidates, disagg_ctx, last_err = self._run_disagg_prefill(
                endpoint="/v1/completions", candidates=candidates, prompt_text=prompt_text, body=body, model=req_model,
                saved_by_id=saved_by_id, prefix_hash=prefix_hash, kloop_plan=kloop_plan, route=route, priority=priority,
                client=client, prompt_preview=prompt_text[:96], timeout_s=timeout_s,
            )
            primary_name = str(candidates[0].get("name") or candidates[0].get("host") or "")
            for cur_idx, cand in enumerate(candidates):
                call_id, nid, nname, link_mode, model_use, failover_tag, is_s2, t0, deadline, byte_cap = self._begin_stream_call(
                    cand, primary_name, cur_idx, req_model, route=route, priority=priority, client=client,
                    stream=want_stream, prompt_preview=prompt_text[:96], deadline_s=stream_deadline_s,
                    max_bytes=max_stream_bytes, disagg_ctx=disagg_ctx,
                )
                first_tok_ms: float | None = None
                text_parts: list[str] = []
                upstream_finish = ""
                stream_chunks = prompt_toks = comp_toks = cached_toks = 0
                emitted_any = False
                conn: http.client.HTTPConnection | None = None
                resp: http.client.HTTPResponse | None = None
                try:
                    out_body = {**body, "model": model_use, "stream": want_stream, **({"cache_prompt": True} if is_s2 else {})}
                    pinned, conn, resp = self._open_peer_post(
                        cand=cand, endpoint="/v1/completions", raw_payload=json.dumps(out_body, ensure_ascii=True).encode("utf-8"),
                        saved_by_id=saved_by_id, timeout_s=timeout_s, accept="text/event-stream" if want_stream else "application/json",
                        extra_headers=self._stage_headers(kloop_plan, is_s2, disagg_ctx),
                    )
                    try:
                        self._check_stream_http_status(resp, conn, call_id=call_id, nname=nname, kloop_plan=kloop_plan)
                    except (OSError, RuntimeError):
                        resp = None
                        raise
                    if want_stream:
                        for line in self._iter_sse_lines(resp, conn, deadline, timeout_s, byte_cap):
                            ev = self._parse_sse_json(line)
                            if ev == "[DONE]":
                                break
                            if not isinstance(ev, dict):
                                continue
                            prompt_toks, comp_toks, cached_toks = _extract_openai_usage(ev.get("usage"), prompt_toks, comp_toks, cached_toks)
                            choices = ev.get("choices")
                            ch0 = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
                            if ch0 is None:
                                continue
                            if isinstance(ch0.get("finish_reason"), str) and ch0["finish_reason"]:
                                upstream_finish = ch0["finish_reason"]
                            if isinstance(ch0.get("text"), str) and ch0["text"]:
                                first_tok_ms = first_tok_ms if first_tok_ms is not None else (time.monotonic() - t0) * 1000.0
                                text_parts.append(ch0["text"])
                                stream_chunks += 1
                                emitted_any = True
                                if on_event is not None:
                                    try:
                                        on_event(ch0)
                                    except OSError as exc:
                                        raise _ClientDisconnected(str(exc)) from exc
                    else:
                        parsed = json.loads(self._read_bounded_body(resp, conn, deadline, timeout_s, byte_cap).decode("utf-8"))
                        if isinstance(parsed, dict):
                            prompt_toks, comp_toks, cached_toks = _extract_openai_usage(parsed.get("usage"), overwrite=True)
                            choices = parsed.get("choices")
                            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                                if isinstance(choices[0].get("text"), str):
                                    text_parts.append(choices[0]["text"])
                                if isinstance(choices[0].get("finish_reason"), str):
                                    upstream_finish = choices[0]["finish_reason"]
                    mesh.drain_and_release_pooled_conn(self.pool, pinned, conn, resp, reusable=True)
                    conn = resp = None
                    return self._finalize_stream_success(
                        call_id=call_id, nid=nid, nname=nname, model_use=model_use, link_mode=link_mode, failover_tag=failover_tag,
                        prefix_hash=prefix_hash, prefix_hit=(prefix_nid == nid), t0=t0, first_tok_ms=first_tok_ms,
                        prompt_toks=prompt_toks, comp_toks=comp_toks, cached_toks=cached_toks, stream_chunks=stream_chunks,
                        kloop_plan=kloop_plan, disagg_ctx=disagg_ctx, is_disagg_stage2=is_s2,
                        extra={"text": "".join(text_parts), "finish_reason": upstream_finish or "stop"},
                    )
                except _ClientDisconnected:
                    return self._finish_disconnected(
                        call_id, t0=t0, first_tok_ms=first_tok_ms, prompt_toks=prompt_toks, comp_toks=comp_toks or stream_chunks,
                        cached_toks=cached_toks, nid=nid, nname=nname, model_use=model_use, link_mode=link_mode, failover_tag=failover_tag,
                        kloop_plan=kloop_plan, extra={"text": "", "finish_reason": upstream_finish, "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks or stream_chunks, "cached_tokens": cached_toks}},
                    )
                except (OSError, http.client.HTTPException, ValueError) as exc:
                    last_err = _sanitize_text(exc, 120)
                    if is_s2 and not emitted_any:
                        self._inc_disagg_stat("fallbacks")
                        disagg_ctx = None
                    self.record_failure(nid, last_err)
                    self.hub.finish_call(call_id, status=502, error=last_err, kloop_plan=kloop_plan)
                    if emitted_any:
                        raise RuntimeError(f"stream interrupted on {nname}: {last_err}") from exc
                finally:
                    self._close_conn_resp(self.pool, conn, resp)
            raise RuntimeError(f"all mesh candidates failed: {last_err}")
        finally:
            self.gate.release()

    def _post_peer_raw(
        self, *, cand: dict[str, Any], endpoint: str, payload_obj: dict[str, Any], saved_by_id: dict[str, Any],
        timeout_s: float, accept: str = "*/*", extra_headers: dict[str, str] | None = None,
        max_bytes: int = MAX_STREAM_BYTES, on_stream_start: Callable[[int, str], None] | None = None,
        on_stream_chunk: Callable[[bytes], None] | None = None,
    ) -> tuple[int, str, bytes]:
        """POST JSON to a pinned mesh peer preserving exact status, Content-Type, and optional streaming."""
        raw_payload = json.dumps(payload_obj, ensure_ascii=True, allow_nan=False).encode("utf-8")
        conn: http.client.HTTPConnection | None = None
        resp: http.client.HTTPResponse | None = None
        try:
            pinned, conn, resp = self._open_peer_post(cand=cand, endpoint=endpoint, raw_payload=raw_payload, saved_by_id=saved_by_id, timeout_s=timeout_s, accept=accept, extra_headers=extra_headers)
            status_code = resp.status
            ctype = _sanitize_text(resp.getheader("Content-Type") or "application/octet-stream", 120)
            if status_code >= 500:
                resp.close()
                resp = None
                raise OSError(f"upstream HTTP {status_code}")
            streaming = on_stream_chunk is not None and 200 <= status_code < 300
            if streaming and on_stream_start is not None:
                on_stream_start(status_code, ctype)
            data = self._read_bounded_body(
                resp, conn, None, timeout_s, max_bytes,
                chunk_size=4096 if streaming else 65536, on_chunk=on_stream_chunk if streaming else None,
                limit_msg="stream byte limit exceeded" if streaming else "response byte limit exceeded",
            )
            mesh.drain_and_release_pooled_conn(self.pool, pinned, conn, resp, reusable=(200 <= status_code < 400))
            conn = resp = None
            return status_code, ctype, b"" if streaming else data
        finally:
            self._close_conn_resp(self.pool, conn, resp)

    def _post_peer_json(
        self, *, cand: dict[str, Any], endpoint: str, payload_obj: dict[str, Any],
        saved_by_id: dict[str, Any], timeout_s: float, extra_headers: dict[str, str] | None = None,
        max_bytes: int = MAX_STREAM_BYTES,
    ) -> tuple[int, bytes, dict[str, Any] | None]:
        """POST JSON to a pinned mesh peer via the keep-alive pool and return (status, raw_bytes, parsed_dict)."""
        status_code, _ctype, raw_out = self._post_peer_raw(
            cand=cand, endpoint=endpoint, payload_obj=payload_obj, saved_by_id=saved_by_id,
            timeout_s=timeout_s, accept="application/json", extra_headers=extra_headers, max_bytes=max_bytes,
        )
        try:
            obj = json.loads(raw_out.decode("utf-8"))
            parsed = obj if isinstance(obj, dict) else None
        except (UnicodeDecodeError, ValueError):
            parsed = None
        return status_code, raw_out, parsed

    def shared_prefix_n_routed(
        self, *, endpoint: str, nodes: list[dict[str, Any]], body: dict[str, Any], n_branches: int,
        route: str = "auto", priority: str = "P1", client: str = "router",
        saved_path: Path | None = None, timeout_s: float = 90.0, trusted_only: bool = True,
    ) -> dict[str, Any]:
        """SV-07: warm shared prefix once (max_tokens=1, n=1), then fan out n parallel n=1 branches."""
        if endpoint not in ("/v1/chat/completions", "/v1/completions"):
            raise ValueError(f"unsupported endpoint for shared-prefix N: {endpoint}")
        if not _is_plain_int(n_branches) or not (SHARED_PREFIX_N_MIN <= n_branches <= SHARED_PREFIX_N_MAX):
            raise ValueError(f"shared-prefix n must be in [{SHARED_PREFIX_N_MIN}, {SHARED_PREFIX_N_MAX}]")
        req_model = str(body.get("model") or "")
        messages = body.get("messages") if endpoint == "/v1/chat/completions" and isinstance(body.get("messages"), list) else None
        prompt_text = _messages_to_prompt_text(messages) if messages is not None else _completions_prompt_text(body.get("prompt"))
        prefix_hash = compute_prefix_hash(messages) if messages is not None else (compute_prefix_hash([{"role": "user", "content": prompt_text}]) if prompt_text else "")
        prefix_nid = self.lookup_prefix_node(prefix_hash, req_model)
        _trusted, candidates = self._prepare_routed_candidates(nodes=nodes, requested_model=req_model, route=route, priority=priority, timeout_s=timeout_s, trusted_only=trusted_only, messages=messages, prefix_hash=prefix_hash)
        cand = candidates[0]
        nid, nname = str(cand.get("id") or cand.get("node_id") or ""), str(cand.get("name") or cand.get("host") or "")
        link_mode = str(cand.get("link_mode") or "unknown")
        model_use = req_model if req_model and req_model != "auto" else str(cand.get("active_model") or "local")
        call_id = self.hub.start_call(route=route, node_id=nid, node_name=nname, model=model_use, priority=priority, client=client, stream=False, link_mode=link_mode, prompt_preview=prompt_text[:96])
        t0 = time.monotonic()
        try:
            saved_by_id = {sp["id"]: sp for sp in mesh.load_saved_peers(saved_path)}
            w_status, _w_raw, w_parsed = self._post_peer_json(
                cand=cand, endpoint=endpoint, saved_by_id=saved_by_id, timeout_s=timeout_s,
                payload_obj={**body, "model": model_use, "n": 1, "max_tokens": 1, "stream": False, "cache_prompt": True},
                extra_headers={"X-Sandrune-Shared-Prefix-Stage": "warm"},
            )
            if w_status >= 400 or w_parsed is None:
                raise RuntimeError(f"shared-prefix warm failed on {nname}: HTTP {w_status}")

            def _run_branch(idx: int) -> tuple[int, dict[str, Any]]:
                b_status, _b_raw, b_parsed = self._post_peer_json(
                    cand=cand, endpoint=endpoint, saved_by_id=saved_by_id, timeout_s=timeout_s,
                    payload_obj={**body, "model": model_use, "n": 1, "stream": False, "cache_prompt": True},
                    extra_headers={"X-Sandrune-Shared-Prefix-Stage": "branch", "X-Sandrune-Shared-Prefix-Index": str(idx)},
                )
                if b_status >= 400 or b_parsed is None:
                    raise RuntimeError(f"shared-prefix branch {idx} failed on {nname}: HTTP {b_status}")
                choices = b_parsed.get("choices")
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    raise RuntimeError(f"shared-prefix branch {idx} returned empty choices")
                return idx, b_parsed

            with ThreadPoolExecutor(max_workers=min(n_branches, SHARED_PREFIX_N_MAX)) as pool:
                branch_results = sorted((f.result() for f in [pool.submit(_run_branch, i) for i in range(n_branches)]), key=lambda item: item[0])
            merged_choices: list[dict[str, Any]] = []
            prompt_toks = comp_toks = cached_toks = 0
            for idx, parsed in branch_results:
                merged_choices.append({**parsed["choices"][0], "index": idx})
                pt, ct, kt = _extract_openai_usage(parsed.get("usage"), overwrite=True)
                prompt_toks, comp_toks, cached_toks = prompt_toks + max(0, pt), comp_toks + max(0, ct), cached_toks + max(0, kt)
            lat_ms = (time.monotonic() - t0) * 1000.0
            tps = (comp_toks / max(0.001, lat_ms / 1000.0)) if comp_toks > 0 else None
            self.record_success(nid, prefix_hash=prefix_hash, model=model_use, prefix_hit=(prefix_nid == nid))
            with self._lock:
                self._shared_prefix_n_stats["calls"] += 1
                self._shared_prefix_n_stats["branches"] += n_branches
            self.hub.finish_call(call_id, status=200, latency_ms=lat_ms, tok_per_sec=tps, prompt_tokens=prompt_toks, completion_tokens=comp_toks, cached_tokens=cached_toks)
            merged_usage: dict[str, Any] = {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks, "total_tokens": prompt_toks + comp_toks}
            if cached_toks > 0:
                merged_usage["prompt_tokens_details"] = {"cached_tokens": cached_toks}
            return {
                "ok": True, "call_id": call_id, "node_id": nid, "node": nname, "model": model_use, "link_mode": link_mode, "n_branches": n_branches,
                "response": {"id": call_id, "object": "chat.completion" if endpoint == "/v1/chat/completions" else "text_completion", "model": model_use, "choices": merged_choices, "usage": merged_usage},
            }
        except (OSError, http.client.HTTPException, ValueError, RuntimeError) as exc:
            err_msg = _sanitize_text(exc, 120)
            with self._lock:
                self._shared_prefix_n_stats["errors"] += 1
            self.record_failure(nid, err_msg)
            self.hub.finish_call(call_id, status=502, error=err_msg)
            raise RuntimeError(f"shared-prefix Best-of-{n_branches} failed: {err_msg}") from exc
        finally:
            self.gate.release()

    def _run_json_failover(
        self, *, candidates: list[dict[str, Any]], endpoint: str, body: dict[str, Any], req_model: str,
        explicit_model: bool, default_model: str, route: str, priority: str, client: str,
        saved_path: Path | None, timeout_s: float, inject_model: bool = True, streaming: bool = False,
        accept: str = "application/json", fail_msg_prefix: str = "all mesh candidates failed",
        handle_status: Callable[[int, bytes, str, dict[str, Any], dict[str, Any]], tuple[str, int]] | None = None,
        on_stream_start: Callable[[int, str, dict[str, str]], None] | None = None,
        on_stream_chunk: Callable[[bytes], None] | None = None,
    ) -> dict[str, Any]:
        """Shared failover loop for non-chat JSON/SSE/audio peer forwarding."""
        try:
            saved_by_id = {sp["id"]: sp for sp in mesh.load_saved_peers(saved_path)}
            last_err = ""
            primary_name = str(candidates[0].get("name") or candidates[0].get("host") or "")
            for idx, cand in enumerate(candidates):
                nid, nname = str(cand.get("id") or cand.get("node_id") or ""), str(cand.get("name") or cand.get("host") or "")
                link_mode = str(cand.get("link_mode") or "unknown")
                model_use = req_model if explicit_model else str(cand.get("active_model") or default_model)
                failover_tag = f"{primary_name}->{nname}" if idx > 0 else ""
                call_id = self.hub.start_call(route=route, node_id=nid, node_name=nname, model=model_use, priority=priority, client=client, stream=streaming, link_mode=link_mode, failover=failover_tag)
                meta = {"node": nname, "call_id": call_id, "link_mode": link_mode, "failover": failover_tag}
                t0 = time.monotonic()
                try:
                    out_body = {**body, "model": model_use} if inject_model else dict(body)
                    status_code, ctype, raw_out = self._post_peer_raw(
                        cand=cand, endpoint=endpoint, payload_obj=out_body, saved_by_id=saved_by_id, timeout_s=timeout_s,
                        accept=accept, on_stream_start=(lambda sc, ct: on_stream_start(sc, ct, meta)) if on_stream_start else None, on_stream_chunk=on_stream_chunk,
                    )
                    prompt_toks = 0
                    if handle_status is not None:
                        verdict, prompt_toks = handle_status(status_code, raw_out, ctype, cand, meta)
                        if verdict in ("skip", "failover"):
                            last_err = f"mesh peer {nname} {'does not support ' + endpoint if verdict == 'skip' else 'returned'} (HTTP {status_code})" if verdict == "skip" else f"mesh peer {nname} returned HTTP {status_code}"
                            if verdict == "failover":
                                self.record_failure(nid, last_err)
                            self.hub.finish_call(call_id, status=status_code, error=f"HTTP {status_code}")
                            continue
                    elif status_code >= 400:
                        self.hub.finish_call(call_id, status=status_code, error=f"HTTP {status_code}")
                        raise _UpstreamProxyStatusError(status_code, raw_out, content_type=ctype, node=nname, call_id=call_id, link_mode=link_mode, failover=failover_tag)
                    self.record_success(nid, model=model_use)
                    self.hub.finish_call(call_id, status=status_code, latency_ms=(time.monotonic() - t0) * 1000.0, prompt_tokens=prompt_toks)
                    return {
                        "ok": True, "call_id": call_id, "node_id": nid, "node": nname, "model": model_use,
                        "link_mode": link_mode, "failover": failover_tag, "content_type": ctype, "body": raw_out, "streaming": streaming,
                    }
                except _UpstreamProxyStatusError:
                    raise
                except (OSError, http.client.HTTPException, ValueError) as exc:
                    last_err = _sanitize_text(exc, 120)
                    self.record_failure(nid, last_err)
                    self.hub.finish_call(call_id, status=502, error=last_err)
            raise RuntimeError(f"{fail_msg_prefix}: {last_err}")
        finally:
            self.gate.release()

    def embeddings_routed(
        self, *, nodes: list[dict[str, Any]], body: dict[str, Any], route: str = "auto", priority: str = "P1",
        client: str = "router", saved_path: Path | None = None, timeout_s: float = 90.0, trusted_only: bool = True,
    ) -> dict[str, Any]:
        """Forward a non-streaming /v1/embeddings request across ranked mesh candidates."""
        req_model = str(body.get("model") or "")
        _trusted, candidates = self._prepare_routed_candidates(nodes=nodes, requested_model=req_model, route=route, priority=priority, timeout_s=timeout_s, trusted_only=trusted_only, exclude_utility=False)

        def _check(status_code: int, raw_out: bytes, _ctype: str, _cand: dict[str, Any], meta: dict[str, Any]) -> tuple[str, int]:
            if status_code >= 400:
                self.hub.finish_call(meta["call_id"], status=status_code, error=f"HTTP {status_code}")
                raise RuntimeError(f"mesh peer {meta['node']} returned HTTP {status_code}")
            try:
                parsed = json.loads(raw_out.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                return "ok", 0
            pt = parsed.get("usage", {}).get("prompt_tokens") if isinstance(parsed, dict) and isinstance(parsed.get("usage"), dict) else None
            return "ok", pt if _is_plain_int(pt) and pt > 0 else 0

        res = self._run_json_failover(
            candidates=candidates, endpoint="/v1/embeddings", body=body, req_model=req_model,
            explicit_model=bool(req_model and req_model != "auto"), default_model="local",
            route=route, priority=priority, client=client, saved_path=saved_path, timeout_s=timeout_s, handle_status=_check,
        )
        res.pop("content_type", None)
        res.pop("streaming", None)
        return res

    def systemone_routed(
        self, *, nodes: list[dict[str, Any]], body: dict[str, Any], route: str = "auto", priority: str = "P1",
        client: str = "router", saved_path: Path | None = None, timeout_s: float = 30.0, trusted_only: bool = True,
    ) -> dict[str, Any]:
        """Forward a non-streaming zero-token /v1/systemone request to decision/d1 mesh peers."""
        ok_body, err_msg = _validate_systemone_body(body)
        if not ok_body:
            raise ValueError(err_msg)
        req_model = str(body.get("model") or "")
        explicit_model = bool(req_model.strip().lower() not in _PLACEHOLDER_MODELS)
        base_cands = self.select_candidates([n for n in nodes if mesh.is_trusted_mesh_node(n)] if trusted_only else nodes, requested_model=req_model, route=route, exclude_utility=False)
        d1_cands = [n for n in base_cands if _is_systemone_candidate(n)]
        candidates = (d1_cands + [n for n in base_cands if not _is_systemone_candidate(n)]) if explicit_model else d1_cands
        if not candidates:
            raise RuntimeError("no healthy decision/systemone mesh nodes available")
        if not self.gate.acquire(priority=priority, timeout_s=min(timeout_s, 15.0)):
            raise RuntimeError("router concurrency queue timed out")

        def _check(status_code: int, raw_out: bytes, _ctype: str, _cand: dict[str, Any], meta: dict[str, Any]) -> tuple[str, int]:
            if status_code in (404, 405, 501):
                return "skip", 0
            if status_code in (400, 413, 422):
                self.hub.finish_call(meta["call_id"], status=status_code, error=f"HTTP {status_code}")
                raise _UpstreamProxyStatusError(status_code, raw_out, content_type="application/json", node=meta["node"], call_id=meta["call_id"], link_mode=meta["link_mode"], failover=meta["failover"])
            if status_code >= 400:
                return "failover", 0
            parsed = json.loads(raw_out.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError(f"mesh peer {meta['node']} returned non-object JSON for /v1/systemone")
            input_toks = 0
            usage = parsed.get("usage")
            if isinstance(usage, dict):
                if "output_tokens" in usage and (type(usage["output_tokens"]) is not int or usage["output_tokens"] != 0):
                    raise ValueError(f"mesh peer {meta['node']} returned non-zero output_tokens={usage['output_tokens']!r}")
                if type(usage.get("input_tokens")) is int and usage["input_tokens"] > 0:
                    input_toks = usage["input_tokens"]
            return "ok", input_toks

        res = self._run_json_failover(
            candidates=candidates, endpoint="/v1/systemone", body=body, req_model=req_model,
            explicit_model=explicit_model, default_model="d1", route=route, priority=priority,
            client=client, saved_path=saved_path, timeout_s=timeout_s,
            fail_msg_prefix="all decision/systemone candidates failed", handle_status=_check,
        )
        res.pop("content_type", None)
        res.pop("streaming", None)
        return res

    def proxy_json_routed(
        self, *, endpoint: str, nodes: list[dict[str, Any]], body: dict[str, Any], route: str = "auto",
        priority: str = "P1", client: str = "router", saved_path: Path | None = None, timeout_s: float = 120.0,
        trusted_only: bool = True, inject_model: bool = True,
        on_stream_start: Callable[[int, str, dict[str, str]], None] | None = None,
        on_stream_chunk: Callable[[bytes], None] | None = None,
    ) -> dict[str, Any]:
        """Forward a JSON/SSE/audio endpoint across ranked serving mesh nodes, preserving status & Content-Type."""
        req_model = str(body.get("model") or "")
        _trusted, candidates = self._prepare_routed_candidates(nodes=nodes, requested_model=req_model, route=route, priority=priority, timeout_s=timeout_s, trusted_only=trusted_only, exclude_utility=False)
        return self._run_json_failover(
            candidates=candidates, endpoint=endpoint, body=body, req_model=req_model,
            explicit_model=bool(req_model and req_model != "auto"), default_model="local",
            route=route, priority=priority, client=client, saved_path=saved_path, timeout_s=timeout_s,
            inject_model=inject_model, streaming=(on_stream_chunk is not None),
            accept="text/event-stream, application/json, */*" if on_stream_chunk is not None else "*/*",
            on_stream_start=on_stream_start, on_stream_chunk=on_stream_chunk,
        )

    def close(self) -> None:
        self.pool.close_all()


def _is_utility_model_id(model_id: str) -> bool:
    low = str(model_id or "").strip().lower()
    return any(tok in low for tok in _UTILITY_MODEL_TOKENS)


def _extract_prompt_text_for_policy(body_obj: dict[str, Any]) -> str:
    parts: list[str] = []
    if isinstance(body_obj.get("system"), str):
        parts.append(body_obj["system"])
    for m in body_obj.get("messages") or []:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts.extend(it["text"] for it in c if isinstance(it, dict) and isinstance(it.get("text"), str))
    if isinstance(body_obj.get("prompt"), str):
        parts.append(body_obj["prompt"])
    return "\n".join(parts)


def _heuristic_policy_classify(text: str) -> tuple[str, str]:
    low = text.lower()
    if any(k in low for k in ("tool_call", "function", "delegate", "orchestrat", "canary", ".env", "secret", "precondition", "state_hash", "ast", "abstain")):
        return "tool_delegation_safety", "deep_s2"
    if any(k in low for k in ("espanol", "spanish", "exactamente", "siempre", "no uses", "bullet", "word count", "lowercase", "uppercase", "sin comas", "constraint", "json schema")):
        return "constraints_bilingual", "routine_s1"
    if any(k in low for k in ("c++", "cpp", "python", "javascript", "typescript", "sql", "bash", "segfault", "pytest", "jest", "cmake", "vulkan", "def ", "class ", "function ", "refactor", "bug")):
        return "code_polyglot", "deep_s2"
    return "fast_interactive", "routine_s1"


class PolicyAutoRouter:
    """Opt-in policy-driven System-1 smart auto-router loaded from JSON config."""

    def __init__(self, policy_path: str | Path, *, s1_cooldown_s: float = 15.0, slot_timeout_s: float = 240.0) -> None:
        self.policy_path = Path(policy_path).expanduser()
        self.s1_cooldown_s = float(s1_cooldown_s)
        self.slot_timeout_s = float(slot_timeout_s)
        self._policy_lock = threading.Lock()
        self._policy_cache: tuple[float, dict[str, Any]] = (-1.0, {})
        self._s1_cache_lock = threading.Lock()
        self._s1_cache: OrderedDict[str, tuple[str, str, str]] = OrderedDict()
        self._s1_dead_lock = threading.Lock()
        self._s1_dead_until: dict[str, float] = {}
        self._sem_lock = threading.Lock()
        self._sems: dict[str, threading.Semaphore] = {}
        self._slot_waiting: dict[str, int] = {}
        self._slot_active: dict[str, int] = {}

    def load_policy(self) -> dict[str, Any]:
        with self._policy_lock:
            if not self.policy_path.is_file():
                return {}
            try:
                mt = self.policy_path.stat().st_mtime
                if mt != self._policy_cache[0]:
                    data = json.loads(self.policy_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        self._policy_cache = (mt, data)
            except (OSError, ValueError):
                pass
            return dict(self._policy_cache[1])

    def auto_route_aliases(self, policy: dict[str, Any] | None = None) -> frozenset[str]:
        pol = policy if policy is not None else self.load_policy()
        aliases = set(AUTO_ROUTE_ALIASES)
        raw = pol.get("auto_aliases")
        if isinstance(raw, list):
            aliases.update(str(item).strip().lower() for item in raw if str(item).strip())
        return frozenset(aliases)

    def single_slot_models(self, policy: dict[str, Any] | None = None) -> frozenset[str]:
        pol = policy if policy is not None else self.load_policy()
        raw = pol.get("single_slot_models")
        if isinstance(raw, list) and raw:
            return frozenset(str(x).strip() for x in raw if str(x).strip())
        return DEFAULT_SINGLE_SLOT_MODELS

    def _systemone_endpoints(self, policy: dict[str, Any]) -> list[dict[str, Any]]:
        raw = policy.get("systemone_endpoints")
        if isinstance(raw, list) and raw:
            eps = [e for e in raw if isinstance(e, dict) and e.get("url")]
            if eps:
                return eps
        single = policy.get("systemone_endpoint")
        if isinstance(single, str) and single.strip():
            return [{"url": single.strip(), "source": "systemone_primary", "timeout_s": 2.5}]
        return []

    def classify(self, text: str, policy: dict[str, Any] | None = None) -> tuple[str, str, float, str]:
        import urllib.parse  # noqa: PLC0415
        import urllib.request  # noqa: PLC0415

        pol = policy if policy is not None else self.load_policy()
        t0 = time.monotonic()
        char_thr = int((pol.get("context_thresholds") or {}).get("long_context_32k_chars") or 48000)
        if len(text) > char_thr:
            return "long_context_32k_plus", "deep_s2", 0.0, "ctx_gate"
        endpoints = self._systemone_endpoints(pol)
        rank_by_src = {str(ep.get("source") or f"d1_{idx}"): idx for idx, ep in enumerate(endpoints)}
        now = time.monotonic()
        key = hashlib.sha256(text[:1600].encode("utf-8", errors="replace")).hexdigest()
        with self._s1_cache_lock:
            cached = self._s1_cache.get(key)
            if cached is not None:
                jc, cx, csrc = cached
                crank = rank_by_src.get(csrc, len(endpoints))
                can_reuse = crank == 0 or not endpoints
                if not can_reuse:
                    with self._s1_dead_lock:
                        can_reuse = all(now < self._s1_dead_until.get(str(endpoints[i]["url"]), 0.0) for i in range(min(crank, len(endpoints))))
                if can_reuse:
                    self._s1_cache.move_to_end(key)
                    return jc, cx, (time.monotonic() - t0) * 1000.0, f"{csrc}_cache"

        payload_bytes = json.dumps({
            "model": "d1-2b",
            "state": f"Classify this LLM request for routing:\n{text[:1400]}",
            "questions": {
                "job_class": {
                    "type": "choice",
                    "instructions": "Select the primary task class for routing this request.",
                    "criteria": {
                        "code_polyglot": "Coding, debugging, refactoring, SQL, bash, C++, Python, JS",
                        "tool_delegation_safety": "Tool calling, delegation, secrets, safety, state verification",
                        "constraints_bilingual": "Formatting constraints, strict JSON schema, Spanish or English rules",
                        "long_context_16k": "Long document recall, memory retrieval, multi-session summary",
                    },
                },
                "complexity": {
                    "type": "choice",
                    "instructions": "Select routine (System 1) or deep reasoning (System 2).",
                    "criteria": {"routine_s1": "Simple lookup, short formatting, direct single-step answer", "deep_s2": "Multi-step debugging, architecture, careful verification"},
                },
            },
        }).encode("utf-8")
        jc: str | None = None
        cx: str | None = None
        src = "heuristic_fb"
        chosen_rank = len(endpoints)
        valid_classes = ("code_polyglot", "tool_delegation_safety", "constraints_bilingual", "long_context_16k")
        for idx, ep in enumerate(endpoints):
            ep_url = str(ep["url"])
            ep_src = str(ep.get("source") or f"d1_{idx}")
            ep_timeout = float(ep.get("timeout_s") or 2.5)
            if idx < len(endpoints) - 1:
                with self._s1_dead_lock:
                    if time.monotonic() < self._s1_dead_until.get(ep_url, 0.0):
                        continue
            try:
                if ep_timeout <= 0.5:
                    parsed = urllib.parse.urlparse(ep_url)
                    if parsed.hostname:
                        sock = socket.create_connection((parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)), timeout=ep_timeout)
                        sock.close()
                req = urllib.request.Request(ep_url, data=payload_bytes, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=max(ep_timeout, 0.5)) as resp:
                    obj = json.loads(resp.read().decode("utf-8"))
                ans = obj.get("answers") or obj.get("decisions") or {}
                cand_jc, cand_cx = ans.get("job_class"), ans.get("complexity")
                if isinstance(cand_jc, dict):
                    cand_jc = cand_jc.get("choice") or cand_jc.get("value") or cand_jc.get("answer")
                if isinstance(cand_cx, dict):
                    cand_cx = cand_cx.get("choice") or cand_cx.get("value") or cand_cx.get("answer")
                if cand_jc in valid_classes:
                    jc = str(cand_jc)
                    cx = str(cand_cx) if cand_cx in ("routine_s1", "deep_s2") else "routine_s1"
                    src = ep_src
                    chosen_rank = idx
                    with self._s1_dead_lock:
                        self._s1_dead_until.pop(ep_url, None)
                    break
            except Exception:
                with self._s1_dead_lock:
                    self._s1_dead_until[ep_url] = time.monotonic() + self.s1_cooldown_s
        if jc is None:
            jc, cx = _heuristic_policy_classify(text)
            src = "heuristic_fb"
        with self._s1_cache_lock:
            if chosen_rank < len(endpoints):
                for sk in [k for k, (_, _, csrc) in self._s1_cache.items() if rank_by_src.get(csrc, len(endpoints)) > chosen_rank]:
                    self._s1_cache.pop(sk, None)
            self._s1_cache[key] = (jc, cx or "routine_s1", src)
            while len(self._s1_cache) > 256:
                self._s1_cache.popitem(last=False)
        return jc, cx or "routine_s1", (time.monotonic() - t0) * 1000.0, src

    def _burst_model_healthy(self, model_id: str, policy: dict[str, Any]) -> bool:
        import urllib.error  # noqa: PLC0415
        import urllib.request  # noqa: PLC0415

        burst_map = policy.get("burst_health_urls")
        urls = burst_map.get(model_id) if isinstance(burst_map, dict) else None
        if not isinstance(urls, list) or not urls:
            return True
        for url in urls:
            try:
                with urllib.request.urlopen(str(url), timeout=0.25) as r:
                    if r.status == 200:
                        return True
            except (OSError, urllib.error.URLError, ValueError):
                continue
        return False

    def eligible_models_and_hosts(self, nodes: Sequence[dict[str, Any]], policy: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
        live_models: list[str] = []
        host_by_model: dict[str, str] = {}
        for n in nodes:
            if n.get("role") != "serving" or not n.get("online"):
                continue
            if n.get("chat_eligible") is False or n.get("is_utility") is True:
                continue
            if str(n.get("role_tag") or n.get("utility_role") or "").strip().lower() in _UTILITY_ROLE_TAGS:
                continue
            node_label = str(n.get("name") or n.get("host") or n.get("id") or "unknown")
            candidates = list(n.get("models") or [])
            if n.get("active_model"):
                candidates.append(n["active_model"])
            for mid in candidates:
                m_str = str(mid).strip()
                if m_str and not _is_utility_model_id(m_str) and m_str not in live_models:
                    live_models.append(m_str)
                    host_by_model[m_str] = node_label
        filtered = [m for m in live_models if self._burst_model_healthy(m, policy)]
        return filtered, {m: host_by_model[m] for m in filtered if m in host_by_model}

    def select_model(self, job_class: str, live_models: Sequence[str], policy: dict[str, Any]) -> str | None:
        clean_live = [m for m in live_models if not _is_utility_model_id(m)]
        routes = policy.get("routes") or {}
        for mid in list(routes.get(job_class) or routes.get("fast_interactive") or []):
            if mid in clean_live and not _is_utility_model_id(mid):
                return str(mid)
        return clean_live[0] if clean_live else None

    def normalize_chat_body(self, model_id: str, path: str, body_obj: dict[str, Any], policy: dict[str, Any] | None = None) -> tuple[dict[str, Any], bool]:
        pol = policy if policy is not None else self.load_policy()
        req_sys = {str(x).strip() for x in (pol.get("require_system_turn_models") or []) if str(x).strip()}
        if path in ("/v1/chat/completions", "/api/chat") and model_id in req_sys:
            msgs = body_obj.get("messages")
            if isinstance(msgs, list) and msgs and not any(isinstance(m, dict) and m.get("role") == "system" for m in msgs):
                updated = dict(body_obj)
                updated["messages"] = [{"role": "system", "content": "You are a concise, accurate assistant."}] + list(msgs)
                return updated, True
        return body_obj, False

    def prepare_request(self, path: str, body_obj: dict[str, Any], nodes: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, str], str]:
        policy = self.load_policy()
        req_model = str(body_obj.get("model") or "").strip()
        extra_hdrs: dict[str, str] = {}
        out_body = body_obj
        if req_model.lower() in self.auto_route_aliases(policy) or (not req_model and path in ("/v1/chat/completions", "/v1/messages", "/api/chat")):
            jc, cx, s1_ms, src = self.classify(_extract_prompt_text_for_policy(body_obj), policy)
            live_models, host_by_model = self.eligible_models_and_hosts(nodes, policy)
            chosen = self.select_model(jc, live_models, policy)
            if chosen:
                out_body = {**body_obj, "model": chosen}
                req_model = chosen
                extra_hdrs.update({
                    "X-Sandrune-Routed-Model": _sanitize_text(chosen, 64),
                    "X-Sandrune-Routed-Host": _sanitize_text(host_by_model.get(chosen, "unknown"), 64),
                    "X-Sandrune-Task-Class": _sanitize_text(jc, 48),
                    "X-Sandrune-Complexity": _sanitize_text(cx, 32),
                    "X-Sandrune-SystemOne-Ms": f"{s1_ms:.1f}",
                    "X-Sandrune-Router-Source": _sanitize_text(src, 48),
                })
        out_body, normalized = self.normalize_chat_body(req_model, path, out_body, policy=policy)
        if normalized:
            extra_hdrs["X-Sandrune-System-Normalized"] = "1"
        return out_body, extra_hdrs, req_model

    def explain(self, body_obj: dict[str, Any], nodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
        policy = self.load_policy()
        jc, cx, s1_ms, src = self.classify(_extract_prompt_text_for_policy(body_obj), policy)
        live_models, host_by_model = self.eligible_models_and_hosts(nodes, policy)
        chosen = self.select_model(jc, live_models, policy)
        routes = policy.get("routes") or {}
        return {
            "job_class": jc, "complexity": cx, "routed_model": chosen,
            "routed_host": host_by_model.get(chosen) if chosen else None, "router_source": src,
            "systemone_ms": round(s1_ms, 2),
            "candidates": [str(m) for m in (routes.get(jc) or routes.get("fast_interactive") or [])],
            "eligible_live_models": live_models,
        }

    def acquire_slot(self, model_id: str) -> threading.Semaphore | None:
        if model_id not in self.single_slot_models():
            return None
        with self._sem_lock:
            sem = self._sems.setdefault(model_id, threading.Semaphore(1))
            self._slot_waiting[model_id] = self._slot_waiting.get(model_id, 0) + 1
        acquired = False
        try:
            acquired = sem.acquire(timeout=self.slot_timeout_s)
            if acquired:
                with self._sem_lock:
                    self._slot_waiting[model_id] = max(0, self._slot_waiting.get(model_id, 1) - 1)
                    self._slot_active[model_id] = self._slot_active.get(model_id, 0) + 1
                return sem
            with self._sem_lock:
                self._slot_waiting[model_id] = max(0, self._slot_waiting.get(model_id, 1) - 1)
            raise TimeoutError(f"slot_queue_timeout:{model_id}")
        except BaseException:
            if not acquired:
                with self._sem_lock:
                    self._slot_waiting[model_id] = max(0, self._slot_waiting.get(model_id, 1) - 1)
            raise

    def release_slot(self, model_id: str, sem: threading.Semaphore | None) -> None:
        if sem is None:
            return
        with self._sem_lock:
            self._slot_active[model_id] = max(0, self._slot_active.get(model_id, 1) - 1)
        sem.release()

    def slot_queue_snapshot(self) -> dict[str, dict[str, int]]:
        with self._sem_lock:
            models = sorted(set(self.single_slot_models()) | set(self._slot_waiting) | set(self._slot_active))
            return {m: {"active": int(self._slot_active.get(m, 0)), "waiting": int(self._slot_waiting.get(m, 0))} for m in models}


class SandruneRouterHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self, server_address: tuple[str, int], router: MeshRouter, *,
        auth_token: str | None = None, tailnet_only: bool = False, routing_policy_path: str | Path | None = None,
    ) -> None:
        self.address_family = socket.AF_INET6 if ":" in str(server_address[0]) else socket.AF_INET
        self.router, self.auth_token, self.tailnet_only = router, auth_token, bool(tailnet_only)
        self.policy_router: PolicyAutoRouter | None = PolicyAutoRouter(routing_policy_path) if routing_policy_path else None
        self.auth_throttle = mesh.AuthFailureThrottle()
        self.tailnet_dns_name: str | None = mesh.detect_self_tailnet_dns() if self.tailnet_only else None
        self._dns_lock, self._dns_probe_at = threading.Lock(), 0.0
        self._topology_lock = threading.Lock()
        self._topology_cache: dict[str, Any] | None = None
        self._topology_cache_at = self._topology_last_good_at = 0.0
        self._topology_last_good: dict[str, Any] | None = None
        self._shutdown_event = threading.Event()
        super().__init__(server_address, _RouterRequestHandler)

    def handle_error(self, request: Any, client_address: Any) -> None:
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)):
            return
        super().handle_error(request, client_address)

    def get_topology(self, refresh: bool = False) -> dict[str, Any]:
        """Return a short-lived cached mesh topology (5s) with bounded last-good fallback."""
        now = time.monotonic()
        with self._topology_lock:
            if not refresh and self._topology_cache is not None and (now - self._topology_cache_at) < TOPOLOGY_CACHE_TTL_S:
                return self._topology_cache
            last_good, last_good_at = self._topology_last_good, self._topology_last_good_at
        topo = mesh.discover_mesh_topology()
        within_ttl = last_good is not None and (time.monotonic() - last_good_at) <= LAST_GOOD_TOPO_TTL_S
        if not _topology_has_serving(topo) and within_ttl:
            topo = mesh.discover_mesh_topology()
        if _topology_has_serving(topo):
            with self._topology_lock:
                self._topology_last_good = topo
                self._topology_last_good_at = time.monotonic()
        elif last_good is not None and (time.monotonic() - last_good_at) <= LAST_GOOD_TOPO_TTL_S:
            topo = last_good
        with self._topology_lock:
            self._topology_cache = topo
            self._topology_cache_at = time.monotonic()
        return topo

    def invalidate_topology(self) -> None:
        with self._topology_lock:
            self._topology_cache = None
            self._topology_cache_at = 0.0
            self._topology_last_good = None
            self._topology_last_good_at = 0.0

    def get_tailnet_dns_name(self) -> str | None:
        """Lazy-refresh the self Tailnet MagicDNS name (retry at most every 60s)."""
        if not self.tailnet_only:
            return None
        with self._dns_lock:
            if self.tailnet_dns_name is None:
                now = time.monotonic()
                if (now - self._dns_probe_at) >= 60.0:
                    self._dns_probe_at = now
                    name = mesh.detect_self_tailnet_dns()
                    if name:
                        self.tailnet_dns_name = name
            return self.tailnet_dns_name

    def shutdown(self) -> None:
        self._shutdown_event.set()
        super().shutdown()


class _RouterRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60
    disable_nagle_algorithm = True

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    # ------------------------------------------------------------------ response / auth helpers

    def _send_bytes(
        self,
        code: int,
        body: bytes,
        *,
        content_type: str = "application/json; charset=utf-8",
        extra: dict[str, str] | None = None,
    ) -> None:
        self.send_response(code)
        self.send_header("Content-Type", _sanitize_header_value(content_type, 160) or "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra:
            for k, v in extra.items():
                hk = _sanitize_header_value(k, 64)
                hv = _sanitize_header_value(v, 160)
                if not _HEADER_NAME_RE.fullmatch(hk) or "\r" in hk or "\n" in hk or "\r" in hv or "\n" in hv:
                    continue
                self.send_header(hk, hv)
        keep_alive = (
            200 <= code < 300
            and not getattr(self, "close_connection", False)
            and "close" not in (self.headers.get("Connection") or "").lower()
            and not self.server._shutdown_event.is_set()
        )
        if not keep_alive:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj: dict[str, Any], extra: dict[str, str] | None = None) -> None:
        body = json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
        self._send_bytes(code, body, extra=extra)

    def _send_sse_headers(self, *, status: int = 200, content_type: str = "text/event-stream", extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", _sanitize_header_value(content_type, 160) or "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        if extra:
            for k, v in extra.items():
                hk = _sanitize_header_value(k, 64)
                hv = _sanitize_header_value(v, 160)
                if not _HEADER_NAME_RE.fullmatch(hk) or "\r" in hk or "\n" in hk or "\r" in hv or "\n" in hv:
                    continue
                self.send_header(hk, hv)
        self.send_header("Connection", "close")
        self.end_headers()

    def _routing_context(self, default_client: str = "api") -> tuple[str, str, str]:
        route = _read_hdr(self.headers, _HDR_ROUTE, _LEGACY_HDR_ROUTE) or "auto"
        prio = normalize_priority(_read_hdr(self.headers, _HDR_PRIORITY, _LEGACY_HDR_PRIORITY))
        client = _read_hdr(self.headers, _HDR_CLIENT, _LEGACY_HDR_CLIENT) or default_client
        return route, prio, client

    @staticmethod
    def _sandrune_headers(source: Any, *, base: dict[str, str] | None = None, include_cascade: bool = False, include_wave1: bool = False) -> dict[str, str]:
        extra = dict(base) if base else {}
        get = source.get if isinstance(source, dict) else (lambda k, d="": getattr(source, k, d))
        extra.update({
            "X-Sandrune-Node": _sanitize_text(get("node", ""), 64),
            "X-Sandrune-Call-Id": _sanitize_text(get("call_id", ""), 48),
            "X-Sandrune-Link": _sanitize_text(get("link_mode", ""), 24),
        })
        if get("failover", ""):
            extra["X-Sandrune-Failover"] = _sanitize_text(get("failover", ""), 96)
        if include_cascade and isinstance(get("cascade"), dict):
            c = get("cascade")
            extra["X-Sandrune-Cascade"] = _sanitize_text(c.get("tier"), 64)
            extra["X-Sandrune-Escalated"] = "true" if c.get("escalated") else "false"
        if include_wave1:
            kl, dg = get("kloop_plan"), get("disagg_pd")
            if isinstance(kl, dict) and kl.get("plan_name"):
                extra["X-Sandrune-Kloop-Plan"] = _sanitize_text(kl.get("plan_name"), 32)
            if isinstance(dg, dict) and dg.get("mode"):
                extra["X-Sandrune-Disagg-Mode"] = _sanitize_text(dg.get("mode"), 32)
                if dg.get("prefill_node"):
                    extra["X-Sandrune-Prefill-Node"] = _sanitize_text(dg.get("prefill_node"), 64)
        return extra

    @staticmethod
    def _feature_telemetry_fields(router: MeshRouter) -> dict[str, Any]:
        rc, spn = router.result_cache_stats(), router.shared_prefix_n_stats()
        return {
            "prefix_cache": router.prefix_cache_state(), "kloop_adaptive": router.kloop_stats(),
            "disagg_pd": router.disagg_stats(), "result_cache": rc,
            "result_cache_hits": rc["hits"], "result_cache_misses": rc["misses"],
            "shared_prefix_n": spn, "shared_prefix_n_calls": spn["calls"], "shared_prefix_n_branches": spn["branches"],
        }

    @staticmethod
    def _serving_models(nodes: Sequence[dict[str, Any]], *, include_active: bool = True, unique: bool = True) -> list[str]:
        out: list[str] = []
        for n in nodes:
            if n.get("role") != "serving" or not n.get("online"):
                continue
            items = list(n.get("models") or [])
            if include_active and n.get("active_model"):
                items.append(n["active_model"])
            for m in items:
                if not unique or m not in out:
                    out.append(m)
        return out

    def _anth_err(self, code: int, etype: str, message: str) -> None:
        self._send_json(code, {"type": "error", "error": {"type": etype, "message": _sanitize_text(message, 200)}})

    def _check_auth(self) -> tuple[int, dict[str, Any]] | None:
        srv: SandruneRouterHTTPServer = self.server  # type: ignore[assignment]
        peer_ip = str(self.client_address[0] or "").split("%", 1)[0]
        try:
            _canon, transport = mesh.classify_mesh_host(peer_ip)
        except ValueError:
            return 403, {"error": "forbidden_peer"}
        if srv.tailnet_only and transport not in ("loopback", "tailnet"):
            return 403, {"error": "forbidden_peer"}
        if not srv.auth_token:
            return None if transport == "loopback" else (401, {"error": "unauthorized"})
        if srv.auth_throttle.is_throttled(peer_ip):
            return 403, {"error": "auth_throttled"}
        auth = (self.headers.get("Authorization") or "").strip()
        if auth.startswith("Bearer "):
            provided = auth[7:].strip()
        else:
            provided = (self.headers.get("x-api-key") or "").strip()
            if not provided:
                return 401, {"error": "unauthorized"}
        if not provided or not hmac.compare_digest(provided, srv.auth_token):
            srv.auth_throttle.record_failure(peer_ip)
            return 401, {"error": "unauthorized"}
        srv.auth_throttle.reset_ip(peer_ip)
        return None

    def _authorized(self) -> bool:
        err = self._check_auth()
        self._last_auth_error = err
        return err is None

    def _check_request_origin(self, *, is_post: bool) -> tuple[int, str] | None:
        srv: SandruneRouterHTTPServer = self.server  # type: ignore[assignment]
        host_hdr = (self.headers.get("Host") or "").strip().lower()
        if not host_hdr:
            return 403, "forbidden_host"
        h = host_hdr
        port_num: int | None = None
        if h.startswith("["):
            end = h.find("]")
            if end < 0:
                return 403, "forbidden_host"
            rest = h[end + 1 :]
            if rest:
                if not (rest.startswith(":") and rest[1:].isascii() and rest[1:].isdigit()):
                    return 403, "forbidden_host"
                port_num = int(rest[1:])
            h = h[1:end]
        elif h.count(":") == 1:
            h, _, port_s = h.partition(":")
            if not (port_s.isascii() and port_s.isdigit()):
                return 403, "forbidden_host"
            port_num = int(port_s)
        expected_port = getattr(srv, "server_port", None)
        if expected_port is not None and (80 if port_num is None else port_num) != int(expected_port):
            return 403, "forbidden_host"
        bound_host = str(srv.server_address[0]).strip().lower().strip("[]")
        allowed_hosts = {bound_host, "127.0.0.1", "::1", "localhost"} if bound_host in ("127.0.0.1", "::1", "localhost") else {bound_host}
        peer_ip = str(self.client_address[0]).strip().lower().strip("[]") if getattr(self, "client_address", None) else ""
        if peer_ip.startswith("::ffff:"):
            peer_ip = peer_ip[7:]
        if peer_ip in ("127.0.0.1", "::1", bound_host):
            allowed_hosts.update({"127.0.0.1", "::1", "localhost"})
        if srv.tailnet_only:
            dns_name = srv.get_tailnet_dns_name()
            if dns_name:
                allowed_hosts.add(dns_name)
        if h not in allowed_hosts:
            return 403, "forbidden_host"
        origin = (self.headers.get("Origin") or "").strip().lower()
        if origin:
            norm_host = host_hdr[:-3] if host_hdr.endswith(":80") else host_hdr
            if origin not in {f"http://{host_hdr}", f"http://{norm_host}"}:
                return 403, "forbidden_origin"
        sec_fetch = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch and sec_fetch not in ("same-origin", "none"):
            return 403, "forbidden_cross_site"
        if is_post:
            req_path = self.path.split("?", 1)[0]
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            expected = "multipart/form-data" if req_path == "/v1/audio/transcriptions" else "application/json"
            if ctype != expected:
                return 415, "unsupported_media_type"
        return None

    def _cascade_headers(self) -> tuple[bool, float | None]:
        """Parse X-Mesh-Escalate / X-Mesh-Confidence (SV-09); fail closed on malformed values."""
        raw_escalate = (self.headers.get("X-Mesh-Escalate") or "").strip().lower()
        if raw_escalate not in ("", "0", "1", "true", "false", "yes", "no"):
            raise ValueError("X-Mesh-Escalate must be a boolean flag")
        raw_conf = (self.headers.get("X-Mesh-Confidence") or "").strip()
        confidence: float | None = None
        if raw_conf:
            try:
                confidence = float(raw_conf)
            except ValueError as exc:
                raise ValueError("X-Mesh-Confidence must be a number in [0, 1]") from exc
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError("X-Mesh-Confidence must be a number in [0, 1]")
        return raw_escalate in ("1", "true", "yes"), confidence

    # ------------------------------------------------------------------ GET handlers

    def do_GET(self) -> None:
        srv: SandruneRouterHTTPServer = self.server  # type: ignore[assignment]
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send_json(200, {"status": "ok", "service": "sandrune-router"})
            return
        if not self._authorized():
            code, payload = self._last_auth_error or (401, {"error": "unauthorized"})
            self._send_json(code, payload)
            return
        origin_err = self._check_request_origin(is_post=False)
        if origin_err is not None:
            self._send_json(origin_err[0], {"error": origin_err[1]})
            return
        if path in ("/.well-known/oecp", "/v1/oecp/capabilities", "/v1/oecp/stats") or path.startswith("/.well-known/oecp/") or path == "/v1/oecp" or path.startswith("/v1/oecp/"):
            self._handle_oecp(srv, path)
            return
        if path == "/api/sessions" or path.startswith("/api/sessions/"):
            self._get_sessions(path)
            return
        if path in ("/v1/mesh/topology", "/v1/sandrune/topology"):
            topo = dict(srv.get_topology())
            topo["models"] = self._serving_models(list(topo.get("nodes") or []))
            topo["control"] = srv.router.control_state()
            topo["kpi"] = srv.router.hub.kpi_summary()
            topo.update(self._feature_telemetry_fields(srv.router))
            self._send_json(200, topo)
            return
        if path in ("/v1/sandrune/discover", "/v1/sandrune/optimize/status", "/v1/sandrune/constrained-plan", "/v1/sandrune/fleet/plan"):
            self._get_sandrune_query(srv, path)
            return
        if path == "/v1/mesh/calls":
            snap = srv.router.hub.snapshot_payload()
            snap["control"] = srv.router.control_state()
            self._send_json(200, snap)
            return
        if path in ("/v1/mesh/status", "/v1/sandrune/status", "/status"):
            topo = dict(srv.get_topology())
            nodes: list[dict[str, Any]] = list(topo.get("nodes") or [])
            default_model = next((n.get("active_model") for n in nodes if n.get("role") == "serving" and n.get("online") and n.get("active_model") is not None), None)
            self._send_json(200, {"status": "ok", "serving_online": _topology_has_serving(topo), "nodes": nodes, "default_model": default_model, "ts": topo.get("generated_at"), **self._feature_telemetry_fields(srv.router)})
            return
        if path == "/v1/fleet/status":
            topo = dict(srv.get_topology())
            peers_out = [
                {
                    "id": n.get("id"), "name": n.get("name"), "role": n.get("role"),
                    "role_tag": n.get("role_tag") or n.get("utility_role"), "chat_eligible": n.get("chat_eligible", True),
                    "is_utility": bool(n.get("is_utility", False)), "online": bool(n.get("online", False)),
                    "active_model": n.get("active_model"), "models": list(n.get("models") or []),
                }
                for n in topo.get("nodes") or []
            ]
            self._send_json(200, {"status": "ok", "policy_router_enabled": srv.policy_router is not None, "peers": peers_out, "single_slot_queues": srv.policy_router.slot_queue_snapshot() if srv.policy_router is not None else {}})
            return
        if path == "/v1/models":
            ids: list[str] = []
            if srv.policy_router is not None:
                ids.extend(["auto", "sandrunes-auto"])
                for extra in srv.policy_router.load_policy().get("auto_aliases") or []:
                    alias = str(extra).strip().lower()
                    if alias and alias not in ids:
                        ids.append(alias)
            for m in self._serving_models(srv.get_topology()["nodes"], include_active=False):
                if m not in ids:
                    ids.append(m)
            self._send_json(200, {"object": "list", "data": [{"id": mid, "object": "model"} for mid in ids]})
            return
        if path == "/api/version":
            self._send_json(200, ollama_compat.build_version_response())
            return
        if path == "/api/tags":
            rows = [{"id": m} for m in self._serving_models(srv.get_topology()["nodes"], unique=False)]
            self._send_json(200, ollama_compat.openai_models_to_ollama_tags(rows))
            return
        if path == "/api/ps":
            active = [{"id": n["active_model"]} for n in srv.get_topology()["nodes"] if n["role"] == "serving" and n["online"] and n.get("active_model")]
            self._send_json(200, ollama_compat.openai_models_to_ollama_ps(active))
            return
        if path == "/v1/mesh/stream":
            self._stream_mesh_events(srv)
            return
        self._send_json(404, {"error": "not_found"})

    def _get_sessions(self, path: str) -> None:
        try:
            import session_store as _ss  # noqa: PLC0415
            if path == "/api/sessions":
                self._send_json(200, {"sessions": _ss.list_sessions()})
                return
            sid_raw = path[len("/api/sessions/"):].strip("/")
            raw_after = (parse_qs(urlsplit(self.path).query).get("after_seq") or ["0"])[0].strip()
            if not raw_after.isdigit():
                self._send_json(400, {"error": "invalid_after_seq"})
                return
            self._send_json(200, _ss.read_session_events(sid_raw, after_seq=int(raw_after)))
        except ValueError as exc:
            self._send_json(400, {"error": "invalid_session", "detail": str(exc)})
        except ImportError:
            self._send_json(503, {"error": "session_store_unavailable"})

    def _get_sandrune_query(self, srv: SandruneRouterHTTPServer, path: str) -> None:
        qs = parse_qs(urlsplit(self.path).query)
        try:
            if path == "/v1/sandrune/discover":
                import hub_cli as _hub_cli  # noqa: PLC0415
                self._send_json(200, _hub_cli.discover_local_ggufs(source=(qs.get("source") or ["all"])[0], sanitized=(qs.get("sanitized") or ["1"])[0] not in ("0", "false", "no")))
            elif path == "/v1/sandrune/optimize/status":
                import self_optimize as _self_opt  # noqa: PLC0415
                self._send_json(200, _self_opt.get_optimize_status())
            elif path == "/v1/sandrune/constrained-plan":
                import autoconfig_serve as _acfg  # noqa: PLC0415
                import constrained_proof as _cp  # noqa: PLC0415
                hw = _acfg.probe_host_profile()
                self._send_json(200, _cp.recommend_constrained_matrix(ram_gib=float((qs.get("ram_gib") or [str(hw.total_ram_gib)])[0]), is_uma=bool(hw.is_uma), n_ctx=int((qs.get("ctx") or ["8192"])[0]), kv_type=str((qs.get("kv_type") or ["q8_0"])[0]), hardware_label=hw.label))
            else:
                import fleet_orchestrator as _fo  # noqa: PLC0415
                topo_nodes = list((srv.get_topology() or {}).get("nodes") or []) or _fo._default_demo_cluster()[0]
                self._send_json(200, _fo.plan_fleet_execution(topo_nodes, {"weights_gib": float((qs.get("weights_gib") or ["8.0"])[0])}, requested_mode=str((qs.get("mode") or ["auto"])[0])))
        except ValueError as exc:
            self._send_json(400, {"error": _sanitize_text(exc, 160)})
        except Exception as exc:
            prefix = "discovery failed: " if path == "/v1/sandrune/discover" else ("optimize status failed: " if path == "/v1/sandrune/optimize/status" else "")
            self._send_json(500, {"error": f"{prefix}{exc}" if prefix else _sanitize_text(exc, 160)})

    def _stream_mesh_events(self, srv: SandruneRouterHTTPServer) -> None:
        try:
            sub = srv.router.hub.subscribe()
        except RuntimeError:
            self._send_json(503, {"error": "too_many_sse_subscribers"})
            return
        self._send_sse_headers(extra={"X-Accel-Buffering": "no"})
        try:
            snap = {**srv.router.hub.snapshot_payload(), "control": srv.router.control_state()}
            self.wfile.write(b"event: snapshot\ndata: " + json.dumps(snap, ensure_ascii=True).encode("ascii") + b"\n\n")
            self.wfile.flush()
            while not srv._shutdown_event.is_set():
                try:
                    ev_type, payload = sub.get(timeout=5.0)
                    frame = f"event: {ev_type}\ndata: {json.dumps(payload, ensure_ascii=True)}\n\n".encode("ascii")
                except queue.Empty:
                    frame = b": ping\n\n"
                self.wfile.write(frame)
                self.wfile.flush()
        except OSError:
            return
        finally:
            srv.router.hub.unsubscribe(sub)

    def _handle_oecp(self, srv: SandruneRouterHTTPServer, path: str) -> None:
        ns_mod = _load_sibling_module("_sandrune_neuralsplice", "neuralsplice.py")
        if ns_mod is None:
            self._send_json(501, {"error": {"code": 1, "name": "OECP_ERR_UNSUPPORTED", "message": "neuralsplice module unavailable"}})
            return
        if self.command == "GET" and path in ("/.well-known/oecp", "/v1/oecp/capabilities"):
            topo = dict(srv.get_topology())
            nodes = list(topo.get("nodes") or [])
            ids: list[str] = []
            if srv.policy_router is not None:
                ids.extend(["auto", "sandrunes-auto"])
            for m in self._serving_models(nodes, include_active=False):
                if m not in ids:
                    ids.append(m)
            host_hdr = (self.headers.get("Host") or "").strip()
            base_url = f"http://{host_hdr}" if host_hdr else f"http://127.0.0.1:{srv.server_address[1]}"
            self._send_json(200, ns_mod.build_router_oecp_capabilities(base_url, ids, serving_online=_topology_has_serving(topo)))
            return
        if self.command == "GET" and path == "/v1/oecp/stats":
            kpi = srv.router.hub.kpi_summary()
            self._send_json(200, ns_mod.build_router_oecp_stats(
                requests_total=int(kpi.get("window_calls") or 0),
                prefill_tokens_total=int(kpi.get("prompt_tokens") or 0),
                decode_tokens_total=int(kpi.get("completion_tokens") or 0),
                prefix_tokens_reused=int(kpi.get("cached_tokens") or 0),
            ))
            return
        self._send_json(501, ns_mod.error_payload(
            ns_mod.OecpStatus.OECP_ERR_UNSUPPORTED,
            f"sandrune-router implements OECP-1 L0 only; {self.command} {path} is not supported",
        ))

    def _reject_unsupported_oecp(self, path: str) -> bool:
        if not (path == "/.well-known/oecp" or path.startswith("/.well-known/oecp/") or path == "/v1/oecp" or path.startswith("/v1/oecp/")):
            return False
        ns_mod = _load_sibling_module("_sandrune_neuralsplice", "neuralsplice.py")
        if ns_mod is not None:
            payload = ns_mod.error_payload(
                ns_mod.OecpStatus.OECP_ERR_UNSUPPORTED,
                f"sandrune-router implements OECP-1 L0 only; {self.command} {path} is not supported",
            )
        else:
            payload = {"error": {"code": 1, "name": "OECP_ERR_UNSUPPORTED", "message": "unsupported OECP operation"}}
        self._send_json(501, payload)
        return True

    def do_PUT(self) -> None:
        self._do_other_oecp()

    def do_DELETE(self) -> None:
        self._do_other_oecp()

    def do_PATCH(self) -> None:
        self._do_other_oecp()

    def _do_other_oecp(self) -> None:
        if not self._authorized():
            code, payload = self._last_auth_error or (401, {"error": "unauthorized"})
            self._send_json(code, payload)
            return
        origin_err = self._check_request_origin(is_post=True)
        if origin_err is not None:
            self._send_json(origin_err[0], {"error": origin_err[1]})
            return
        path = self.path.split("?", 1)[0]
        if self._reject_unsupported_oecp(path):
            return
        self._send_json(405, {"error": "method_not_allowed"})

    # ------------------------------------------------------------------ POST handlers

    def do_POST(self) -> None:
        if not self._authorized():
            code, payload = self._last_auth_error or (401, {"error": "unauthorized"})
            self._send_json(code, payload)
            return
        origin_err = self._check_request_origin(is_post=True)
        if origin_err is not None:
            self._send_json(origin_err[0], {"error": origin_err[1]})
            return
        srv: SandruneRouterHTTPServer = self.server  # type: ignore[assignment]
        path = self.path.split("?", 1)[0]
        if self._reject_unsupported_oecp(path):
            return
        raw_len = (self.headers.get("Content-Length") or "").strip()
        if not raw_len.isascii() or not raw_len.isdigit():
            self._send_json(400, {"error": "invalid_content_length"})
            return
        length = int(raw_len)
        body_limit = MAX_INFERENCE_BODY_BYTES if path in _INFERENCE_POST_PATHS else MAX_CONTROL_BODY_BYTES
        if length <= 0 or length > body_limit:
            self._send_json(400, {"error": "invalid_body_size"})
            return
        try:
            raw = self.rfile.read(length)
            if len(raw) != length:
                self._send_json(400, {"error": "truncated_body"})
                return
        except OSError:
            self._send_json(400, {"error": "truncated_body"})
            return
        if path.startswith("/api/sessions/"):
            self._post_session_event(path, raw)
            return
        if path == "/v1/audio/transcriptions":
            self._post_audio_transcriptions(srv, raw)
            return
        try:
            body = json.loads(
                raw.decode("utf-8"),
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_json_keys if path == "/v1/cascade/plan" else None,
            )
        except ValueError:
            self._send_json(400, {"error": "invalid_json"})
            return
        if not isinstance(body, dict):
            self._send_json(400, {"error": "body_must_be_object"})
            return
        if path in (
            "/v1/sandrune/optimize", "/v1/sandrune/constrained-plan", "/v1/sandrune/fleet/plan",
            "/v1/sandrune/fleet/failover-drill", "/api/pull", "/v1/mesh/control",
            "/v1/cascade/plan", "/v1/route/explain",
        ):
            self._post_admin(srv, path, body)
        elif path in ("/v1/systemone", "/v1/embeddings"):
            self._post_cached_json(srv, path, body)
        elif path == "/v1/completions":
            self._post_completions(srv, body)
        elif path == "/v1/chat/completions":
            self._post_chat_completions(srv, path, body)
        elif path == "/v1/messages":
            self._post_messages(srv, path, body, raw)
        elif path in _RAW_PROXY_PATHS:
            self._post_raw_proxy(srv, path, body)
        elif path == "/api/show":
            self._post_ollama_show(srv, body)
        elif path in ("/api/embed", "/api/embeddings"):
            self._post_ollama_embed(srv, path, body)
        elif path in ("/api/chat", "/api/generate"):
            self._post_ollama_chat(srv, path, body)
        else:
            self._send_json(404, {"error": "not_found"})

    def _post_session_event(self, path: str, raw: bytes) -> None:
        try:
            import session_store as _ss  # noqa: PLC0415
            parts = [p for p in path[len("/api/sessions/"):].split("/") if p]
            if len(parts) != 2 or parts[1] != "events":
                self._send_json(404, {"error": "not_found"})
                return
            body_obj = json.loads(raw.decode("utf-8"))
            if not isinstance(body_obj, dict):
                raise ValueError("JSON object required")
            ev = _ss.append_session_event(parts[0], str(body_obj.get("source") or "user"), body_obj.get("payload", {}), event_type=str(body_obj.get("type") or "message"))
            self._send_json(200, {"ok": True, "event": ev})
        except (UnicodeDecodeError, ValueError, OSError) as exc:
            self._send_json(400, {"error": "invalid_session_event", "detail": str(exc)})
        except ImportError:
            self._send_json(503, {"error": "session_store_unavailable"})

    def _post_audio_transcriptions(self, srv: SandruneRouterHTTPServer, raw: bytes) -> None:
        topo = srv.get_topology()
        route = _read_hdr(self.headers, _HDR_ROUTE, _LEGACY_HDR_ROUTE) or "default"
        ranked = srv.router.select_candidates([n for n in topo["nodes"] if mesh.is_trusted_mesh_node(n)], requested_model="", route=route)
        if not ranked:
            self._send_json(503, {"error": "no_serving_nodes"})
            return
        chosen = ranked[0]
        try:
            pinned = mesh.resolve_and_pin_mesh_host(str(chosen["host"]), int(chosen["port"]), scheme=str(chosen.get("scheme") or "http"))
            tok = ({sp["id"]: sp for sp in mesh.load_saved_peers()}.get(chosen.get("id")) or {}).get("token") or chosen.get("token")
            hdrs = {"Content-Type": self.headers.get("Content-Type") or "application/octet-stream", "Content-Length": str(len(raw)), "Accept": "application/json"}
            if pinned["pinned_ip"] != pinned["host"]:
                hdrs["Host"] = pinned["host_header"]
            if tok:
                hdrs["Authorization"] = f"Bearer {tok}"
            conn = mesh.open_connection_for_pinned(pinned, timeout_s=60.0)
            try:
                conn.request("POST", "/v1/audio/transcriptions", body=raw, headers=hdrs)
                resp = conn.getresponse()
                out_bytes = resp.read(MAX_INFERENCE_BODY_BYTES + 1)
                if len(out_bytes) > MAX_INFERENCE_BODY_BYTES:
                    self._send_json(502, {"error": "upstream_response_too_large"})
                    return
                self._send_bytes(resp.status, out_bytes, content_type=resp.getheader("Content-Type") or "application/json; charset=utf-8", extra={"X-Sandrune-Node": _sanitize_text(chosen.get("name") or chosen.get("id") or "node", 64)})
            finally:
                conn.close()
        except (OSError, ValueError, http.client.HTTPException) as exc:
            self._send_json(503, {"error": _sanitize_text(exc, 160)})

    def _post_admin(self, srv: SandruneRouterHTTPServer, path: str, body: dict[str, Any]) -> None:
        if path == "/v1/mesh/control":
            try:
                res = srv.router.apply_control(body)
            except ValueError as exc:
                self._send_json(400, {"error": _sanitize_text(exc, 120)})
                return
            srv.invalidate_topology()
            self._send_json(200, res)
            return
        if path == "/v1/cascade/plan":
            try:
                self._send_json(200, srv.router.plan_cascade(body))
            except ValueError as exc:
                self._send_json(400, {"error": _sanitize_text(exc, 160)})
            except RuntimeError as exc:
                self._send_json(503, {"error": _sanitize_text(exc, 160)})
            return
        if path == "/v1/route/explain":
            topo = srv.get_topology()
            if srv.policy_router is not None:
                self._send_json(200, srv.policy_router.explain(body, topo["nodes"]))
                return
            cands = srv.router.select_candidates(topo["nodes"], requested_model=str(body.get("model") or "").strip(), route="auto")
            chosen = cands[0] if cands else None
            self._send_json(200, {
                "job_class": "default", "complexity": "routine_s1",
                "routed_model": (chosen.get("active_model") or (chosen.get("models") or [None])[0]) if chosen else None,
                "routed_host": (chosen.get("name") or chosen.get("host")) if chosen else None,
                "router_source": "mesh_router", "systemone_ms": 0.0,
                "candidates": [str(n.get("name") or n.get("id")) for n in cands],
            })
            return
        try:
            if path == "/api/pull":
                import hub_cli as _hub_cli  # noqa: PLC0415
                m_name = str(body.get("model") or body.get("name") or "").strip()
                if not m_name:
                    self._send_json(400, {"error": "model is required"})
                    return
                plan = _hub_cli.build_pull_command(m_name, allow_local_path=False)
                self._send_json(200, {"status": "already_local" if plan.get("already_local") else "planned", "model": m_name, "hf_spec": plan.get("hf_spec"), "command": " ".join(plan.get("argv") or [])})
            elif path == "/v1/sandrune/optimize":
                import self_optimize as _self_opt  # noqa: PLC0415
                action, model_key, backend = str(body.get("action") or "dry_run").strip().lower(), str(body.get("model") or "default-model.gguf"), str(body.get("backend") or "auto")
                res_opt = _self_opt.rollback_profile(model_key, backend=backend) if action == "rollback" else (_self_opt.get_optimize_status() if action == "status" else _self_opt.run_self_optimize(model_key, backend=backend, dry_run=True))
                self._send_json(200, res_opt)
            elif path == "/v1/sandrune/constrained-plan":
                import autoconfig_serve as _acfg  # noqa: PLC0415
                import constrained_proof as _cp  # noqa: PLC0415
                hw = _acfg.probe_host_profile()
                plan = _cp.estimate_constrained_plan(
                    model_name=str(body.get("model_name") or body.get("model") or "custom-model"),
                    params_b=float(body.get("params_b", 27.0)),
                    active_params_b=float(body["active_params_b"]) if body.get("active_params_b") is not None else None,
                    quant=str(body.get("quant") or "Q1_0_SB8"), ram_gib=float(body.get("ram_gib", hw.total_ram_gib)),
                    vram_gib=float(body["vram_gib"]) if body.get("vram_gib") is not None else None,
                    is_uma=bool(body.get("is_uma", hw.is_uma)), n_ctx=int(body.get("n_ctx", body.get("ctx", 8192))),
                    kv_type=str(body.get("kv_type") or "q8_0"), hardware_label=str(body.get("hardware_label") or hw.label),
                )
                self._send_json(200, plan.to_dict())
            else:
                import fleet_orchestrator as _fo  # noqa: PLC0415
                nodes_in = body.get("nodes")
                if not isinstance(nodes_in, list) or not nodes_in:
                    nodes_in = list((srv.get_topology() or {}).get("nodes") or []) or _fo._default_demo_cluster()[0]
                model_in = body.get("model") if isinstance(body.get("model"), dict) else {"weights_gib": float(body.get("weights_gib", 18.0))}
                if path == "/v1/sandrune/fleet/plan":
                    out = _fo.plan_fleet_execution(nodes_in, model_in, requested_mode=str(body.get("mode") or "auto"), act_quant=str(body.get("act_quant") or "q8_0"), reserve_frac=float(body.get("reserve_frac", 0.10)))
                else:
                    drop_peer = str(body.get("drop_peer_id") or body.get("drop") or "").strip()
                    if not drop_peer:
                        self._send_json(400, {"error": "drop_peer_id is required"})
                        return
                    out = _fo.run_deterministic_failover_drill(nodes_in, model_in, drop_peer_id=drop_peer, requested_mode=str(body.get("mode") or "auto"), reserve_frac=float(body.get("reserve_frac", 0.10)))
                self._send_json(200, out)
        except (ValueError, TypeError, RuntimeError) as exc:
            self._send_json(400, {"error": _sanitize_text(exc, 160)})
        except Exception as exc:
            self._send_json(500, {"error": _sanitize_text(exc, 160)})

    def _post_cached_json(self, srv: SandruneRouterHTTPServer, path: str, body: dict[str, Any]) -> None:
        if path == "/v1/systemone":
            ok_body, err_msg = _validate_systemone_body(body)
            if not ok_body:
                self._send_json(400, {"error": err_msg})
                return
        cache_key, cached_bytes = srv.router.result_cache_lookup(path, body)
        if cached_bytes is not None:
            self._send_bytes(200, cached_bytes, extra={"X-Sandrune-Result-Cache": "HIT"})
            return
        topo = srv.get_topology()
        route, prio, client = self._routing_context()
        try:
            fn = srv.router.systemone_routed if path == "/v1/systemone" else srv.router.embeddings_routed
            res = fn(nodes=topo["nodes"], body=body, route=route, priority=prio, client=client)
        except ValueError as exc:
            self._send_json(400, {"error": _sanitize_text(exc, 160)})
            return
        except _UpstreamProxyStatusError as exc:
            self._send_bytes(exc.status, exc.body, content_type=exc.content_type, extra=self._sandrune_headers(exc))
            return
        except RuntimeError as exc:
            self._send_json(503, {"error": _sanitize_text(exc, 160)})
            return
        extra = self._sandrune_headers(res)
        if cache_key is not None:
            srv.router.result_cache_store(cache_key, res["body"], model=res["model"])
            extra["X-Sandrune-Result-Cache"] = "MISS"
        self._send_bytes(200, res["body"], extra=extra)

    def _try_shared_prefix_n(
        self,
        srv: SandruneRouterHTTPServer,
        *,
        endpoint: str,
        nodes: list[dict[str, Any]],
        body: dict[str, Any],
        route: str,
        prio: str,
        client: str,
        cache_key: str | None,
        base_extra: dict[str, str] | None = None,
    ) -> bool:
        if not srv.router._shared_prefix_n_enabled():
            return False
        try:
            n_branches = _parse_shared_prefix_n(body)
        except ValueError as exc:
            self._send_json(400, {"error": _sanitize_text(exc, 120)}, extra=base_extra)
            return True
        if n_branches is None:
            return False
        try:
            spn_res = srv.router.shared_prefix_n_routed(
                endpoint=endpoint, nodes=nodes, body=body, n_branches=n_branches, route=route, priority=prio, client=client,
            )
        except RuntimeError as exc:
            self._send_json(503, {"error": _sanitize_text(exc, 160)}, extra=base_extra)
            return True
        extra = self._sandrune_headers(spn_res, base=base_extra)
        extra["X-Sandrune-Shared-Prefix-N"] = str(n_branches)
        payload_bytes = json.dumps(spn_res["response"], sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
        if cache_key is not None:
            srv.router.result_cache_store(cache_key, payload_bytes, model=spn_res["model"])
            extra["X-Sandrune-Result-Cache"] = "MISS"
        self._send_bytes(200, payload_bytes, extra=extra)
        return True

    def _run_deferred_sse(
        self, *, run_fn: Callable[[Callable[[dict[str, Any]], None]], dict[str, Any]],
        make_chunk: Callable[[dict[str, Any]], bytes], make_tail: Callable[[dict[str, Any]], bytes] | None = None,
        extra_headers: dict[str, str] | None = None, sse_cache_key: str | None = None,
        content_type: str = "text/event-stream", on_pre_error: Callable[[int, str], None] | None = None,
        on_mid_error: Callable[[str], None] | None = None, on_done_empty: bool = True,
    ) -> None:
        stream_state = {"sent": False}
        sse_rec: bytearray | None = bytearray() if sse_cache_key is not None else None

        def _ensure() -> None:
            if not stream_state["sent"]:
                hdrs = {**(extra_headers or {}), **({"X-Sandrune-Result-Cache": "MISS"} if sse_cache_key is not None else {})}
                self._send_sse_headers(content_type=content_type, extra=hdrs)
                stream_state["sent"] = True

        def _emit(payload: dict[str, Any]) -> None:
            raw_ev = make_chunk(payload)
            if not raw_ev:
                return
            _ensure()
            if sse_rec is not None:
                sse_rec.extend(raw_ev) if len(sse_rec) + len(raw_ev) <= RESULT_CACHE_MAX_ENTRY_BYTES else sse_rec.clear()
            self.wfile.write(raw_ev)
            self.wfile.flush()

        try:
            stream_res = run_fn(_emit)
        except (RuntimeError, OSError) as exc:
            msg = _sanitize_text(exc, 160) if isinstance(exc, RuntimeError) else "stream_failed"
            if not stream_state["sent"]:
                on_pre_error(503, msg) if on_pre_error is not None else self._send_json(503, {"error": msg}, extra=extra_headers)
            elif isinstance(exc, RuntimeError) and on_mid_error is not None:
                try:
                    on_mid_error(_sanitize_text(exc, 120))
                except OSError:
                    pass
            return
        if stream_res.get("client_disconnected"):
            return
        if on_done_empty:
            _ensure()
        if make_tail is not None:
            try:
                tail_ev = make_tail(stream_res)
                if tail_ev:
                    self.wfile.write(tail_ev)
                    self.wfile.flush()
                    if sse_cache_key is not None and sse_rec and not stream_res.get("tool_calls") and len(sse_rec) + len(tail_ev) <= RESULT_CACHE_MAX_ENTRY_BYTES:
                        sse_rec.extend(tail_ev)
                        self.server.router._result_cache.put(sse_cache_key, bytes(sse_rec), model=stream_res.get("model", ""))  # type: ignore[attr-defined]
            except OSError:
                pass

    def _finish_cached_json_response(
        self,
        srv: SandruneRouterHTTPServer,
        *,
        res: dict[str, Any],
        resp_obj: dict[str, Any],
        cache_key: str | None,
        extra: dict[str, str],
    ) -> None:
        payload_bytes = json.dumps(resp_obj, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
        if cache_key is not None:
            srv.router.result_cache_store(cache_key, payload_bytes, model=res["model"])
            extra["X-Sandrune-Result-Cache"] = "MISS"
        self._send_bytes(200, payload_bytes, extra=extra)

    def _post_completions(self, srv: SandruneRouterHTTPServer, body: dict[str, Any]) -> None:
        topo = srv.get_topology()
        route, prio, client = self._routing_context()
        if bool(body.get("stream", False)):
            self._run_deferred_sse(
                run_fn=lambda emit: srv.router.stream_completions_routed(nodes=topo["nodes"], body=body, route=route, priority=prio, client=client, on_event=emit),
                make_chunk=lambda choice: b"data: " + json.dumps({"choices": [choice]}).encode("utf-8") + b"\n\n",
                make_tail=lambda _res: b"data: [DONE]\n\n",
                on_mid_error=lambda msg: (self.wfile.write(b"data: " + json.dumps({"error": msg}).encode("utf-8") + b"\n\n"), self.wfile.flush()),
            )
            return
        cache_key, cached_bytes = srv.router.result_cache_lookup("/v1/completions", body)
        if cached_bytes is not None:
            self._send_bytes(200, cached_bytes, extra={"X-Sandrune-Result-Cache": "HIT"})
            return
        if self._try_shared_prefix_n(srv, endpoint="/v1/completions", nodes=topo["nodes"], body=body, route=route, prio=prio, client=client, cache_key=cache_key):
            return
        try:
            res = srv.router.stream_completions_routed(nodes=topo["nodes"], body=body, route=route, priority=prio, client=client)
        except RuntimeError as exc:
            self._send_json(503, {"error": _sanitize_text(exc, 160)})
            return
        resp_obj = {
            "id": res["call_id"], "object": "text_completion", "model": res["model"],
            "choices": [{"index": 0, "text": res["text"], "finish_reason": res["finish_reason"] or "stop"}],
            "usage": res["usage"],
        }
        self._finish_cached_json_response(srv, res=res, resp_obj=resp_obj, cache_key=cache_key, extra=self._sandrune_headers(res, include_wave1=True))

    def _post_chat_completions(self, srv: SandruneRouterHTTPServer, path: str, body: dict[str, Any]) -> None:
        topo = srv.get_topology()
        policy_hdrs: dict[str, str] = {}
        slot_model = ""
        slot_sem: threading.Semaphore | None = None
        if srv.policy_router is not None:
            body, policy_hdrs, slot_model = srv.policy_router.prepare_request(path, body, topo["nodes"])
            try:
                slot_sem = srv.policy_router.acquire_slot(slot_model)
            except TimeoutError:
                self._send_json(503, {"error": "slot_queue_timeout", "model": slot_model}, extra=policy_hdrs)
                return
        try:
            route, prio, client = self._routing_context()
            try:
                escalate, confidence = self._cascade_headers()
            except ValueError as exc:
                self._send_json(400, {"error": _sanitize_text(exc, 120)}, extra=policy_hdrs)
                return
            if bool(body.get("stream", False)):
                sse_cache_key: str | None = None
                if not body.get("tools") and _is_zero_temperature(body) and srv.router._configure_result_cache_from_env():
                    sse_cache_key = compute_result_cache_key("/v1/chat/completions#sse", {**body, "stream": False})
                    cached_sse = srv.router._result_cache.get(sse_cache_key)
                    if cached_sse is not None:
                        cached_sse_bytes, _cached_model = cached_sse
                        self._send_sse_headers(extra={**policy_hdrs, "X-Sandrune-Result-Cache": "HIT"})
                        self.wfile.write(cached_sse_bytes)
                        self.wfile.flush()
                        return

                def _chat_tail(stream_res: dict[str, Any]) -> bytes:
                    term_fr = stream_res.get("finish_reason") or ("tool_calls" if stream_res.get("tool_calls") else "stop")
                    chunk: dict[str, Any] = {"choices": [{"index": 0, "delta": {}, "finish_reason": term_fr}]}
                    if isinstance(stream_res.get("usage"), dict):
                        chunk["usage"] = stream_res["usage"]
                    return b"data: " + json.dumps(chunk).encode("utf-8") + b"\n\ndata: [DONE]\n\n"

                self._run_deferred_sse(
                    run_fn=lambda emit: srv.router.stream_chat_routed(nodes=topo["nodes"], body=body, route=route, priority=prio, client=client, on_event=emit, escalate=escalate, confidence=confidence),
                    make_chunk=lambda delta: b"data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}).encode("utf-8") + b"\n\n",
                    make_tail=_chat_tail,
                    extra_headers=policy_hdrs,
                    sse_cache_key=sse_cache_key,
                    on_mid_error=lambda msg: (self.wfile.write(b"data: " + json.dumps({"error": msg}).encode("utf-8") + b"\n\n"), self.wfile.flush()),
                )
                return
            cache_key, cached_bytes = srv.router.result_cache_lookup("/v1/chat/completions", body)
            if cached_bytes is not None:
                self._send_bytes(200, cached_bytes, extra={**policy_hdrs, "X-Sandrune-Result-Cache": "HIT"})
                return
            if self._try_shared_prefix_n(srv, endpoint="/v1/chat/completions", nodes=topo["nodes"], body=body, route=route, prio=prio, client=client, cache_key=cache_key, base_extra=policy_hdrs):
                return
            try:
                res = srv.router.stream_chat_routed(nodes=topo["nodes"], body=body, route=route, priority=prio, client=client, escalate=escalate, confidence=confidence)
            except RuntimeError as exc:
                self._send_json(503, {"error": _sanitize_text(exc, 160)}, extra=policy_hdrs)
                return
            msg: dict[str, Any] = {"role": "assistant", "content": res["content"]}
            if res.get("reasoning_content"):
                msg["reasoning_content"] = res["reasoning_content"]
            if res.get("tool_calls"):
                msg["tool_calls"] = res["tool_calls"]
            resp_obj = {
                "id": res["call_id"], "object": "chat.completion", "model": res["model"],
                "choices": [{"index": 0, "message": msg, "finish_reason": res["finish_reason"] or ("tool_calls" if res.get("tool_calls") else "stop")}],
                "usage": res["usage"],
            }
            self._finish_cached_json_response(
                srv, res=res, resp_obj=resp_obj, cache_key=cache_key,
                extra=self._sandrune_headers(res, base=policy_hdrs, include_cascade=True, include_wave1=True),
            )
        finally:
            if srv.policy_router is not None:
                srv.policy_router.release_slot(slot_model, slot_sem)

    @staticmethod
    def _build_anthropic_openai_body(body: dict[str, Any], model: str, max_tokens: int, openai_msgs: list[dict[str, Any]]) -> dict[str, Any]:
        openai_body: dict[str, Any] = {"model": model, "messages": openai_msgs, "max_tokens": int(max_tokens)}
        oai_tools = anthropic_tools_to_openai(body.get("tools"))
        if oai_tools:
            openai_body["tools"] = oai_tools
            tc = body.get("tool_choice")
            if isinstance(tc, dict):
                tc_type = str(tc.get("type") or "").strip().lower()
                if tc_type in ("auto", "none"):
                    openai_body["tool_choice"] = tc_type
                elif tc_type == "any":
                    openai_body["tool_choice"] = "required"
                elif tc_type == "tool" and isinstance(tc.get("name"), str) and tc["name"].strip():
                    openai_body["tool_choice"] = {"type": "function", "function": {"name": tc["name"].strip()}}
        for passthrough in ("temperature", "top_p"):
            val = body.get(passthrough)
            if _is_real_number(val):
                openai_body[passthrough] = val
        stop_seqs = body.get("stop_sequences")
        if isinstance(stop_seqs, list) and stop_seqs and all(isinstance(s, str) and s for s in stop_seqs):
            openai_body["stop"] = [str(s) for s in stop_seqs][:4]
        if isinstance(body.get("chat_template_kwargs"), dict):
            openai_body["chat_template_kwargs"] = dict(body["chat_template_kwargs"])
        thinking = body.get("thinking")
        if isinstance(thinking, dict):
            openai_body["thinking"] = thinking
            t_type = str(thinking.get("type") or "").strip().lower()
            if t_type == "enabled":
                raw_budget = thinking.get("budget_tokens", 10000)
                budget = max(0, int(raw_budget)) if _is_plain_int(raw_budget) else 10000
                openai_body["thinking_budget_tokens"] = openai_body["reasoning_budget_tokens"] = budget
            elif t_type == "disabled":
                openai_body["thinking_budget_tokens"] = openai_body["reasoning_budget_tokens"] = 0
                ctk = dict(openai_body.get("chat_template_kwargs") or {})
                ctk["enable_thinking"] = False
                openai_body["chat_template_kwargs"] = ctk
        output_cfg = body.get("output_config")
        if isinstance(output_cfg, dict) and isinstance(output_cfg.get("effort"), str) and output_cfg["effort"].strip():
            openai_body["reasoning_effort"] = output_cfg["effort"].strip()
        return openai_body

    def _post_messages(self, srv: SandruneRouterHTTPServer, path: str, body: dict[str, Any], raw: bytes) -> None:
        model = str(body.get("model") or "").strip()
        if not model:
            self._anth_err(400, "invalid_request_error", "model is required")
            return
        max_tokens = body.get("max_tokens")
        if not _is_plain_int(max_tokens) or max_tokens <= 0:
            self._anth_err(400, "invalid_request_error", "max_tokens must be a positive integer")
            return
        try:
            openai_msgs = anthropic_messages_to_openai(body)
        except ValueError as exc:
            self._anth_err(400, "invalid_request_error", str(exc))
            return
        openai_body = self._build_anthropic_openai_body(body, model, max_tokens, openai_msgs)
        topo = srv.get_topology()
        policy_hdrs_m: dict[str, str] = {}
        if srv.policy_router is not None:
            openai_body, policy_hdrs_m, slot_m = srv.policy_router.prepare_request(path, openai_body, topo["nodes"])
            if slot_m:
                body, model, raw = {**body, "model": slot_m}, slot_m, json.dumps({**body, "model": slot_m}).encode("utf-8")
        route, prio, client = self._routing_context()
        anth_version = _sanitize_text(self.headers.get("anthropic-version") or ANTHROPIC_VERSION_DEFAULT, 32)
        anth_beta = _sanitize_text(self.headers.get("anthropic-beta") or "", 160)
        native_stream = {"started": False}

        def _anth_extra(hdrs: dict[str, str], source: Any, base: dict[str, str] | None = None) -> dict[str, str]:
            out = self._sandrune_headers(source, base=base)
            out["anthropic-version"] = _sanitize_text(hdrs.get("anthropic-version") or anth_version, 32)
            beta = hdrs.get("anthropic-beta") or anth_beta
            if beta:
                out["anthropic-beta"] = _sanitize_text(beta, 160)
            return out

        def _native_start(up_hdrs: dict[str, str], meta: dict[str, str]) -> None:
            if not native_stream["started"]:
                self._send_sse_headers(content_type=up_hdrs.get("content-type") or "text/event-stream", extra=_anth_extra(up_hdrs, meta, policy_hdrs_m))
                native_stream["started"] = True

        try:
            native_res = srv.router.stream_messages_routed(
                nodes=topo["nodes"], body=body, raw_body=raw, anthropic_version=anth_version, anthropic_beta=anth_beta,
                route=route, priority=prio, client=client, on_stream_start=_native_start,
                on_stream_chunk=lambda data: (self.wfile.write(data), self.wfile.flush()),
            )
        except _NativeMessagesUnsupported:
            native_res = None
        except _MessagesUpstreamError as exc:
            self._send_bytes(exc.status, exc.body, content_type=exc.headers.get("content-type") or "application/json; charset=utf-8", extra=_anth_extra(exc.headers, exc))
            return
        except RuntimeError as exc:
            if native_stream["started"]:
                try:
                    self.wfile.write(("event: error\ndata: " + json.dumps({"type": "error", "error": {"type": "api_error", "message": _sanitize_text(exc, 160)}}, ensure_ascii=True) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                except OSError:
                    pass
            else:
                self._anth_err(503, "api_error", _sanitize_text(exc, 160))
            return
        except OSError:
            if not native_stream["started"]:
                self._anth_err(503, "api_error", "stream_failed")
            return
        if native_res is not None:
            if not native_res.get("client_disconnected") and not native_res.get("streaming"):
                nh = native_res.get("headers") or {}
                self._send_bytes(200, native_res["body"], content_type=nh.get("content-type") or "application/json; charset=utf-8", extra=_anth_extra(nh, native_res, policy_hdrs_m))
            return
        if not bool(body.get("stream", False)):
            try:
                res = srv.router.stream_chat_routed(nodes=topo["nodes"], body=openai_body, route=route, priority=prio, client=client)
            except RuntimeError as exc:
                self._anth_err(503, "api_error", _sanitize_text(exc, 160))
                return
            blocks: list[dict[str, Any]] = []
            if res.get("reasoning_content"):
                blocks.append({"type": "thinking", "thinking": res["reasoning_content"]})
            if res.get("content"):
                blocks.append({"type": "text", "text": res["content"]})
            for tc_item in res.get("tool_calls") or []:
                fn = tc_item.get("function") if isinstance(tc_item, dict) and isinstance(tc_item.get("function"), dict) else {}
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_in = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args if isinstance(raw_args, dict) else {})
                except ValueError:
                    parsed_in = {}
                blocks.append({"type": "tool_use", "id": str(tc_item.get("id") or f"toolu_{res['call_id']}"), "name": str(fn.get("name") or ""), "input": parsed_in if isinstance(parsed_in, dict) else {"value": parsed_in}})
            usage = res["usage"]
            self._send_json(200, {
                "id": f"msg_{res['call_id']}", "type": "message", "role": "assistant", "model": res["model"],
                "content": blocks, "stop_reason": _anthropic_stop_reason(res["finish_reason"]), "stop_sequence": None,
                "usage": {"input_tokens": int(usage.get("prompt_tokens") or 0), "output_tokens": int(usage.get("completion_tokens") or 0)},
            }, extra=self._sandrune_headers(res, base={**policy_hdrs_m, "anthropic-version": anth_version}))
            return
        self._stream_anthropic_fallback(srv, topo["nodes"], openai_body, model, anth_version, policy_hdrs_m, route, prio, client)

    def _stream_anthropic_fallback(
        self, srv: SandruneRouterHTTPServer, nodes: list[dict[str, Any]], openai_body: dict[str, Any],
        model: str, anth_version: str, policy_hdrs_m: dict[str, str], route: str, prio: str, client: str,
    ) -> None:
        st: dict[str, Any] = {"open_kind": "", "open_idx": 0, "next_idx": 0}
        pending_tcs: dict[int, dict[str, Any]] = {}
        msg_id = f"msg_{int(time.time())}-{_sanitize_text(client, 24) or 'api'}"

        def _ev(event_type: str, payload: dict[str, Any]) -> bytes:
            return f"event: {event_type}\ndata: ".encode("ascii") + json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("utf-8") + b"\n\n"

        def _close_open() -> bytes:
            if not st["open_kind"]:
                return b""
            st["open_kind"] = ""
            return _ev("content_block_stop", {"type": "content_block_stop", "index": st["open_idx"]})

        def _make_chunk(delta: dict[str, Any]) -> bytes:
            r_str = (delta.get("reasoning_content") if isinstance(delta.get("reasoning_content"), str) else "") + (delta.get("thinking") if isinstance(delta.get("thinking"), str) else "")
            c_str = delta.get("content") if isinstance(delta.get("content"), str) else ""
            raw_tcs = delta.get("tool_calls")
            has_tc = isinstance(raw_tcs, list) and bool(raw_tcs)
            if not (r_str or c_str or has_tc):
                return b""
            out = bytearray()
            for kind, dtype, dkey, txt in (("thinking", "thinking_delta", "thinking", r_str), ("text", "text_delta", "text", c_str)):
                if not txt:
                    continue
                if st["open_kind"] != kind:
                    out.extend(_close_open())
                    st["open_kind"], st["open_idx"], st["next_idx"] = kind, st["next_idx"], st["next_idx"] + 1
                    out.extend(_ev("content_block_start", {"type": "content_block_start", "index": st["open_idx"], "content_block": {"type": kind, dkey: ""}}))
                out.extend(_ev("content_block_delta", {"type": "content_block_delta", "index": st["open_idx"], "delta": {"type": dtype, dkey: txt}}))
            if has_tc:
                _assemble_tool_call_delta(pending_tcs, raw_tcs)
            return bytes(out)

        def _make_tail(stream_res: dict[str, Any]) -> bytes:
            out = bytearray(_close_open())
            for tc_idx in sorted(pending_tcs):
                tc_obj = pending_tcs[tc_idx]
                fn = tc_obj.get("function") if isinstance(tc_obj.get("function"), dict) else {}
                idx, st["next_idx"] = st["next_idx"], st["next_idx"] + 1
                out.extend(_ev("content_block_start", {"type": "content_block_start", "index": idx, "content_block": {"type": "tool_use", "id": str(tc_obj.get("id") or f"toolu_{idx}"), "name": str(fn.get("name") or ""), "input": {}}}))
                if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                    out.extend(_ev("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": {"type": "input_json_delta", "partial_json": fn["arguments"]}}))
                out.extend(_ev("content_block_stop", {"type": "content_block_stop", "index": idx}))
            usage = stream_res["usage"]
            out.extend(_ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": _anthropic_stop_reason(stream_res["finish_reason"]), "stop_sequence": None}, "usage": {"input_tokens": int(usage.get("prompt_tokens") or 0), "output_tokens": int(usage.get("completion_tokens") or 0)}}))
            out.extend(_ev("message_stop", {"type": "message_stop"}))
            return bytes(out)

        start_msg = _ev("message_start", {"type": "message_start", "message": {"id": msg_id, "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}})
        sent_start = {"v": False}

        def _chunk_with_start(delta: dict[str, Any]) -> bytes:
            ch = _make_chunk(delta)
            if ch and not sent_start["v"]:
                sent_start["v"] = True
                return start_msg + ch
            return ch

        self._run_deferred_sse(
            run_fn=lambda emit: srv.router.stream_chat_routed(nodes=nodes, body=openai_body, route=route, priority=prio, client=client, on_event=emit),
            make_chunk=_chunk_with_start,
            make_tail=lambda sr: (b"" if sent_start["v"] else start_msg) + _make_tail(sr),
            extra_headers={**policy_hdrs_m, "anthropic-version": anth_version},
            on_pre_error=lambda code, msg: self._anth_err(code, "api_error", msg),
            on_mid_error=lambda msg: (self.wfile.write(_ev("error", {"type": "error", "error": {"type": "api_error", "message": msg}})), self.wfile.flush()),
        )

    def _post_raw_proxy(self, srv: SandruneRouterHTTPServer, path: str, body: dict[str, Any]) -> None:
        topo = srv.get_topology()
        route, prio, client = self._routing_context()
        want_sse = path == "/v1/responses" and bool(body.get("stream", False))
        stream_started = {"sent": False}

        def _start(status_code: int, ctype: str, meta: dict[str, str]) -> None:
            if not stream_started["sent"]:
                self._send_sse_headers(status=status_code, content_type=ctype or "text/event-stream", extra=self._sandrune_headers(meta))
                stream_started["sent"] = True

        try:
            res = srv.router.proxy_json_routed(
                endpoint=path, nodes=topo["nodes"], body=body, route=route, priority=prio, client=client,
                inject_model=(path != "/tts"), on_stream_start=_start if want_sse else None,
                on_stream_chunk=(lambda data: (self.wfile.write(data), self.wfile.flush())) if want_sse else None,
            )
        except _UpstreamProxyStatusError as exc:
            if not stream_started["sent"]:
                self._send_bytes(exc.status, exc.body, content_type=exc.content_type, extra=self._sandrune_headers(exc))
            return
        except RuntimeError as exc:
            if not stream_started["sent"]:
                self._send_json(503, {"error": _sanitize_text(exc, 160)})
            return
        if not want_sse:
            self._send_bytes(200, res["body"], content_type=res.get("content_type") or "application/json; charset=utf-8", extra=self._sandrune_headers(res))

    def _post_ollama_show(self, srv: SandruneRouterHTTPServer, body: dict[str, Any]) -> None:
        model_name = str(body.get("model") or body.get("name") or "").strip()
        if not model_name:
            self._send_json(400, {"error": "model is required"})
            return
        if model_name not in {str(m) for m in self._serving_models(srv.get_topology()["nodes"])}:
            self._send_json(404, {"error": f"model '{_sanitize_text(model_name, 80)}' not found"})
            return
        self._send_json(200, ollama_compat.build_show_response(model_name))

    def _post_ollama_embed(self, srv: SandruneRouterHTTPServer, path: str, body: dict[str, Any]) -> None:
        try:
            oai_req = ollama_compat.ollama_embed_to_openai_request(body)
        except ValueError as exc:
            self._send_json(400, {"error": _sanitize_text(exc, 120)})
            return
        route, prio, client = self._routing_context(default_client="ollama-compat")
        try:
            res = srv.router.embeddings_routed(nodes=srv.get_topology()["nodes"], body=oai_req, route=route, priority=prio, client=client)
            parsed_emb = json.loads(res["body"].decode("utf-8"))
        except (RuntimeError, ValueError) as exc:
            self._send_json(503, {"error": _sanitize_text(exc, 160)})
            return
        self._send_json(200, ollama_compat.openai_embed_to_ollama_response(parsed_emb, model=res["model"], legacy=(path == "/api/embeddings")))

    def _post_ollama_chat(self, srv: SandruneRouterHTTPServer, path: str, body: dict[str, Any]) -> None:
        is_gen = path == "/api/generate"
        try:
            oai_req = ollama_compat.ollama_generate_to_openai_request(body) if is_gen else ollama_compat.ollama_chat_to_openai_request(body)
        except ValueError as exc:
            self._send_json(400, {"error": _sanitize_text(exc, 120)})
            return
        topo = srv.get_topology()
        policy_hdrs_o: dict[str, str] = {}
        if srv.policy_router is not None:
            oai_req, policy_hdrs_o, req_model_o = srv.policy_router.prepare_request(path, oai_req, topo["nodes"])
            if req_model_o:
                oai_req["model"] = req_model_o
        route, prio, client = self._routing_context(default_client="ollama-compat")
        req_model = str(oai_req.get("model") or "local")
        if bool(oai_req.get("stream", True)):
            ollama_tcs: dict[int, dict[str, Any]] = {}

            def _make_chunk(delta: dict[str, Any]) -> bytes:
                if isinstance(delta.get("tool_calls"), list) and delta["tool_calls"]:
                    _assemble_tool_call_delta(ollama_tcs, delta["tool_calls"])
                emit_delta = {k: v for k, v in delta.items() if k != "tool_calls"}
                if not emit_delta.get("content") and not emit_delta.get("reasoning_content"):
                    return b""
                sse_line = "data: " + json.dumps({"model": req_model, "choices": [{"index": 0, "delta": emit_delta}]})
                return ollama_compat.openai_sse_line_to_ollama_ndjson(sse_line, model=req_model, is_generate=is_gen) or b""

            def _make_tail(stream_res: dict[str, Any]) -> bytes:
                m_out = str(stream_res.get("model") or req_model)
                out = bytearray()
                if ollama_tcs and not is_gen:
                    tc_sse = "data: " + json.dumps({"model": m_out, "choices": [{"index": 0, "delta": {"tool_calls": [ollama_tcs[k] for k in sorted(ollama_tcs)]}}]})
                    out.extend(ollama_compat.openai_sse_line_to_ollama_ndjson(tc_sse, model=m_out, is_generate=False) or b"")
                out.extend(ollama_compat.openai_sse_line_to_ollama_ndjson("data: [DONE]", model=m_out, is_generate=is_gen, done_reason=str(stream_res.get("finish_reason") or "stop")) or b"")
                return bytes(out)

            self._run_deferred_sse(
                run_fn=lambda emit: srv.router.stream_chat_routed(nodes=topo["nodes"], body=oai_req, route=route, priority=prio, client=client, on_event=emit),
                make_chunk=_make_chunk, make_tail=_make_tail, extra_headers=policy_hdrs_o, content_type="application/x-ndjson",
            )
            return
        collected_tcs: dict[int, dict[str, Any]] = {}
        collected_content: list[str] = []
        collected_reasoning: list[str] = []

        def _collect(delta: dict[str, Any]) -> None:
            if delta.get("content"):
                collected_content.append(str(delta["content"]))
            if delta.get("reasoning_content"):
                collected_reasoning.append(str(delta["reasoning_content"]))
            _assemble_tool_call_delta(collected_tcs, delta.get("tool_calls"), preserve_dict_args=True)

        try:
            res = srv.router.stream_chat_routed(nodes=topo["nodes"], body=oai_req, route=route, priority=prio, client=client, on_event=_collect)
        except RuntimeError as exc:
            self._send_json(503, {"error": _sanitize_text(exc, 160)})
            return
        msg_payload: dict[str, Any] = {"role": "assistant", "content": res.get("content") or "".join(collected_content)}
        full_reasoning = res.get("reasoning_content") or "".join(collected_reasoning)
        if full_reasoning:
            msg_payload["reasoning_content"] = full_reasoning
        if collected_tcs:
            msg_payload["tool_calls"] = [collected_tcs[k] for k in sorted(collected_tcs)]
        oai_obj = {
            "model": res["model"],
            "choices": [{"index": 0, "message": msg_payload, "finish_reason": res["finish_reason"] or ("tool_calls" if collected_tcs else "stop")}],
            "usage": res["usage"],
        }
        self._send_json(200, ollama_compat.openai_chat_to_ollama_response(oai_obj, model=res["model"], is_generate=is_gen), extra=policy_hdrs_o)


def serve_router(
    *, host: str = "127.0.0.1", port: int = ROUTER_DEFAULT_PORT, auth_token: str | None = None,
    tailnet_only: bool = False, advertise_mdns: bool = True, routing_policy_path: str | Path | None = None,
    result_cache: bool | None = True,
) -> int:
    canon_host, tok = mesh.resolve_bind_host_ip(host, tailnet_only=tailnet_only), auth_token
    if tailnet_only and not tok:
        tok = mesh.generate_share_token()
        print(f"Generated SandRunes router bearer token: {tok}", file=sys.stderr)
    if os.environ.get(_RESULT_CACHE_ENV, "").strip().lower() in ("0", "false", "no", "off"):
        result_cache = False
    router = MeshRouter(control_state_path=Path.home() / ".config" / "sandrune" / "mesh_control.json", result_cache=result_cache)
    httpd = SandruneRouterHTTPServer((canon_host, int(port)), router, auth_token=tok, tailnet_only=tailnet_only, routing_policy_path=routing_policy_path)
    bound_h, bound_p = httpd.server_address[:2]
    advertiser: mesh.MeshAdvertiser | None = None
    if advertise_mdns:
        try:
            ts_ip = mesh.detect_local_tailnet_ip()
            advertiser = mesh.MeshAdvertiser(
                port=int(bound_p), node_name=None, gpu="fleet-router", model="sandrunes-router",
                scope="tailnet" if (tailnet_only or ts_ip) else "lan", auth_required=bool(tok),
                tailnet_ip=ts_ip, extra_txt={"role": "router", "hub": "1"},
            )
            advertiser.start()
        except Exception:
            advertiser = None
    print(f"SandRunes Smart Fleet Router listening on {bound_h}:{bound_p} (tailnet_only={tailnet_only})")
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nStopped SandRunes Smart Fleet Router.")
    finally:
        if advertiser is not None:
            advertiser.stop()
        router.close()
        httpd.server_close()
    return 0
