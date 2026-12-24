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
from typing import Any, Callable, Sequence

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import mesh
import ollama_compat  # noqa: E402
import sandrune_common  # noqa: E402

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


class _ClientDisconnected(Exception):
    """Internal signal when the downstream SSE client socket closes mid-stream."""


class _NativeMessagesUnsupported(Exception):
    """Selected backend returns 404/405 for native /v1/messages before first byte."""


class _MessagesUpstreamError(Exception):
    """Pass-through upstream HTTP error for native /v1/messages (not a fallback trigger)."""

    def __init__(
        self,
        status: int,
        headers: dict[str, str],
        body: bytes,
        *,
        call_id: str = "",
        node: str = "",
        link_mode: str = "",
        failover: str = "",
    ) -> None:
        super().__init__(f"upstream HTTP {status}")
        self.status = int(status)
        self.headers = dict(headers)
        self.body = bytes(body)
        self.call_id = call_id
        self.node = node
        self.link_mode = link_mode
        self.failover = failover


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
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("confidence must be a number in [0, 1]")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError("confidence must be a number in [0, 1]") from exc
    if not math.isfinite(num) or not 0.0 <= num <= 1.0:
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


def _cascade_module():
    """Lazily load the sibling cascade_router.py; never a hard import dependency of the router."""
    module = sys.modules.get(_CASCADE_MODULE_KEY)
    if module is not None:
        return module
    path = _HERE / "cascade_router.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(_CASCADE_MODULE_KEY, str(path))
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[_CASCADE_MODULE_KEY] = module
    spec.loader.exec_module(module)
    return module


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


def _kloop_module():
    """Lazily load the sibling kloop_adaptive.py (MO-08)."""
    return _load_sibling_module(_KLOOP_MODULE_KEY, "kloop_adaptive.py")


def _disagg_module():
    """Lazily load the sibling disagg_pd.py (SV-03)."""
    return _load_sibling_module(_DISAGG_MODULE_KEY, "disagg_pd.py")


def _env_flag_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _parse_disagg_min_chars() -> int:
    raw = os.environ.get(_DISAGG_MIN_CHARS_ENV, "").strip()
    if not raw:
        return _DISAGG_MIN_CHARS_DEFAULT
    if not raw.isascii() or not raw.isdigit():
        raise ValueError(f"{_DISAGG_MIN_CHARS_ENV} must be a positive integer")
    val = int(raw, 10)
    if val < 1:
        raise ValueError(f"{_DISAGG_MIN_CHARS_ENV} must be >= 1")
    return val


def _parse_positive_int_env(name: str, default: int, maximum: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    if not raw.isascii() or not raw.isdigit():
        raise ValueError(f"{name} must be a positive integer")
    val = int(raw, 10)
    if val < 1:
        raise ValueError(f"{name} must be >= 1")
    return min(val, maximum)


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
    temp = body.get("temperature")
    if temp is None or isinstance(temp, bool) or not isinstance(temp, (int, float)):
        return False
    try:
        fval = float(temp)
    except OverflowError:
        return False
    return math.isfinite(fval) and fval == 0.0


_SYSTEMONE_TYPES = frozenset({"choice", "noul", "score"})
_SYSTEMONE_MAX_QUESTIONS = 64
_SYSTEMONE_MODEL_RE = re.compile(r"(?:^|[^a-z0-9])(?:lfm[23]-)?d1(?:-[a-z0-9]+)?(?:$|[^a-z0-9])|decision|systemone", re.I)


def _is_systemone_candidate(node: dict[str, Any]) -> bool:
    """Return True when a mesh node advertises decision/systemone capability or model naming."""
    mods = node.get("output_modalities")
    if isinstance(mods, list) and any(str(m).strip().lower() == "decisions" for m in mods):
        return True
    arch = node.get("architecture")
    if isinstance(arch, dict):
        amods = arch.get("output_modalities")
        if isinstance(amods, list) and any(str(m).strip().lower() == "decisions" for m in amods):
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
    n_norm = None if raw_n in (None, 1) else raw_n
    canonical: dict[str, Any] = {
        "endpoint": endpoint,
        "model": body.get("model"),
        "messages": body.get("messages"),
        "prompt": body.get("prompt"),
        "input": body.get("input"),
        "max_tokens": body.get("max_tokens"),
        "seed": body.get("seed"),
        "tools": body.get("tools"),
        "response_format": body.get("response_format"),
        "stop": body.get("stop"),
    }
    if endpoint == "/v1/systemone":
        canonical["state"] = body.get("state")
        canonical["questions"] = body.get("questions")
        canonical["files"] = body.get("files")
        canonical["images"] = body.get("images")
        canonical["audio"] = body.get("audio")
    if n_norm is not None:
        canonical["n"] = n_norm
    encoded = json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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

    def configure(self, *, max_entries: int, ttl_s: float) -> None:
        with self._lock:
            self._max_entries = max(1, min(int(max_entries), RESULT_CACHE_MAX_CAP))
            self._ttl_s = max(0.001, min(float(ttl_s), RESULT_CACHE_MAX_TTL_S))
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
                self.evictions += 1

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
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
                self.evictions += 1
            return True

    def stats(self, *, enabled: bool) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": bool(enabled),
                "entries": len(self._entries),
                "max_entries": self._max_entries,
                "ttl_s": self._ttl_s,
                "hits": int(self.hits),
                "misses": int(self.misses),
                "stores": int(self.stores),
                "evictions": int(self.evictions),
            }


def _parse_shared_prefix_n(body: dict[str, Any]) -> int | None:
    """SV-07: return validated n in [2, 8] for non-streaming Best-of-N, else None."""
    if bool(body.get("stream", False)):
        return None
    raw_n = body.get("n")
    if raw_n is None or raw_n == 1:
        return None
    if isinstance(raw_n, bool) or not isinstance(raw_n, int):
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
    """Bounded O(1) classifier mapping prompt text to MO-08 kloop_adaptive features."""
    prompt_tokens = estimate_prompt_tokens(text) if text else 0
    sample = text[:_KLOOP_SAMPLE_LIMIT].lower()
    if any(marker in sample for marker in _KLOOP_CODE_MARKERS):
        task_class = "code"
        has_code_or_math = True
    elif any(marker in sample for marker in _KLOOP_MATH_MARKERS):
        task_class = "math"
        has_code_or_math = True
    elif any(marker in sample for marker in _KLOOP_SUMMARY_MARKERS):
        task_class = "summarization"
        has_code_or_math = False
    else:
        task_class = "chat"
        has_code_or_math = False
    return {
        "task_class": task_class,
        "prompt_tokens": min(prompt_tokens, 10_000_000),
        "has_code_or_math": has_code_or_math,
    }


def _sanitize_kloop_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Bound a MO-08 kloop_plan telemetry record to plain, finite, JSON-safe fields."""
    lat = plan.get("latency_ms")
    lat_f = round(float(lat), 3) if isinstance(lat, (int, float)) and not isinstance(lat, bool) and math.isfinite(float(lat)) else 0.0
    p_idx = plan.get("plan_index")
    p_tok = plan.get("prompt_tokens")
    passes = plan.get("loop_passes")
    score = plan.get("score")
    return {
        "plan_name": _sanitize_text(plan.get("plan_name"), 32),
        "plan_index": int(p_idx) if isinstance(p_idx, int) and not isinstance(p_idx, bool) else 0,
        "pass_spec": _sanitize_text(plan.get("pass_spec"), 32),
        "loop_passes": int(passes) if isinstance(passes, int) and not isinstance(passes, bool) else 0,
        "score": int(score) if isinstance(score, int) and not isinstance(score, bool) else 0,
        "task_class": _sanitize_text(plan.get("task_class"), 32),
        "prompt_tokens": int(p_tok) if isinstance(p_tok, int) and not isinstance(p_tok, bool) and p_tok >= 0 else 0,
        "latency_ms": lat_f,
    }


def _sanitize_disagg_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Bound a SV-03 disagg_pd telemetry record to plain, finite, JSON-safe fields."""
    def _opt_num(key: str) -> float | None:
        val = meta.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return round(float(val), 3)
        return None

    xfer_bytes = meta.get("kv_transfer_bytes")
    return {
        "mode": _sanitize_text(meta.get("mode"), 32),
        "prefill_node": _sanitize_text(meta.get("prefill_node"), 64),
        "prefill_node_id": _sanitize_text(meta.get("prefill_node_id"), 64),
        "decode_node": _sanitize_text(meta.get("decode_node"), 64),
        "decode_node_id": _sanitize_text(meta.get("decode_node_id"), 64),
        "prefill_ms": _opt_num("prefill_ms"),
        "decode_ms": _opt_num("decode_ms"),
        "transfer_kv_dtype": _sanitize_text(meta.get("transfer_kv_dtype"), 16),
        "kv_transfer_bytes": int(xfer_bytes) if isinstance(xfer_bytes, int) and not isinstance(xfer_bytes, bool) and xfer_bytes >= 0 else 0,
        "est_speedup": _opt_num("est_speedup"),
        "slot_transfer": bool(meta.get("slot_transfer", False)),
    }


def _positive_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        fval = float(val)
    except OverflowError:
        return None
    return fval if math.isfinite(fval) and fval > 0.0 else None


def _nonneg_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        fval = float(val)
    except OverflowError:
        return None
    return fval if math.isfinite(fval) and fval >= 0.0 else None


def _node_to_compute_node(mod: Any, node: dict[str, Any], ewma_tps: float | None) -> Any:
    """Convert a router peer dict to a disagg_pd.ComputeNode with safe defaults."""
    nid = str(node.get("id") or node.get("node_id") or "").strip()
    decode_tps = _positive_float(node.get("decode_tps"))
    if decode_tps is None:
        decode_tps = _positive_float(ewma_tps) or 40.0
    prefill_tps = _positive_float(node.get("prefill_tps"))
    if prefill_tps is None:
        prefill_tps = max(100.0, decode_tps * 8.0)

    free_vram = None
    for vkey in ("free_vram_bytes", "vram_free_bytes", "memory_free_bytes"):
        raw_v = node.get(vkey)
        if isinstance(raw_v, int) and not isinstance(raw_v, bool) and raw_v > 0:
            free_vram = raw_v
            break
    if free_vram is None:
        free_vram = 16 * 1024 * 1024 * 1024

    transport = str(node.get("transport") or "lan").lower()
    link_mode = str(node.get("link_mode") or "unknown").lower()
    net_bw = _positive_float(node.get("net_bw_gbps"))
    if net_bw is None:
        if transport == "loopback" or node.get("is_local"):
            net_bw = 40.0
        elif link_mode.startswith("relay:"):
            net_bw = 0.1
        elif transport == "lan":
            net_bw = 1.0
        else:
            net_bw = 0.5

    rtt_ms = _nonneg_float(node.get("rtt_ms"))
    if rtt_ms is None:
        rtt_ms = _nonneg_float(node.get("latency_ms"))
    if rtt_ms is None:
        if transport == "loopback" or node.get("is_local"):
            rtt_ms = 0.5
        elif link_mode.startswith("relay:"):
            rtt_ms = 60.0
        elif transport == "lan":
            rtt_ms = 2.0
        else:
            rtt_ms = 15.0

    raw_dtypes = node.get("kv_dtypes_supported")
    dtypes: tuple[str, ...] = mod.DEFAULT_KV_DTYPES
    if isinstance(raw_dtypes, (list, tuple)) and raw_dtypes:
        valid = [str(d).strip().lower() for d in raw_dtypes if isinstance(d, str) and str(d).strip().lower() in mod.KV_COMPRESSION_RATIOS]
        if valid:
            dtypes = tuple(dict.fromkeys(valid))

    return mod.ComputeNode(
        node_id=nid,
        prefill_tps=prefill_tps,
        decode_tps=decode_tps,
        free_vram_bytes=free_vram,
        net_bw_gbps=net_bw,
        rtt_ms=rtt_ms,
        kv_dtypes_supported=dtypes,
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
        if isinstance(max_ctx, bool) or not isinstance(max_ctx, int) or not 1 <= max_ctx <= _CASCADE_MAX_CTX:
            raise ValueError(f"tiers[{idx}].max_ctx must be an integer in [1, {_CASCADE_MAX_CTX}]")
        tiers.append(mod.CascadeTier(
            name=entry["name"], model=entry["model"],
            cost_per_tok=entry["cost_per_tok"], max_ctx=max_ctx,
        ))
    # Fail closed on duplicate tier names, bad labels, or non-finite/negative/overflowing costs.
    mod._check_tiers(tiers)
    return tiers


def _cascade_refusal(text: str) -> bool:
    """Heuristic refusal signal from the cheap tier: a short answer that opens with a decline."""
    stripped = text.strip().lower()
    if not stripped or len(stripped) > 1024:
        return False
    return stripped.startswith(_CASCADE_REFUSAL_PREFIXES)


def _normalize_affinity_model(model: str) -> str:
    """Map placeholder model names to the generic KV-affinity bucket."""
    low = str(model or "").strip().lower()
    return "" if low in ("", "auto", "local", "default") else low


def _node_model_match_rank(node: dict[str, Any], req_m: str) -> int:
    """Return 2 on exact model match, 1 on forward family/prefix token match, 0 on mismatch."""
    req_clean = str(req_m or "").strip().lower()
    if not req_clean:
        return 0
    models_low = [str(m).strip().lower() for m in (node.get("models") or []) if str(m).strip()]
    active_low = str(node.get("active_model") or "").strip().lower()
    all_models = list(models_low)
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
        if len(m_toks) < len(req_toks):
            continue
        if m_toks[:len(req_toks)] == req_toks:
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
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return None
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
        if target is None:
            return False
        if not _validate_json_schema_value(val, target, depth + 1, root):
            return False
    if "enum" in schema and isinstance(schema["enum"], list):
        if val not in schema["enum"]:
            return False
    if "const" in schema and val != schema["const"]:
        return False
    for comb_key in ("allOf", "anyOf", "oneOf"):
        subs = schema.get(comb_key)
        if isinstance(subs, list) and subs:
            matches = sum(
                1 for sub in subs
                if isinstance(sub, dict) and _validate_json_schema_value(val, sub, depth + 1, root)
            )
            if comb_key == "allOf" and matches != len(subs):
                return False
            if comb_key == "anyOf" and matches < 1:
                return False
            if comb_key == "oneOf" and matches != 1:
                return False
    expected_type = schema.get("type")
    if expected_type is not None:
        allowed = [expected_type] if isinstance(expected_type, str) else (list(expected_type) if isinstance(expected_type, list) else [])
        if allowed:
            type_ok = False
            for tname in allowed:
                if tname == "object" and isinstance(val, dict):
                    type_ok = True
                elif tname == "array" and isinstance(val, list):
                    type_ok = True
                elif tname == "string" and isinstance(val, str):
                    type_ok = True
                elif tname == "boolean" and isinstance(val, bool):
                    type_ok = True
                elif tname == "integer" and isinstance(val, int) and not isinstance(val, bool):
                    type_ok = True
                elif tname == "number" and isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                    type_ok = True
                elif tname == "null" and val is None:
                    type_ok = True
            if not type_ok:
                return False
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        min_v = schema.get("minimum")
        if isinstance(min_v, (int, float)) and not isinstance(min_v, bool) and val < min_v:
            return False
        max_v = schema.get("maximum")
        if isinstance(max_v, (int, float)) and not isinstance(max_v, bool) and val > max_v:
            return False
    if isinstance(val, str):
        min_l = schema.get("minLength")
        if isinstance(min_l, int) and len(val) < min_l:
            return False
        max_l = schema.get("maxLength")
        if isinstance(max_l, int) and len(val) > max_l:
            return False
    if isinstance(val, dict):
        req_keys = schema.get("required")
        if isinstance(req_keys, list):
            for rk in req_keys:
                if isinstance(rk, str) and rk not in val:
                    return False
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        addl = schema.get("additionalProperties", True)
        for k, v in val.items():
            if k in props and isinstance(props[k], dict):
                if not _validate_json_schema_value(v, props[k], depth + 1, root):
                    return False
            else:
                if addl is False:
                    return False
                if isinstance(addl, dict) and not _validate_json_schema_value(v, addl, depth + 1, root):
                    return False
    elif isinstance(val, list):
        min_items = schema.get("minItems")
        if isinstance(min_items, int) and len(val) < min_items:
            return False
        max_items = schema.get("maxItems")
        if isinstance(max_items, int) and len(val) > max_items:
            return False
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for elem in val:
                if not _validate_json_schema_value(elem, item_schema, depth + 1, root):
                    return False
    return True


def _reject_nonfinite_json_constant(const: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {const}")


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
        parsed = json.loads(stripped, parse_constant=_reject_nonfinite_json_constant)
    except ValueError:
        return False
    if rf_type == "json_object":
        return isinstance(parsed, dict)
    if rf_type == "json_schema":
        js = response_format.get("json_schema")
        schema = js.get("schema") if isinstance(js, dict) else response_format.get("schema")
        if isinstance(schema, dict):
            return _validate_json_schema_value(parsed, schema, 0, schema)
        return True
    return True


def _assemble_tool_call_delta(store_by_idx: dict[int, dict[str, Any]], raw_tcs: Any) -> bool:
    """Accumulate OpenAI streamed `delta.tool_calls` fragments in index order."""
    if not isinstance(raw_tcs, list) or not raw_tcs:
        return False
    saw = False
    for pos, tc in enumerate(raw_tcs):
        if not isinstance(tc, dict):
            continue
        saw = True
        idx = tc.get("index") if isinstance(tc.get("index"), int) and not isinstance(tc.get("index"), bool) else pos
        slot = store_by_idx.setdefault(
            idx,
            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
        )
        if tc.get("id"):
            slot["id"] = str(tc["id"])
        if tc.get("type"):
            slot["type"] = str(tc["type"])
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        if fn.get("name"):
            slot["function"]["name"] += str(fn["name"])
        if fn.get("arguments") is not None:
            if isinstance(fn["arguments"], dict):
                slot["function"]["arguments"] = json.dumps(fn["arguments"], ensure_ascii=True)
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


def _sanitize_text(value: Any, max_len: int = 160) -> str:
    if value is None:
        return ""
    cleaned = "".join(ch if 32 <= ord(ch) < 127 else " " for ch in str(value)).strip()
    return cleaned[:max_len]


_CASCADE_RECORD_KEYS = ("tier", "model", "escalated", "cost_saved_ratio", "reason", "attempts")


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
            num = float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else 0.0
            out[key] = round(num, 6) if math.isfinite(num) else 0.0
        elif key == "attempts" and isinstance(val, list):
            out[key] = [
                {
                    "tier": _sanitize_text(a.get("tier"), 64),
                    "model": _sanitize_text(a.get("model"), 96),
                    "node": _sanitize_text(a.get("node"), 64),
                    "reason": _sanitize_text(a.get("reason"), 64),
                    "escalated": bool(a.get("escalated")),
                }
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
    if not isinstance(topo, dict):
        return False
    nodes = topo.get("nodes")
    if not isinstance(nodes, list):
        return False
    return any(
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
    """Stable SHA-256 prefix hash over system + first user message + tools for KV-cache affinity."""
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
                content = _affinity_value(msg.get("content"), 4096)
                parts.append(f"{role}:{content}")
                if role == "user":
                    break
    if tools is not None and tools != []:
        tools_s = _affinity_value(tools, 32768)
        if tools_s:
            parts.append(f"tools:{tools_s}")
    if not parts:
        return ""
    return hashlib.sha256("\n".join(parts).encode("utf-8", "replace")).hexdigest()[:24]


def _merge_anthropic_usage(usage: Any, state: dict[str, int]) -> None:
    """Fold Anthropic usage fields (including cache_read_input_tokens) into telemetry counters."""
    if not isinstance(usage, dict):
        return
    mapping = (
        ("input_tokens", "prompt_tokens"),
        ("output_tokens", "completion_tokens"),
        ("cache_read_input_tokens", "cached_tokens"),
    )
    for src, dst in mapping:
        val = usage.get(src)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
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
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and isinstance(block.get("text"), str) and block.get("text"):
            parts.append(str(block["text"]))
    return "\n".join(parts)


def anthropic_messages_to_openai(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Translate an Anthropic /v1/messages body into OpenAI chat messages for
    upstream mesh peers. System + first user text survive verbatim so the
    KV-prefix affinity hash sees the same conversation the client sent."""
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
        if isinstance(raw_content, list) and any(
            isinstance(b, dict) and b.get("type") in ("thinking", "tool_use", "tool_result")
            for b in raw_content
        ):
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
                        "function": {
                            "name": str(block.get("name") or ""),
                            "arguments": args_str,
                        },
                    })
                elif btype == "tool_result" and role == "user":
                    tr_content = _anthropic_flat_text(block.get("content"))
                    tool_results_out.append({
                        "role": "tool",
                        "tool_call_id": str(block.get("tool_use_id") or ""),
                        "content": tr_content,
                    })
            if role == "assistant":
                asst_msg: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts)}
                if thinking_parts:
                    asst_msg["reasoning_content"] = "\n".join(thinking_parts)
                if tool_calls_out:
                    asst_msg["tool_calls"] = tool_calls_out
                msgs.append(asst_msg)
            else:
                for tr_msg in tool_results_out:
                    msgs.append(tr_msg)
                if text_parts or not tool_results_out:
                    msgs.append({"role": "user", "content": "\n".join(text_parts)})
        else:
            msgs.append({"role": role, "content": _anthropic_flat_text(raw_content)})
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
        prio = PRIORITY_MAP.get(normalize_priority(priority), 1)
        ticket = (prio, next(self._seq))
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
        self,
        *,
        route: str,
        node_id: str,
        node_name: str,
        model: str,
        priority: str = "P1",
        client: str = "ui",
        stream: bool = True,
        link_mode: str = "unknown",
        failover: str = "",
        prompt_preview: str = "",
    ) -> str:
        call_id = f"c-{int(time.time())}-{next(self._seq):04d}"
        rec: dict[str, Any] = {
            "call_id": call_id,
            "ts": _utc_iso(),
            "started_at": time.monotonic(),
            "route": _sanitize_text(route or "auto", 48),
            "node_id": _sanitize_text(node_id, 48),
            "node": _sanitize_text(node_name, 64),
            "model": _sanitize_text(model, 96),
            "priority": _sanitize_text(priority or "P1", 8),
            "client": _sanitize_text(client or "ui", 32),
            "stream": bool(stream),
            "link_mode": _sanitize_text(link_mode or "unknown", 24),
            "failover": _sanitize_text(failover, 96),
            "prompt_preview": _sanitize_text(prompt_preview, 96),
            "status": 0,
            "ttft_ms": None,
            "latency_ms": 0.0,
            "tok_per_sec": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "error": "",
        }
        with self._lock:
            self.active_calls[call_id] = rec
            pub = {k: v for k, v in rec.items() if k != "started_at"}
        self.publish("call_start", pub)
        return call_id

    def finish_call(
        self,
        call_id: str,
        *,
        status: int = 200,
        node_id: str | None = None,
        node_name: str | None = None,
        model: str | None = None,
        link_mode: str | None = None,
        failover: str | None = None,
        ttft_ms: float | None = None,
        latency_ms: float | None = None,
        tok_per_sec: float | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        error: str = "",
        cascade: dict[str, Any] | None = None,
        kloop_plan: dict[str, Any] | None = None,
        disagg_pd: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            rec = self.active_calls.pop(call_id, None)
            if rec is None:
                return None
            started = float(rec.pop("started_at", time.monotonic()))
            elapsed_ms = (time.monotonic() - started) * 1000.0
            rec["status"] = int(status)
            if node_id is not None:
                rec["node_id"] = _sanitize_text(node_id, 48)
            if node_name is not None:
                rec["node"] = _sanitize_text(node_name, 64)
            if model is not None:
                rec["model"] = _sanitize_text(model, 96)
            if link_mode is not None:
                rec["link_mode"] = _sanitize_text(link_mode, 24)
            if failover is not None:
                rec["failover"] = _sanitize_text(failover, 96)
            if isinstance(cascade, dict):
                rec["cascade"] = _sanitize_cascade(cascade)
            if isinstance(kloop_plan, dict):
                rec["kloop_plan"] = _sanitize_kloop_plan(kloop_plan)
            if isinstance(disagg_pd, dict):
                rec["disagg_pd"] = _sanitize_disagg_meta(disagg_pd)
            rec["ttft_ms"] = round(float(ttft_ms), 1) if ttft_ms is not None and math.isfinite(float(ttft_ms)) else None
            rec["latency_ms"] = round(float(latency_ms) if latency_ms is not None else elapsed_ms, 1)
            tps = float(tok_per_sec) if tok_per_sec is not None and math.isfinite(float(tok_per_sec)) and float(tok_per_sec) >= 0 else None
            rec["tok_per_sec"] = round(tps, 2) if tps is not None else None
            rec["prompt_tokens"] = max(0, int(prompt_tokens))
            rec["completion_tokens"] = max(0, int(completion_tokens))
            rec["cached_tokens"] = max(0, int(cached_tokens))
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
            float(c["cost_saved_ratio"]) for c in recent
            if not c.get("escalated") and isinstance(c.get("cost_saved_ratio"), (int, float))
            and math.isfinite(float(c["cost_saved_ratio"]))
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
        ok_n = sum(1 for c in recent if 200 <= int(c.get("status") or 0) < 400)
        err_n = sum(1 for c in recent if int(c.get("status") or 0) >= 400)
        fo_n = sum(1 for c in recent if c.get("failover"))
        p_tok = sum(int(c.get("prompt_tokens") or 0) for c in recent)
        c_tok = sum(int(c.get("completion_tokens") or 0) for c in recent)
        k_tok = sum(int(c.get("cached_tokens") or 0) for c in recent)
        tps_vals = [float(c["tok_per_sec"]) for c in recent if isinstance(c.get("tok_per_sec"), (int, float)) and c["tok_per_sec"] > 0]
        per_node: dict[str, list[float]] = {}
        for c in recent:
            nid = str(c.get("node_id") or "")
            tv = c.get("tok_per_sec")
            if nid and isinstance(tv, (int, float)) and tv > 0:
                per_node.setdefault(nid, []).append(float(tv))
        per_node_stats = {
            nid: {"p50_tps": _percentile(vals, 50), "p95_tps": _percentile(vals, 95), "count": len(vals)}
            for nid, vals in per_node.items()
        }
        spark_tps = [
            round(float(c["tok_per_sec"]), 2)
            for c in reversed(recent)
            if isinstance(c.get("tok_per_sec"), (int, float)) and c["tok_per_sec"] > 0
        ][-SPARK_LEN:]
        return {
            "active": active_n,
            "window_calls": len(recent),
            "ok": ok_n,
            "errors": err_n,
            "failovers": fo_n,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "cached_tokens": k_tok,
            "p50_tps": _percentile(tps_vals, 50),
            "latest_tps": round(tps_vals[0], 2) if tps_vals else None,
            "spark_tps": spark_tps,
            "per_node_ewma_tps": ewma_map,
            "per_node_stats": per_node_stats,
        }

    def snapshot_payload(self) -> dict[str, Any]:
        with self._lock:
            active = [{k: v for k, v in c.items() if k != "started_at"} for c in self.active_calls.values()]
            recent = list(self.recent_calls)
        return {
            "server_time": _utc_iso(),
            "active": active,
            "recent": recent,
            "totals": self.kpi_summary(),
        }


class _UpstreamProxyStatusError(RuntimeError):
    """Carry real upstream 4xx status, Content-Type, and body through the router verbatim."""

    def __init__(
        self,
        status: int,
        body: bytes,
        *,
        content_type: str = "application/json; charset=utf-8",
        node: str = "",
        call_id: str = "",
        link_mode: str = "",
        failover: str = "",
    ) -> None:
        super().__init__(f"upstream HTTP {status}")
        self.status = int(status)
        self.body = body
        self.content_type = content_type
        self.node = node
        self.call_id = call_id
        self.link_mode = link_mode
        self.failover = failover


class MeshRouter:
    """
    Smart SandRunes Fleet Router with KV-prefix affinity, slot/thermal/link scoring,
    priority queueing, persistent keep-alive pooling, circuit breakers, and live telemetry.
    """

    def __init__(
        self,
        *,
        hub: MeshTelemetryHub | None = None,
        circuit_base_ttl_s: float = CIRCUIT_BASE_TTL_S,
        max_concurrent: int = 8,
        control_state_path: Path | None = None,
        cascade_config_path: str | Path | None = None,
        kloop_adaptive: bool | None = None,
        disagg_pd: bool | None = None,
        disagg_min_chars: int | None = None,
        result_cache: bool | None = None,
        result_cache_max: int | None = None,
        result_cache_ttl_s: float | None = None,
        shared_prefix_n: bool | None = None,
    ) -> None:
        self.hub = hub if hub is not None else MeshTelemetryHub()
        self.pool = mesh.PinnedConnectionPool(idle_ttl_s=4.0, max_per_key=4, max_keys=64)
        self.gate = PriorityGate(max_concurrent=max_concurrent)
        self._lock = threading.Lock()
        self._persist_lock = threading.Lock()
        self._circuit_base_ttl = max(1.0, float(circuit_base_ttl_s))
        self.disabled_nodes: set[str] = set()
        self.circuit_breakers: dict[str, dict[str, Any]] = {}
        self.route_overrides: dict[str, str] = {}
        self._prefix_affinity: OrderedDict[tuple[str, str], tuple[str, float]] = OrderedDict()
        # SV-02: per-key reuse counts (hot-prefix eviction protection) and per-node prefix-hit stats.
        self._prefix_key_hits: dict[tuple[str, str], int] = {}
        self._prefix_node_stats: OrderedDict[str, dict[str, int]] = OrderedDict()
        self._control_state_path = Path(control_state_path) if control_state_path is not None else None
        # MO-08 / SV-03: opt-in adaptive .kloop tiering and disaggregated prefill/decode routing.
        self._kloop_override = kloop_adaptive
        self._disagg_override = disagg_pd
        self._disagg_min_chars_override = disagg_min_chars
        self._kloop_stats: dict[str, Any] = {
            "calls": 0,
            "tier_counts": {"easy": 0, "medium": 0, "hard": 0},
            "errors": 0,
        }
        self._disagg_stats: dict[str, int] = {
            "evaluated": 0,
            "disaggregated": 0,
            "colocated": 0,
            "fallbacks": 0,
        }
        # SV-10 / SV-07: opt-in deterministic result cache and shared-prefix Best-of-N fan-out.
        self._result_cache_override = result_cache
        self._result_cache_max_override = result_cache_max
        self._result_cache_ttl_override = result_cache_ttl_s
        self._result_cache = BoundedResultCache(
            max_entries=int(result_cache_max) if result_cache_max is not None else RESULT_CACHE_DEFAULT_MAX,
            ttl_s=float(result_cache_ttl_s) if result_cache_ttl_s is not None else RESULT_CACHE_DEFAULT_TTL_S,
        )
        self._result_cache_errors = 0
        self._shared_prefix_n_override = shared_prefix_n
        self._shared_prefix_n_stats: dict[str, int] = {
            "calls": 0,
            "branches": 0,
            "errors": 0,
        }
        # SV-09: optional cheap-first cascade tiers; fail closed on a missing/symlink/corrupt config.
        self.cascade_tiers: tuple[Any, ...] | None = None
        self.cascade_config_path: Path | None = self._load_cascade_tiers(cascade_config_path)
        if self._control_state_path is not None:
            self._load_control_state()

    def _kloop_enabled(self) -> bool:
        if self._kloop_override is not None:
            return bool(self._kloop_override)
        return _env_flag_enabled(_KLOOP_ENV)

    def _disagg_enabled(self) -> bool:
        if self._disagg_override is not None:
            return bool(self._disagg_override)
        return _env_flag_enabled(_DISAGG_ENV)

    def _result_cache_enabled(self) -> bool:
        if self._result_cache_override is not None:
            return bool(self._result_cache_override)
        return _env_flag_enabled(_RESULT_CACHE_ENV)

    def _shared_prefix_n_enabled(self) -> bool:
        if self._shared_prefix_n_override is not None:
            return bool(self._shared_prefix_n_override)
        return _env_flag_enabled(_SHARED_PREFIX_N_ENV)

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
            return {
                "enabled": self._shared_prefix_n_enabled(),
                "calls": int(self._shared_prefix_n_stats["calls"]),
                "branches": int(self._shared_prefix_n_stats["branches"]),
                "errors": int(self._shared_prefix_n_stats["errors"]),
            }

    def result_cache_lookup(self, endpoint: str, body: dict[str, Any]) -> tuple[str | None, bytes | None]:
        """SV-10: check cache for eligible request; returns (cache_key_or_None, hit_bytes_or_None)."""
        if not self._configure_result_cache_from_env():
            return None, None
        if not is_result_cacheable(endpoint, body):
            return None, None
        try:
            key = compute_result_cache_key(endpoint, body)
        except (TypeError, ValueError):
            with self._lock:
                self._result_cache_errors += 1
            return None, None
        hit = self._result_cache.get(key)
        if hit is None:
            return key, None
        payload, _model = hit
        return key, payload

    def result_cache_store(self, key: str | None, payload: bytes, *, model: str = "") -> None:
        """SV-10: store immutable serialized JSON bytes for a previous cache miss."""
        if not key or not self._result_cache_enabled():
            return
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
            return {
                "enabled": self._disagg_enabled(),
                "evaluated": int(self._disagg_stats["evaluated"]),
                "disaggregated": int(self._disagg_stats["disaggregated"]),
                "colocated": int(self._disagg_stats["colocated"]),
                "fallbacks": int(self._disagg_stats["fallbacks"]),
            }

    def _inc_disagg_stat(self, key: str) -> None:
        with self._lock:
            self._disagg_stats[key] = int(self._disagg_stats.get(key, 0)) + 1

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
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        tier = str(plan.plan_name)
        with self._lock:
            self._kloop_stats["calls"] += 1
            tc = self._kloop_stats["tier_counts"]
            tc[tier] = int(tc.get(tier, 0)) + 1
        return {
            "plan_name": tier,
            "plan_index": int(plan.plan_index),
            "pass_spec": str(plan.pass_spec),
            "loop_passes": int(plan.loop_passes),
            "score": int(plan.score),
            "task_class": feats["task_class"],
            "prompt_tokens": int(feats["prompt_tokens"]),
            "latency_ms": round(elapsed_ms, 3),
        }

    def _plan_disagg_pd(
        self,
        candidates: list[dict[str, Any]],
        prompt_text: str,
        body: dict[str, Any],
    ) -> dict[str, Any] | None:
        """SV-03: ask disagg_pd whether disaggregated P/D beats colocated over the link."""
        if not self._disagg_enabled():
            return None
        try:
            if self._disagg_min_chars_override is not None:
                min_chars = int(self._disagg_min_chars_override)
                if min_chars < 1:
                    raise ValueError("disagg_min_chars must be >= 1")
            else:
                min_chars = _parse_disagg_min_chars()
        except ValueError:
            self._inc_disagg_stat("fallbacks")
            return None
        if len(prompt_text) <= min_chars:
            return None
        # Deduplicate by peer id so disagg_pd sees distinct healthy peers.
        by_id: dict[str, dict[str, Any]] = {}
        for cand in candidates:
            nid = str(cand.get("id") or cand.get("node_id") or "").strip()
            if nid and nid not in by_id:
                by_id[nid] = cand
        if len(by_id) < 2:
            return None
        mod = _disagg_module()
        if mod is None:
            self._inc_disagg_stat("fallbacks")
            return None
        self._inc_disagg_stat("evaluated")
        try:
            compute_nodes = [
                _node_to_compute_node(mod, node, self.hub.get_ewma_tps(nid))
                for nid, node in by_id.items()
            ]
            prompt_tokens = estimate_prompt_tokens(prompt_text)
            raw_gen = body.get("max_tokens")
            if isinstance(raw_gen, int) and not isinstance(raw_gen, bool) and raw_gen > 0:
                gen_tokens = raw_gen
            else:
                gen_tokens = _DISAGG_DEFAULT_GEN_TOKENS
            kv_bpt = _positive_float(body.get("kv_bytes_per_token_f16")) or _DISAGG_DEFAULT_KV_BYTES_PER_TOK_F16
            shared_dtypes = set(compute_nodes[0].kv_dtypes_supported)
            for cn in compute_nodes[1:]:
                shared_dtypes &= set(cn.kv_dtypes_supported)
            if "q8_0" in shared_dtypes:
                xfer_dtype = "q8_0"
            elif shared_dtypes:
                xfer_dtype = sorted(shared_dtypes)[0]
            else:
                self._inc_disagg_stat("colocated")
                return None
            req = mod.PrefillDecodeRequest(
                prompt_tokens=prompt_tokens,
                expected_gen_tokens=gen_tokens,
                kv_bytes_per_token_f16=kv_bpt,
                preferred_kv_dtype=xfer_dtype if xfer_dtype in shared_dtypes else "f16",
            )
            receipt = mod.plan_prefill_decode_split(
                compute_nodes,
                req,
                transfer_kv_dtype=xfer_dtype,
            )
        except (ValueError, RuntimeError, OverflowError):
            self._inc_disagg_stat("fallbacks")
            return None
        if receipt.get("mode") != "disaggregated":
            self._inc_disagg_stat("colocated")
            return None
        p_nid = str(receipt.get("prefill_node") or "")
        d_nid = str(receipt.get("decode_node") or "")
        if not p_nid or not d_nid or p_nid == d_nid or p_nid not in by_id or d_nid not in by_id:
            self._inc_disagg_stat("fallbacks")
            return None
        return {
            "prefill_node": by_id[p_nid],
            "decode_node": by_id[d_nid],
            "receipt": receipt,
        }

    def _try_slot_kv_transfer(
        self,
        *,
        p_cand: dict[str, Any],
        d_cand: dict[str, Any],
        p_pinned: dict[str, Any],
        p_token: str | None,
        d_saved: dict[str, Any] | None,
        call_id: str,
        timeout_s: float,
    ) -> bool:
        """Best-effort llama-server /slots/{id}?action=save -> restore KV handoff."""
        if not (p_cand.get("slot_state_api") and d_cand.get("slot_state_api")):
            return False
        slot_id = p_cand.get("prefill_slot_id", 0)
        d_slot_id = d_cand.get("decode_slot_id", 0)
        if isinstance(slot_id, bool) or not isinstance(slot_id, int) or slot_id < 0:
            slot_id = 0
        if isinstance(d_slot_id, bool) or not isinstance(d_slot_id, int) or d_slot_id < 0:
            d_slot_id = 0
        fname = f"sr_{hashlib.sha256(call_id.encode('utf-8')).hexdigest()[:16]}.kv"
        payload = json.dumps({"filename": fname}, ensure_ascii=True).encode("utf-8")
        slot_timeout = min(float(timeout_s), _DISAGG_SLOT_TIMEOUT_S)

        def _post_slot(pinned: dict[str, Any], path: str, token: str | None) -> bool:
            conn: http.client.HTTPConnection | None = None
            resp: http.client.HTTPResponse | None = None
            try:
                conn = mesh.open_connection_for_pinned(pinned, timeout_s=slot_timeout)
                hdrs = {
                    "Content-Type": "application/json",
                    "Content-Length": str(len(payload)),
                    "Connection": "close",
                }
                if pinned["pinned_ip"] != pinned["host"]:
                    hdrs["Host"] = pinned["host_header"]
                if token:
                    hdrs["Authorization"] = f"Bearer {token}"
                conn.request("POST", path, body=payload, headers=hdrs)
                resp = conn.getresponse()
                ok = 200 <= resp.status < 300
                try:
                    resp.read(4096)
                except (OSError, http.client.HTTPException):
                    pass
                return ok
            except (OSError, http.client.HTTPException):
                return False
            finally:
                if resp is not None:
                    try:
                        resp.close()
                    except OSError:
                        pass
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass

        if not _post_slot(p_pinned, f"/slots/{slot_id}?action=save", p_token):
            return False
        try:
            d_pinned = mesh.resolve_and_pin_mesh_host(
                str(d_cand["host"]),
                int(d_cand["port"]),
                scheme=str(d_cand.get("scheme", "http")),
            )
            d_token = None
            if d_saved and d_saved.get("token"):
                d_token, quarantined = mesh._token_allowed_for_pinned(d_saved, d_pinned)
                if quarantined:
                    return False
        except (OSError, ValueError, KeyError):
            return False
        return _post_slot(d_pinned, f"/slots/{d_slot_id}?action=restore", d_token)

    def _execute_disagg_stage1_prefill(
        self,
        *,
        endpoint: str,
        p_cand: dict[str, Any],
        d_cand: dict[str, Any],
        body: dict[str, Any],
        model_use: str,
        saved_by_id: dict[str, Any],
        kloop_plan: dict[str, Any] | None,
        call_id: str,
        timeout_s: float,
    ) -> dict[str, Any]:
        """SV-03 Stage 1: warm the prompt KV cache on the prefill peer (max_tokens=1, cache_prompt=True)."""
        p_nid = str(p_cand.get("id") or p_cand.get("node_id") or "")
        d_nid = str(d_cand.get("id") or d_cand.get("node_id") or "")
        stage1_timeout = min(float(timeout_s), _DISAGG_STAGE1_TIMEOUT_S)
        pinned = mesh.resolve_and_pin_mesh_host(
            str(p_cand["host"]),
            int(p_cand["port"]),
            scheme=str(p_cand.get("scheme", "http")),
        )
        token = None
        sp = saved_by_id.get(p_nid)
        if sp and sp.get("token"):
            token, quarantined = mesh._token_allowed_for_pinned(sp, pinned)
            if quarantined:
                raise ValueError("saved bearer token quarantined due to IP/scheme mismatch")
        prefill_body = {**body, "model": model_use, "max_tokens": 1, "stream": False, "cache_prompt": True}
        raw_payload = json.dumps(prefill_body, ensure_ascii=True).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Content-Length": str(len(raw_payload)),
            "Connection": "keep-alive",
            "X-Sandrune-Disagg-Stage": "prefill",
        }
        if kloop_plan is not None:
            headers["X-Sandrune-Kloop-Plan"] = _sanitize_text(kloop_plan.get("plan_name"), 32)
        if pinned["pinned_ip"] != pinned["host"]:
            headers["Host"] = pinned["host_header"]
        if token:
            headers["Authorization"] = f"Bearer {token}"
        t_p0 = time.monotonic()
        conn: http.client.HTTPConnection | None = None
        resp: http.client.HTTPResponse | None = None
        from_pool = False
        try:
            conn, from_pool = self.pool.acquire_ex(pinned, timeout_s=stage1_timeout)
            try:
                conn.request("POST", endpoint, body=raw_payload, headers=headers)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException):
                if not from_pool:
                    raise
                self.pool.discard(conn)
                conn = mesh.open_connection_for_pinned(pinned, timeout_s=stage1_timeout)
                from_pool = False
                conn.request("POST", endpoint, body=raw_payload, headers=headers)
                resp = conn.getresponse()
            if resp.status >= 400:
                status_code = resp.status
                resp.close()
                resp = None
                raise OSError(f"prefill peer HTTP {status_code}")
            raw_resp = resp.read(MAX_ERROR_BODY_BYTES)
            mesh.drain_and_release_pooled_conn(self.pool, pinned, conn, resp, reusable=True)
            conn = None
            resp = None
        finally:
            if resp is not None:
                try:
                    resp.close()
                except OSError:
                    pass
            if conn is not None:
                self.pool.discard(conn)
        prefill_ms = (time.monotonic() - t_p0) * 1000.0
        prompt_toks = 0
        cached_toks = 0
        try:
            parsed = json.loads(raw_resp.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            parsed = None
        if isinstance(parsed, dict) and isinstance(parsed.get("usage"), dict):
            usage = parsed["usage"]
            if isinstance(usage.get("prompt_tokens"), int) and not isinstance(usage.get("prompt_tokens"), bool):
                prompt_toks = max(0, usage["prompt_tokens"])
            pd = usage.get("prompt_tokens_details")
            if isinstance(pd, dict) and isinstance(pd.get("cached_tokens"), int) and not isinstance(pd.get("cached_tokens"), bool):
                cached_toks = max(0, pd["cached_tokens"])
        slot_ok = self._try_slot_kv_transfer(
            p_cand=p_cand,
            d_cand=d_cand,
            p_pinned=pinned,
            p_token=token,
            d_saved=saved_by_id.get(d_nid),
            call_id=call_id,
            timeout_s=stage1_timeout,
        )
        return {
            "prefill_ms": prefill_ms,
            "prompt_tokens": prompt_toks,
            "cached_tokens": cached_toks,
            "slot_transfer": slot_ok,
        }

    def _load_cascade_tiers(self, cascade_config_path: str | Path | None) -> Path | None:
        """Resolve and load cascade tiers (explicit path, else SANDRUNE_CASCADE_CONFIG); None when unset.

        Fail closed: a configured path that is missing, a symlink, unreadable, or not a valid
        tiers JSON raises ValueError before the router ever serves a request.
        """
        raw: Any = cascade_config_path
        if raw is None:
            env = os.environ.get(_CASCADE_ENV)
            if env is not None and env.strip():
                raw = env.strip()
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
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(str(abs_path), flags)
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
            data = json.loads(
                raw_bytes.decode("utf-8"),
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_json_keys,
            )
            tiers = _cascade_tiers_from_list(mod, data)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ValueError(f"invalid cascade config {path}: {exc}") from exc
        self.cascade_tiers = tuple(tiers)
        return path

    def _load_control_state(self) -> None:
        path = self._control_state_path
        if path is None:
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
        except (OSError, ValueError):
            return  # missing or corrupt state starts clean; never crash on boot
        if not isinstance(saved, dict):
            return
        dn = saved.get("disabled_nodes")
        if isinstance(dn, list):
            clean_dn: list[str] = []
            for x in dn:
                if isinstance(x, str):
                    cx = _sanitize_text(x, 64)
                    if cx and cx not in clean_dn:
                        clean_dn.append(cx)
                if len(clean_dn) >= MAX_CONTROL_ENTRIES:
                    break
            self.disabled_nodes = set(clean_dn)
        ro = saved.get("route_overrides")
        if isinstance(ro, dict):
            clean_ro: dict[str, str] = {}
            for k, v in ro.items():
                if isinstance(k, str) and isinstance(v, str):
                    ck = _sanitize_text(k, 32).lower()
                    cv = _sanitize_text(v, 64)
                    if ck and cv:
                        clean_ro[ck] = cv
                if len(clean_ro) >= MAX_CONTROL_ENTRIES:
                    break
            self.route_overrides = clean_ro

    def _persist_control_state(self) -> None:
        path = self._control_state_path
        if path is None:
            return
        with self._persist_lock:
            with self._lock:
                payload = {
                    "disabled_nodes": sorted(self.disabled_nodes),
                    "route_overrides": dict(self.route_overrides),
                }
            try:
                sandrune_common.atomic_write_json(
                    path,
                    payload,
                    mode=0o600,
                    refuse_symlink=True,
                )
            except (OSError, ValueError) as exc:
                print(f"WARN: could not persist mesh control state to {path}: {exc}", file=sys.stderr)

    def control_state(self) -> dict[str, Any]:
        now = time.monotonic()
        prefix_cache = self.prefix_cache_state()  # takes self._lock (non-reentrant): read before the main lock
        kloop = self.kloop_stats()
        disagg = self.disagg_stats()
        rc = self.result_cache_stats()
        spn = self.shared_prefix_n_stats()
        with self._lock:
            cb_out: dict[str, dict[str, Any]] = {}
            for nid, cb in self.circuit_breakers.items():
                cb_out[nid] = {
                    **cb,
                    "half_open": now >= float(cb.get("until", 0.0)),
                    "remaining_s": round(max(0.0, float(cb.get("until", 0.0)) - now), 1),
                }
            return {
                "disabled_nodes": sorted(self.disabled_nodes),
                "circuit_breakers": cb_out,
                "route_overrides": dict(self.route_overrides),
                "circuit_ttl_s": self._circuit_base_ttl,
                "prefix_cache": prefix_cache,
                "kloop_adaptive": kloop,
                "disagg_pd": disagg,
                "result_cache": rc,
                "result_cache_hits": rc["hits"],
                "result_cache_misses": rc["misses"],
                "shared_prefix_n": spn,
                "shared_prefix_n_calls": spn["calls"],
                "shared_prefix_n_branches": spn["branches"],
                "cascade": {
                    "configured": self.cascade_tiers is not None,
                    "config_path": str(self.cascade_config_path) if self.cascade_config_path else None,
                    "tiers": [t.name for t in self.cascade_tiers] if self.cascade_tiers else [],
                },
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
        """Keep the prefix affinity LRU bounded while protecting hot (reused) prefixes.

        Scan only the oldest PREFIX_EVICT_SCAN_WINDOW entries and drop the first cold one
        (reuse count < HOT_PREFIX_MIN_HITS); if that whole window is hot, fall back to pure LRU.
        Caller must hold self._lock.
        """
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
        """Clear the circuit for node_id and warm prefix affinity.

        prefix_hit=True marks that node_id was chosen because it already held this prefix
        (SV-02 cache-aware scoring input); repeated (prefix, model) keys count as hot reuses.
        """
        if type(prefix_hit) is not bool:
            raise ValueError("prefix_hit must be a bool")
        changed = False
        now = time.monotonic()
        with self._lock:
            if node_id in self.circuit_breakers:
                self.circuit_breakers.pop(node_id, None)
                changed = True
            if prefix_hash:
                # Store the exact-model key and the generic bucket so
                # "auto"/"local"/"" lookups also hit nodes warmed for this prefix.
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
        model_key = _normalize_affinity_model(model)
        keys = [(prefix_hash, model_key)]
        now = time.monotonic()
        with self._lock:
            for key in keys:
                entry = self._prefix_affinity.get(key)
                if entry is None:
                    continue
                nid, ts = entry
                if (now - ts) > PREFIX_CACHE_TTL_S:
                    self._prefix_affinity.pop(key, None)
                    self._prefix_key_hits.pop(key, None)
                    continue
                self._prefix_affinity.move_to_end(key)
                return nid
            return None

    def prefix_cache_state(self) -> dict[str, Any]:
        """SV-02: bounded snapshot of prefix-affinity reuse for operators and tests."""
        with self._lock:
            hits = dict(self._prefix_key_hits)
            entries = len(self._prefix_affinity)
            per_node = {nid: dict(stats) for nid, stats in self._prefix_node_stats.items()}
        return {
            "entries": entries,
            "max_entries": PREFIX_CACHE_MAX,
            "hot_entries": sum(1 for n in hits.values() if n >= HOT_PREFIX_MIN_HITS),
            "hot_key_hits": sum(n for n in hits.values() if n >= HOT_PREFIX_MIN_HITS),
            "total_hits": sum(hits.values()),
            "hot_min_hits": HOT_PREFIX_MIN_HITS,
            "per_node": per_node,
        }

    def _prefix_reuse_ratio_locked(self, node_id: str) -> float | None:
        """SV-02: share of a node's successful routes that were prefix-affinity hits (None = too few samples)."""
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

    def score_candidate(
        self,
        node: dict[str, Any],
        *,
        prefix_node_id: str | None = None,
        requested_model: str = "",
        now: float | None = None,
    ) -> float | None:
        """
        Score an eligible serving node. Returns None if the node must be excluded
        (client-only, standby, rpc-worker, tailnet-peer, offline, drained,
        thermally aborted, or open circuit).
        """
        ts = time.monotonic() if now is None else now
        if str(node.get("role") or "") != "serving":
            return None
        if node.get("status") != "online" or not node.get("online"):
            return None
        nid = str(node.get("id") or node.get("node_id") or "")
        alt_nid = str(node.get("node_id") or "")
        # Manifests and beacons may key the same node by either id; match both.
        ids = list(dict.fromkeys(i for i in (nid, alt_nid) if i))
        with self._lock:
            if any(i in self.disabled_nodes for i in ids):
                return None
            half_open = False
            for i in ids:
                cb = self.circuit_breakers.get(i)
                if cb is None:
                    continue
                if ts < float(cb.get("until", 0.0)):
                    return None
                half_open = True

        t_c = node.get("thermal_c")
        t_abt = node.get("thermal_abort_c")
        if isinstance(t_c, (int, float)) and isinstance(t_abt, (int, float)) and t_c >= t_abt:
            return None

        score = 50.0
        if half_open:
            score -= 10.0

        req_m = requested_model.strip().lower()
        if req_m and req_m not in ("auto", "local", "default"):
            match_rank = _node_model_match_rank(node, req_m)
            if match_rank == 2:
                score += 40.0
            elif match_rank == 1:
                score += 20.0

        slots_tot = int(node.get("slots_total") or 0)
        slots_busy = int(node.get("slots_busy") or 0)
        has_free_slot = True
        if slots_tot > 0:
            free = max(0, slots_tot - slots_busy)
            has_free_slot = free > 0
            score += 25.0 * (free / slots_tot) if has_free_slot else -40.0

        is_warm_hot = False
        t_rej = node.get("thermal_reject_c")
        if isinstance(t_c, (int, float)) and isinstance(t_rej, (int, float)) and t_c >= t_rej:
            score -= 30.0
            is_warm_hot = True

        if prefix_node_id and prefix_node_id in ids and has_free_slot and not is_warm_hot:
            score += 35.0

        ewma = self.hub.get_ewma_tps(nid)
        if ewma is not None and ewma > 0:
            score += min(20.0, ewma / 4.0)

        # SV-02 cache-aware scoring: favour nodes with a proven prefix-reuse track record.
        with self._lock:
            reuse = self._prefix_reuse_ratio_locked(nid)
        if reuse is not None and reuse > 0:
            score += PREFIX_REUSE_WEIGHT * reuse

        transport = str(node.get("transport") or "lan").lower()
        link_mode = str(node.get("link_mode") or "unknown").lower()
        if transport == "loopback" or node.get("is_local"):
            score += 10.0
        elif link_mode.startswith("relay:"):
            score -= 25.0
        elif link_mode in ("direct", "self") or transport == "lan":
            score += 6.0

        lat = node.get("latency_ms")
        if isinstance(lat, (int, float)) and math.isfinite(float(lat)) and lat >= 0:
            score -= min(15.0, float(lat) / 25.0)

        return round(score, 3)

    def select_candidates(
        self,
        nodes: list[dict[str, Any]],
        *,
        messages: list[dict[str, Any]] | None = None,
        requested_model: str = "",
        route: str = "default",
        prefix_hash: str | None = None,
        system: Any = None,
        tools: Any = None,
        exclude_utility: bool = True,
    ) -> list[dict[str, Any]]:
        if prefix_hash is None:
            prefix_hash = compute_prefix_hash(messages, system=system, tools=tools)
        prefix_nid = self.lookup_prefix_node(prefix_hash, requested_model)
        now = time.monotonic()
        scored: list[tuple[float, dict[str, Any]]] = []
        with self._lock:
            override_target = self.route_overrides.get(route.lower()) or self.route_overrides.get("default")
        req_m = requested_model.strip().lower()
        explicit_model = bool(req_m and req_m not in ("auto", "local", "default"))
        util_tokens = ("d1-", "d1_", "reranker", "bge-reranker", "compaction")
        for node in nodes:
            if exclude_utility and not explicit_model:
                if node.get("chat_eligible") is False or node.get("is_utility") is True:
                    continue
                rtag = str(node.get("role_tag") or node.get("utility_role") or "").strip().lower()
                if rtag in ("utility", "systemone", "reranker", "compaction"):
                    continue
                n_low = str(node.get("name") or "").strip().lower()
                a_low = str(node.get("active_model") or "").strip().lower()
                m_list = [str(m).strip().lower() for m in (node.get("models") or []) if m]
                if any(tok in n_low or tok in a_low for tok in util_tokens):
                    continue
                if m_list and all(any(tok in m for tok in util_tokens) for m in m_list):
                    continue
            sc = self.score_candidate(
                node,
                prefix_node_id=prefix_nid,
                requested_model=requested_model,
                now=now,
            )
            if sc is None:
                continue
            ids = {str(v) for v in (node.get("id"), node.get("node_id")) if v}
            if override_target and (
                override_target in ids or str(node.get("name") or "") == override_target
            ):
                # Overrides only boost compatible nodes when an explicit model was requested.
                if not explicit_model or _node_model_match_rank(node, req_m) > 0:
                    sc += 1000.0
            scored.append((sc, node))
        if explicit_model:
            exact = [pair for pair in scored if _node_model_match_rank(pair[1], req_m) == 2]
            partial = [pair for pair in scored if _node_model_match_rank(pair[1], req_m) == 1]
            if exact:
                scored = exact
            elif partial:
                scored = partial
            else:
                # Fail closed: never route an explicit model request to an unrelated model.
                scored = []
        scored.sort(key=lambda pair: -pair[0])
        return [n for _, n in scored]

    # ------------------------------------------------------------------ SV-09 cascade

    def _cascade_begin(
        self,
        req_model: str,
        messages: list[dict[str, Any]],
        *,
        escalate: bool = False,
        confidence: float | None = None,
    ) -> dict[str, Any] | None:
        """Return the initial cascade context for this request, or None when cascade routing is off.

        Active only when tiers are configured and the request asks for "cascade" (or "auto").
        Asking for "cascade" without configured tiers fails closed.
        """
        tiers = self.cascade_tiers
        low = str(req_model or "").strip().lower()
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
        initial = mod.route_initial(
            tiers,
            prompt_tokens=prompt_tokens,
            task_class=CASCADE_TASK_CLASS_DEFAULT,
            force_heavy=escalate,
        )
        return {
            "module": mod,
            "prompt_tokens": prompt_tokens,
            "confidence": conf_val,
            "tier": initial.selected_tier,
            "model": initial.model,
            "initial": initial,
            "escalated": False,
            "attempts": [],
        }

    def _cascade_evaluate(
        self,
        ctx: dict[str, Any],
        *,
        content: str,
        reasoning: str,
        finish_reason: str,
        has_tool_calls: bool = False,
        response_format: Any = None,
    ) -> Any:
        """Judge one cheap-tier answer: escalate on empty/refusal/length-cap/low-confidence signals.

        A reasoning-only terminal response with no visible content and no tool call is invalid
        and must escalate rather than pass silently.
        """
        mod = ctx["module"]
        text = (content or "").strip()
        if has_tool_calls:
            schema_valid = True
        else:
            schema_valid = bool(text) and not _cascade_refusal(text) and _validate_response_format(text, response_format)
        confidence = ctx["confidence"] if ctx["confidence"] is not None else 1.0
        return mod.evaluate_escalation(
            self.cascade_tiers,
            current_tier=ctx["tier"],
            confidence=confidence,
            task_class=CASCADE_TASK_CLASS_DEFAULT,
            prompt_tokens=ctx["prompt_tokens"],
            finish_reason=finish_reason or "stop",
            schema_valid=schema_valid,
        )

    def plan_cascade(self, body: dict[str, Any]) -> dict[str, Any]:
        """Pure planning decision for POST /v1/cascade/plan (no node is contacted).

        tiers come from the request body or, when omitted, from the configured cascade file.
        Raises ValueError for any invalid input (fail closed) and RuntimeError when the
        cascade module is unavailable.
        """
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
            tiers = self.cascade_tiers
            if tiers is None:
                raise ValueError(
                    f"cascade_not_configured: supply 'tiers' or set {_CASCADE_ENV} on the router"
                )
            source = "config"
        else:
            tiers = tuple(_cascade_tiers_from_list(mod, tiers_raw))
            source = "request"
        prompt_tokens = body.get("prompt_tokens")
        if prompt_tokens is None:
            prompt_tokens = estimate_prompt_tokens(prompt)
        elif isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int) or not 0 <= prompt_tokens <= 10**9:
            raise ValueError("prompt_tokens must be an integer in [0, 1000000000]")
        confidence = _check_confidence(body.get("confidence"))
        task_class = body.get("task_class")
        if task_class is None:
            task_class = CASCADE_TASK_CLASS_DEFAULT
        if not isinstance(task_class, str) or not task_class.strip() or len(task_class) > 64 \
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in task_class):
            raise ValueError("task_class must be a short printable string")
        thresholds = body.get("thresholds")
        if thresholds is not None and not isinstance(thresholds, dict):
            raise ValueError("thresholds must be a JSON object or null")
        initial = mod.route_initial(tiers, prompt_tokens=prompt_tokens, task_class=task_class)
        decision = initial
        if confidence is not None:
            decision = mod.evaluate_escalation(
                tiers,
                current_tier=initial.selected_tier,
                confidence=float(confidence),
                task_class=task_class,
                prompt_tokens=prompt_tokens,
                thresholds=thresholds,
            )
        return {
            "schema": mod.SCHEMA,
            "tier": decision.selected_tier,
            "model": decision.model,
            "escalated": decision.escalated,
            "cost_saved_ratio": 0.0 if decision.escalated else initial.est_compute_saved_ratio,
            "reason": decision.reason,
            "confidence": decision.confidence,
            "threshold": decision.threshold,
            "task_class": decision.task_class,
            "prompt_tokens": prompt_tokens,
            "initial_tier": initial.selected_tier,
            "tiers_source": source,
        }

    def stream_chat_routed(
        self,
        *,
        nodes: list[dict[str, Any]],
        body: dict[str, Any],
        route: str = "auto",
        priority: str = "P1",
        client: str = "router",
        on_event: Callable[[dict[str, Any]], None] | None = None,
        saved_path: Path | None = None,
        timeout_s: float = 90.0,
        trusted_only: bool = True,
        max_stream_bytes: int = MAX_STREAM_BYTES,
        stream_deadline_s: float = STREAM_DEADLINE_S,
        escalate: bool = False,
        confidence: float | None = None,
    ) -> dict[str, Any]:
        """
        Execute an OpenAI-compatible chat completion across ranked mesh candidates
        with priority gating, keep-alive pooling, automatic pre-first-byte failover,
        and live telemetry hub recording.

        When cascade tiers are configured and body["model"] is "cascade" (or "auto"),
        SV-09 routes cheap-first: the cheapest fitting tier's model is requested first
        and the request escalates to the next tier only on an empty/refusal/length-cap/
        low-confidence signal or an explicit escalate=True (X-Mesh-Escalate). Deltas are
        buffered until that judgement so nothing cheap is streamed before a possible retry.
        """
        messages = body.get("messages") if isinstance(body.get("messages"), list) else []
        req_model = str(body.get("model") or "")
        prompt_text = _messages_to_prompt_text(messages)
        prompt_preview = ""
        for msg in reversed(messages):
            if isinstance(msg, dict) and str(msg.get("role") or "") == "user":
                prompt_preview = str(msg.get("content") or "")[:96]
                break
        prefix_hash = compute_prefix_hash(messages)
        kloop_plan = self._evaluate_kloop_plan(prompt_text)
        cascade = self._cascade_begin(req_model, messages, escalate=escalate, confidence=confidence)
        current_model = cascade["model"] if cascade is not None else req_model
        trusted_nodes = [n for n in nodes if mesh.is_trusted_mesh_node(n)] if trusted_only else nodes
        prefix_nid = self.lookup_prefix_node(prefix_hash, current_model)
        candidates = self.select_candidates(
            trusted_nodes,
            messages=messages,
            requested_model=current_model,
            route=route,
        )
        if not candidates:
            raise RuntimeError("no healthy serving mesh nodes available")

        if not self.gate.acquire(priority=priority, timeout_s=min(timeout_s, 30.0)):
            raise RuntimeError("router concurrency queue timed out")

        try:
            saved_by_id = {sp["id"]: sp for sp in mesh.load_saved_peers(saved_path)}
            last_err = ""
            disagg_ctx: dict[str, Any] | None = None
            disagg_plan = self._plan_disagg_pd(candidates, prompt_text, body) if cascade is None else None
            if disagg_plan is not None:
                p_cand = disagg_plan["prefill_node"]
                d_cand = disagg_plan["decode_node"]
                p_nid = str(p_cand.get("id") or p_cand.get("node_id") or "")
                d_nid = str(d_cand.get("id") or d_cand.get("node_id") or "")
                p_name = str(p_cand.get("name") or p_cand.get("host") or "")
                d_name = str(d_cand.get("name") or d_cand.get("host") or "")
                p_model = current_model if current_model and current_model != "auto" else (p_cand.get("active_model") or "local")
                p_call_id = self.hub.start_call(
                    route=route,
                    node_id=p_nid,
                    node_name=p_name,
                    model=p_model,
                    priority=priority,
                    client=client,
                    stream=False,
                    link_mode=str(p_cand.get("link_mode") or "unknown"),
                    prompt_preview=prompt_preview,
                )
                try:
                    s1 = self._execute_disagg_stage1_prefill(
                        endpoint="/v1/chat/completions",
                        p_cand=p_cand,
                        d_cand=d_cand,
                        body=body,
                        model_use=p_model,
                        saved_by_id=saved_by_id,
                        kloop_plan=kloop_plan,
                        call_id=p_call_id,
                        timeout_s=timeout_s,
                    )
                    self.record_success(p_nid, prefix_hash=prefix_hash, model=p_model, prefix_hit=False)
                    self.hub.finish_call(
                        p_call_id,
                        status=200,
                        latency_ms=s1["prefill_ms"],
                        prompt_tokens=s1["prompt_tokens"],
                        cached_tokens=s1["cached_tokens"],
                        kloop_plan=kloop_plan,
                        disagg_pd={
                            "mode": "disaggregated",
                            "prefill_node": p_name,
                            "prefill_node_id": p_nid,
                            "decode_node": d_name,
                            "decode_node_id": d_nid,
                            "prefill_ms": s1["prefill_ms"],
                            "transfer_kv_dtype": disagg_plan["receipt"]["transfer_kv_dtype"],
                            "kv_transfer_bytes": disagg_plan["receipt"]["kv_transfer_bytes"],
                            "est_speedup": disagg_plan["receipt"]["speedup_vs_colocated"],
                            "slot_transfer": s1["slot_transfer"],
                        },
                    )
                    disagg_ctx = {
                        "prefill_node": p_name,
                        "prefill_node_id": p_nid,
                        "decode_node": d_name,
                        "decode_node_id": d_nid,
                        "prefill_ms": s1["prefill_ms"],
                        "prefill_prompt_tokens": s1["prompt_tokens"],
                        "prefill_cached_tokens": s1["cached_tokens"],
                        "slot_transfer": s1["slot_transfer"],
                        "receipt": disagg_plan["receipt"],
                    }
                    candidates = [d_cand] + [c for c in candidates if str(c.get("id") or c.get("node_id") or "") != d_nid]
                except (OSError, http.client.HTTPException, ValueError, RuntimeError) as exc:
                    last_err = _sanitize_text(exc, 120)
                    self.record_failure(p_nid, last_err)
                    self._inc_disagg_stat("fallbacks")
                    self.hub.finish_call(p_call_id, status=502, error=last_err, kloop_plan=kloop_plan)
                    # Fail closed cleanly to colocated routing, preferring the decode peer over the failed prefill peer.
                    candidates = [d_cand] + [
                        c for c in candidates
                        if str(c.get("id") or c.get("node_id") or "") not in (d_nid, p_nid)
                    ] + [p_cand]
            primary_name = str(candidates[0].get("name") or candidates[0].get("host") or "")
            idx = 0
            while idx < len(candidates):
                cur_idx = idx
                cand = candidates[cur_idx]
                idx += 1
                nid = str(cand.get("id") or "")
                nname = str(cand.get("name") or cand.get("host") or "")
                link_mode = str(cand.get("link_mode") or "unknown")
                model_use = current_model if current_model and current_model != "auto" else (cand.get("active_model") or "local")
                failover_tag = f"{primary_name}->{nname}" if cur_idx > 0 else ""
                is_disagg_stage2 = disagg_ctx is not None and cur_idx == 0 and (
                    str(cand.get("id") or cand.get("node_id") or "") == disagg_ctx["decode_node_id"]
                )
                call_id = self.hub.start_call(
                    route=route,
                    node_id=nid,
                    node_name=nname,
                    model=model_use,
                    priority=priority,
                    client=client,
                    stream=bool(body.get("stream", True)),
                    link_mode=link_mode,
                    failover=failover_tag,
                    prompt_preview=prompt_preview,
                )
                t0 = time.monotonic()
                stream_deadline = t0 + max(0.05, float(stream_deadline_s))
                byte_cap = max(1, int(max_stream_bytes))
                first_tok_ms: float | None = None
                content_parts: list[str] = []
                reasoning_parts: list[str] = []
                tool_calls_by_idx: dict[int, dict[str, Any]] = {}
                saw_tool_calls = False
                # SV-09: hold deltas back until the cascade judgement so an escalation never leaks cheap output.
                forward_events = on_event if cascade is None else None
                pending_deltas: list[dict[str, Any]] = []
                upstream_finish = ""
                stream_chunks = 0
                stream_bytes = 0
                prompt_toks = 0
                comp_toks = 0
                cached_toks = 0
                emitted_any = False
                conn: http.client.HTTPConnection | None = None
                resp: http.client.HTTPResponse | None = None
                pinned: dict[str, Any] | None = None
                from_pool = False
                try:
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
                    conn, from_pool = self.pool.acquire_ex(pinned, timeout_s=timeout_s)
                    stream_opts = dict(body["stream_options"]) if isinstance(body.get("stream_options"), dict) else {}
                    stream_opts["include_usage"] = True
                    out_body = {**body, "model": model_use, "stream": True, "stream_options": stream_opts}
                    if is_disagg_stage2:
                        out_body["cache_prompt"] = True
                    raw_payload = json.dumps(out_body, ensure_ascii=True).encode("utf-8")
                    headers = {
                        "Content-Type": "application/json",
                        "Accept": "text/event-stream",
                        "Content-Length": str(len(raw_payload)),
                        "Connection": "keep-alive",
                    }
                    if kloop_plan is not None:
                        headers["X-Sandrune-Kloop-Plan"] = _sanitize_text(kloop_plan.get("plan_name"), 32)
                    if is_disagg_stage2 and disagg_ctx is not None:
                        headers["X-Sandrune-Disagg-Stage"] = "decode"
                        headers["X-Sandrune-Prefill-Node"] = _sanitize_text(disagg_ctx["prefill_node"], 64)
                        headers["X-Sandrune-Prefill-Ms"] = f"{float(disagg_ctx['prefill_ms']):.2f}"
                    if pinned["pinned_ip"] != pinned["host"]:
                        headers["Host"] = pinned["host_header"]
                    if token:
                        headers["Authorization"] = f"Bearer {token}"
                    try:
                        conn.request("POST", "/v1/chat/completions", body=raw_payload, headers=headers)
                        resp = conn.getresponse()
                    except (OSError, http.client.HTTPException):
                        if not from_pool:
                            raise
                        # A pooled keep-alive socket may have been closed by the peer
                        # (stale FIN) before we wrote; retry ONCE on a fresh socket.
                        self.pool.discard(conn)
                        conn = mesh.open_connection_for_pinned(pinned, timeout_s=timeout_s)
                        from_pool = False
                        conn.request("POST", "/v1/chat/completions", body=raw_payload, headers=headers)
                        resp = conn.getresponse()
                    if resp.status >= 500:
                        # An unread 5xx without Content-Length can hang resp.read();
                        # close immediately and fail over to the next candidate.
                        status_code = resp.status
                        resp.close()
                        resp = None
                        raise OSError(f"upstream HTTP {status_code}")
                    if resp.status >= 400:
                        err_txt = ""
                        has_body = bool(resp.chunked) or (resp.length is not None and resp.length > 0)
                        if has_body:
                            try:
                                if conn.sock is not None:
                                    conn.sock.settimeout(1.0)
                            except OSError:
                                pass
                            try:
                                err_txt = resp.read(4096).decode("utf-8", "replace")
                            except (OSError, http.client.HTTPException):
                                err_txt = ""
                        status_code = resp.status
                        resp.close()
                        resp = None
                        self.hub.finish_call(call_id, status=status_code, error=err_txt[:120])
                        raise RuntimeError(f"mesh peer {nname} returned HTTP {status_code}")
                    while True:
                        rem = stream_deadline - time.monotonic()
                        if rem <= 0.0:
                            raise OSError("stream deadline exceeded")
                        if conn.sock is not None:
                            try:
                                conn.sock.settimeout(min(float(timeout_s), max(0.05, rem)))
                            except OSError:
                                pass
                        line = resp.readline(65536)
                        if not line:
                            break
                        stream_bytes += len(line)
                        if stream_bytes > byte_cap:
                            raise OSError("stream byte limit exceeded")
                        text = line.decode("utf-8", "replace").strip()
                        if not text.startswith("data:"):
                            continue
                        data_s = text[5:].strip()
                        if data_s == "[DONE]":
                            break
                        try:
                            ev = json.loads(data_s)
                        except ValueError:
                            continue
                        if not isinstance(ev, dict):
                            continue
                        usage = ev.get("usage")
                        if isinstance(usage, dict):
                            prompt_toks = int(usage.get("prompt_tokens") or prompt_toks)
                            comp_toks = int(usage.get("completion_tokens") or comp_toks)
                            pd = usage.get("prompt_tokens_details")
                            if isinstance(pd, dict):
                                cached_toks = int(pd.get("cached_tokens") or cached_toks)
                        choices = ev.get("choices")
                        if isinstance(choices, list) and choices:
                            ch0 = choices[0] if isinstance(choices[0], dict) else {}
                            fr = ch0.get("finish_reason")
                            if isinstance(fr, str) and fr:
                                upstream_finish = fr
                            delta = ch0.get("delta") if isinstance(ch0, dict) else None
                            if isinstance(delta, dict):
                                if first_tok_ms is None and (delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls")):
                                    first_tok_ms = (time.monotonic() - t0) * 1000.0
                                has_tok = False
                                r_txt = delta.get("reasoning_content")
                                if isinstance(r_txt, str) and r_txt:
                                    reasoning_parts.append(r_txt)
                                    has_tok = True
                                th_txt = delta.get("thinking")
                                if isinstance(th_txt, str) and th_txt:
                                    reasoning_parts.append(th_txt)
                                    has_tok = True
                                if _assemble_tool_call_delta(tool_calls_by_idx, delta.get("tool_calls")):
                                    saw_tool_calls = True
                                    has_tok = True
                                    emitted_any = True
                                if delta.get("content"):
                                    if forward_events is None:
                                        content_parts.append(str(delta["content"]))
                                    has_tok = True
                                    emitted_any = True
                                if has_tok:
                                    stream_chunks += 1
                                if forward_events is not None:
                                    try:
                                        forward_events(delta)
                                    except OSError as exc:
                                        raise _ClientDisconnected(str(exc)) from exc
                                elif has_tok and cascade is not None:
                                    pending_deltas.append(dict(delta))
                    mesh.drain_and_release_pooled_conn(
                        self.pool,
                        pinned,
                        conn,
                        resp,
                        reusable=True,
                    )
                    conn = None
                    resp = None
                    lat_ms = (time.monotonic() - t0) * 1000.0
                    eff_toks = comp_toks if comp_toks > 0 else stream_chunks
                    tps = (eff_toks / max(0.001, (lat_ms - (first_tok_ms or 0.0)) / 1000.0)) if eff_toks > 0 else None
                    self.record_success(nid, prefix_hash=prefix_hash, model=model_use, prefix_hit=(prefix_nid == nid))
                    assembled_tool_calls = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
                    valid_tool_calls = bool(assembled_tool_calls) and _tool_calls_are_valid(assembled_tool_calls)
                    if saw_tool_calls and not upstream_finish:
                        upstream_finish = "tool_calls"
                    cascade_rec: dict[str, Any] | None = None
                    if cascade is not None:
                        decision = self._cascade_evaluate(
                            cascade,
                            content="".join(content_parts),
                            reasoning="".join(reasoning_parts),
                            finish_reason=upstream_finish,
                            has_tool_calls=valid_tool_calls,
                            response_format=body.get("response_format"),
                        )
                        next_candidates: list[dict[str, Any]] = []
                        if decision.escalated:
                            # An escalation is only real on a node that advertises the heavier model;
                            # otherwise stay on the cheap answer (honest escalation_unavailable).
                            next_model = str(decision.model or "").strip().lower()
                            next_candidates = [
                                n for n in self.select_candidates(
                                    trusted_nodes,
                                    messages=messages,
                                    requested_model=decision.model,
                                    route=route,
                                )
                                if _node_model_match_rank(n, next_model) > 0
                            ]
                        escalated_now = decision.escalated and bool(next_candidates)
                        stay_reason = decision.reason if (not decision.escalated or escalated_now) else "escalation_unavailable"
                        cascade["attempts"].append({
                            "tier": cascade["tier"],
                            "model": model_use,
                            "node": nname,
                            "reason": stay_reason,
                            "escalated": escalated_now,
                        })
                        if escalated_now:
                            cascade["escalated"] = True
                            cascade_rec = {
                                "tier": cascade["tier"], "model": model_use, "escalated": True,
                                "cost_saved_ratio": 0.0, "reason": stay_reason,
                                "attempts": list(cascade["attempts"]),
                            }
                            self.hub.publish("cascade", {"call_id": call_id, "node": nname, **_sanitize_cascade(cascade_rec)})
                            self.hub.finish_call(
                                call_id, status=200, ttft_ms=first_tok_ms, latency_ms=lat_ms, tok_per_sec=tps,
                                prompt_tokens=prompt_toks, completion_tokens=eff_toks, cached_tokens=cached_toks,
                                cascade=cascade_rec,
                            )
                            # Discard the cheap answer and reset the candidate queue to the next tier
                            # (bounded by tier count: evaluate_escalation reports at_top_tier at the top).
                            cascade["tier"] = decision.selected_tier
                            current_model = decision.model
                            cascade["model"] = current_model
                            prefix_nid = self.lookup_prefix_node(prefix_hash, current_model)
                            candidates = list(next_candidates)
                            idx = 0
                            primary_name = str(candidates[0].get("name") or candidates[0].get("host") or "")
                            continue
                        # Final record describes the whole request: escalated iff any attempt was promoted,
                        # and the cheap-tier saving only counts when the request stayed cheap.
                        request_escalated = bool(cascade.get("escalated"))
                        cascade_rec = {
                            "tier": cascade["tier"], "model": model_use, "escalated": request_escalated,
                            "cost_saved_ratio": 0.0 if request_escalated else cascade["initial"].est_compute_saved_ratio,
                            "reason": stay_reason, "attempts": list(cascade["attempts"]),
                        }
                        self.hub.publish("cascade", {"call_id": call_id, "node": nname, **_sanitize_cascade(cascade_rec)})
                    # SV-09: nothing was streamed before the judgement; replay the buffered deltas now.
                    if forward_events is None and on_event is not None:
                        for delta in pending_deltas:
                            try:
                                on_event(delta)
                            except OSError as exc:
                                raise _ClientDisconnected(str(exc)) from exc
                    disagg_meta: dict[str, Any] | None = None
                    if is_disagg_stage2 and disagg_ctx is not None:
                        self._inc_disagg_stat("disaggregated")
                        disagg_meta = {
                            "mode": "disaggregated",
                            "prefill_node": disagg_ctx["prefill_node"],
                            "prefill_node_id": disagg_ctx["prefill_node_id"],
                            "decode_node": disagg_ctx["decode_node"],
                            "decode_node_id": disagg_ctx["decode_node_id"],
                            "prefill_ms": round(float(disagg_ctx["prefill_ms"]), 2),
                            "decode_ms": round(lat_ms, 2),
                            "transfer_kv_dtype": disagg_ctx["receipt"]["transfer_kv_dtype"],
                            "kv_transfer_bytes": disagg_ctx["receipt"]["kv_transfer_bytes"],
                            "est_speedup": disagg_ctx["receipt"]["speedup_vs_colocated"],
                            "slot_transfer": bool(disagg_ctx["slot_transfer"]),
                        }
                        if prompt_toks == 0:
                            prompt_toks = int(disagg_ctx.get("prefill_prompt_tokens") or 0)
                        if cached_toks == 0:
                            cached_toks = int(disagg_ctx.get("prefill_cached_tokens") or 0)
                    finished = self.hub.finish_call(
                        call_id,
                        status=200,
                        ttft_ms=first_tok_ms,
                        latency_ms=lat_ms,
                        tok_per_sec=tps,
                        prompt_tokens=prompt_toks,
                        completion_tokens=eff_toks,
                        cached_tokens=cached_toks,
                        cascade=cascade_rec,
                        kloop_plan=kloop_plan,
                        disagg_pd=disagg_meta,
                    )
                    result: dict[str, Any] = {
                        "ok": True,
                        "call_id": call_id,
                        "node_id": nid,
                        "node": nname,
                        "model": model_use,
                        "link_mode": link_mode,
                        "failover": failover_tag,
                        "content": "".join(content_parts),
                        "reasoning_content": "".join(reasoning_parts),
                        "tool_calls": assembled_tool_calls,
                        "finish_reason": upstream_finish,
                        "usage": {
                            "prompt_tokens": prompt_toks,
                            "completion_tokens": comp_toks or eff_toks,
                            "cached_tokens": cached_toks,
                        },
                        "telemetry": finished,
                    }
                    if cascade_rec is not None:
                        result["cascade"] = _sanitize_cascade(cascade_rec)
                    if kloop_plan is not None:
                        result["kloop_plan"] = _sanitize_kloop_plan(kloop_plan)
                    if disagg_meta is not None:
                        result["disagg_pd"] = _sanitize_disagg_meta(disagg_meta)
                    return result
                except _ClientDisconnected:
                    lat_ms = (time.monotonic() - t0) * 1000.0
                    eff_toks = comp_toks if comp_toks > 0 else stream_chunks
                    finished = self.hub.finish_call(
                        call_id,
                        status=499,
                        ttft_ms=first_tok_ms,
                        latency_ms=lat_ms,
                        prompt_tokens=prompt_toks,
                        completion_tokens=eff_toks,
                        cached_tokens=cached_toks,
                        error="client_disconnected",
                    )
                    return {
                        "ok": False,
                        "client_disconnected": True,
                        "call_id": call_id,
                        "node_id": nid,
                        "node": nname,
                        "model": model_use,
                        "link_mode": link_mode,
                        "failover": failover_tag,
                        "content": "",
                        "reasoning_content": "".join(reasoning_parts),
                        "finish_reason": upstream_finish,
                        "usage": {
                            "prompt_tokens": prompt_toks,
                            "completion_tokens": comp_toks or eff_toks,
                            "cached_tokens": cached_toks,
                        },
                        "telemetry": finished,
                    }
                except (OSError, http.client.HTTPException, ValueError) as exc:
                    last_err = _sanitize_text(exc, 120)
                    if is_disagg_stage2 and not emitted_any:
                        self._inc_disagg_stat("fallbacks")
                        disagg_ctx = None
                    self.record_failure(nid, last_err)
                    self.hub.finish_call(call_id, status=502, error=last_err, kloop_plan=kloop_plan)
                    if emitted_any:
                        raise RuntimeError(f"stream interrupted on {nname}: {last_err}") from exc
                finally:
                    if resp is not None:
                        try:
                            resp.close()
                        except OSError:
                            pass
                    if conn is not None:
                        self.pool.discard(conn)
            raise RuntimeError(f"all mesh candidates failed: {last_err}")
        finally:
            self.gate.release()

    def stream_messages_routed(
        self,
        *,
        nodes: list[dict[str, Any]],
        body: dict[str, Any],
        raw_body: bytes | None = None,
        anthropic_version: str = ANTHROPIC_VERSION_DEFAULT,
        anthropic_beta: str = "",
        route: str = "auto",
        priority: str = "P1",
        client: str = "router",
        on_stream_start: Callable[[dict[str, str], dict[str, str]], None] | None = None,
        on_stream_chunk: Callable[[bytes], None] | None = None,
        saved_path: Path | None = None,
        timeout_s: float = 90.0,
        trusted_only: bool = True,
        max_stream_bytes: int = MAX_STREAM_BYTES,
        stream_deadline_s: float = STREAM_DEADLINE_S,
    ) -> dict[str, Any]:
        """
        Pass an Anthropic /v1/messages request through natively to a healthy mesh
        peer's POST /v1/messages endpoint, preserving request fields, Anthropic
        headers, SSE bytes and non-streaming JSON verbatim. Falls back to the
        legacy OpenAI chat translation only via _NativeMessagesUnsupported when
        the selected upstream answers HTTP 404/405 before first byte.
        """
        messages = body.get("messages") if isinstance(body.get("messages"), list) else []
        req_model = str(body.get("model") or "")
        want_stream = bool(body.get("stream", False))
        prompt_preview = ""
        for msg in reversed(messages):
            if isinstance(msg, dict) and str(msg.get("role") or "").lower() == "user":
                prompt_preview = _anthropic_flat_text(msg.get("content"))[:96]
                break
        prefix_hash = compute_prefix_hash(
            messages,
            system=body.get("system"),
            tools=body.get("tools"),
        )
        candidates = self.select_candidates(
            [n for n in nodes if mesh.is_trusted_mesh_node(n)] if trusted_only else nodes,
            messages=messages,
            requested_model=req_model,
            route=route,
            prefix_hash=prefix_hash,
        )
        if not candidates:
            raise RuntimeError("no healthy serving mesh nodes available")
        if not self.gate.acquire(priority=priority, timeout_s=min(timeout_s, 30.0)):
            raise RuntimeError("router concurrency queue timed out")
        if isinstance(raw_body, (bytes, bytearray)) and len(raw_body) > 0:
            raw_payload = bytes(raw_body)
        else:
            raw_payload = json.dumps(body, ensure_ascii=True).encode("utf-8")
        try:
            saved_by_id = {sp["id"]: sp for sp in mesh.load_saved_peers(saved_path)}
            last_err = ""
            last_upstream_error: _MessagesUpstreamError | None = None
            primary_name = str(candidates[0].get("name") or candidates[0].get("host") or "")
            for idx, cand in enumerate(candidates):
                nid = str(cand.get("id") or "")
                nname = str(cand.get("name") or cand.get("host") or "")
                link_mode = str(cand.get("link_mode") or "unknown")
                model_use = req_model if req_model and req_model != "auto" else (cand.get("active_model") or "local")
                failover_tag = f"{primary_name}->{nname}" if idx > 0 else ""
                call_id = self.hub.start_call(
                    route=route,
                    node_id=nid,
                    node_name=nname,
                    model=model_use,
                    priority=priority,
                    client=client,
                    stream=want_stream,
                    link_mode=link_mode,
                    failover=failover_tag,
                    prompt_preview=prompt_preview,
                )
                t0 = time.monotonic()
                stream_deadline = t0 + max(0.05, float(stream_deadline_s))
                byte_cap = max(1, int(max_stream_bytes))
                first_tok_ms: float | None = None
                stream_chunks = 0
                stream_bytes = 0
                usage_counts = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
                emitted_any = False
                meta = {
                    "call_id": call_id,
                    "node": nname,
                    "link_mode": link_mode,
                    "failover": failover_tag,
                }
                conn: http.client.HTTPConnection | None = None
                resp: http.client.HTTPResponse | None = None
                pinned: dict[str, Any] | None = None
                from_pool = False
                try:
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
                    conn, from_pool = self.pool.acquire_ex(pinned, timeout_s=timeout_s)
                    headers = {
                        "Content-Type": "application/json",
                        "Accept": "text/event-stream" if want_stream else "application/json",
                        "Content-Length": str(len(raw_payload)),
                        "Connection": "keep-alive",
                    }
                    if anthropic_version:
                        headers["anthropic-version"] = _sanitize_text(anthropic_version, 64)
                    if anthropic_beta:
                        headers["anthropic-beta"] = _sanitize_text(anthropic_beta, 160)
                    if pinned["pinned_ip"] != pinned["host"]:
                        headers["Host"] = pinned["host_header"]
                    if token:
                        headers["Authorization"] = f"Bearer {token}"
                    try:
                        conn.request("POST", "/v1/messages", body=raw_payload, headers=headers)
                        resp = conn.getresponse()
                    except (OSError, http.client.HTTPException):
                        if not from_pool:
                            raise
                        self.pool.discard(conn)
                        conn = mesh.open_connection_for_pinned(pinned, timeout_s=timeout_s)
                        from_pool = False
                        conn.request("POST", "/v1/messages", body=raw_payload, headers=headers)
                        resp = conn.getresponse()
                    status_code = resp.status
                    up_headers = _capture_upstream_headers(resp)
                    if status_code in (404, 405):
                        resp.close()
                        resp = None
                        self.pool.discard(conn)
                        conn = None
                        self.hub.finish_call(
                            call_id,
                            status=status_code,
                            error="native_messages_unsupported",
                        )
                        raise _NativeMessagesUnsupported(
                            f"mesh peer {nname} does not support native /v1/messages (HTTP {status_code})"
                        )
                    if status_code >= 400:
                        err_body = b""
                        has_body = bool(resp.chunked) or (resp.length is not None and resp.length > 0)
                        if has_body:
                            try:
                                if conn.sock is not None:
                                    conn.sock.settimeout(1.0)
                            except OSError:
                                pass
                            try:
                                err_body = resp.read(MAX_ERROR_BODY_BYTES)
                            except (OSError, http.client.HTTPException):
                                err_body = b""
                        resp.close()
                        resp = None
                        self.pool.discard(conn)
                        conn = None
                        self.hub.finish_call(
                            call_id,
                            status=status_code,
                            error=err_body[:120].decode("utf-8", "replace"),
                        )
                        up_err = _MessagesUpstreamError(
                            status_code,
                            up_headers,
                            err_body,
                            call_id=call_id,
                            node=nname,
                            link_mode=link_mode,
                            failover=failover_tag,
                        )
                        if status_code >= 500:
                            last_err = f"upstream HTTP {status_code}"
                            self.record_failure(nid, last_err)
                            last_upstream_error = up_err
                            continue
                        raise up_err
                    if want_stream:
                        started_stream = False
                        saw_message_stop = False
                        pending_event = ""
                        while True:
                            rem = stream_deadline - time.monotonic()
                            if rem <= 0.0:
                                raise OSError("stream deadline exceeded")
                            if conn.sock is not None:
                                try:
                                    conn.sock.settimeout(min(float(timeout_s), max(0.05, rem)))
                                except OSError:
                                    pass
                            line = resp.readline(65536)
                            if not line:
                                break
                            stream_bytes += len(line)
                            if stream_bytes > byte_cap:
                                raise OSError("stream byte limit exceeded")
                            if not started_stream:
                                if on_stream_start is not None:
                                    try:
                                        on_stream_start(up_headers, meta)
                                    except OSError as exc:
                                        raise _ClientDisconnected(str(exc)) from exc
                                started_stream = True
                            if on_stream_chunk is not None:
                                try:
                                    on_stream_chunk(line)
                                except OSError as exc:
                                    raise _ClientDisconnected(str(exc)) from exc
                                emitted_any = True
                            text = line.decode("utf-8", "replace").strip()
                            if text.startswith("event:"):
                                pending_event = text[6:].strip()
                                continue
                            if text.startswith("data:"):
                                data_s = text[5:].strip()
                                try:
                                    ev = json.loads(data_s)
                                except ValueError:
                                    ev = None
                                if isinstance(ev, dict):
                                    ev_type = str(ev.get("type") or pending_event or "").strip()
                                    if ev_type == "message_start":
                                        msg_obj = ev.get("message")
                                        if isinstance(msg_obj, dict):
                                            _merge_anthropic_usage(msg_obj.get("usage"), usage_counts)
                                    elif ev_type == "message_delta":
                                        _merge_anthropic_usage(ev.get("usage"), usage_counts)
                                    elif ev_type == "content_block_delta":
                                        delta = ev.get("delta")
                                        if isinstance(delta, dict):
                                            piece = delta.get("text") or delta.get("thinking") or delta.get("partial_json") or ""
                                            if isinstance(piece, str) and piece:
                                                if first_tok_ms is None:
                                                    first_tok_ms = (time.monotonic() - t0) * 1000.0
                                                stream_chunks += 1
                                    elif ev_type == "message_stop":
                                        saw_message_stop = True
                                continue
                            if text == "" and saw_message_stop:
                                break
                        if not started_stream:
                            if on_stream_start is not None:
                                try:
                                    on_stream_start(up_headers, meta)
                                except OSError as exc:
                                    raise _ClientDisconnected(str(exc)) from exc
                            started_stream = True
                        mesh.drain_and_release_pooled_conn(
                            self.pool,
                            pinned,
                            conn,
                            resp,
                            reusable=True,
                        )
                        conn = None
                        resp = None
                        lat_ms = (time.monotonic() - t0) * 1000.0
                        prompt_toks = usage_counts["prompt_tokens"]
                        comp_toks = usage_counts["completion_tokens"]
                        cached_toks = usage_counts["cached_tokens"]
                        eff_toks = comp_toks if comp_toks > 0 else stream_chunks
                        tps = (eff_toks / max(0.001, (lat_ms - (first_tok_ms or 0.0)) / 1000.0)) if eff_toks > 0 else None
                        self.record_success(nid, prefix_hash=prefix_hash, model=model_use)
                        finished = self.hub.finish_call(
                            call_id,
                            status=200,
                            ttft_ms=first_tok_ms,
                            latency_ms=lat_ms,
                            tok_per_sec=tps,
                            prompt_tokens=prompt_toks,
                            completion_tokens=eff_toks,
                            cached_tokens=cached_toks,
                        )
                        return {
                            "ok": True,
                            "native": True,
                            "streaming": True,
                            "call_id": call_id,
                            "node_id": nid,
                            "node": nname,
                            "model": model_use,
                            "link_mode": link_mode,
                            "failover": failover_tag,
                            "usage": {
                                "prompt_tokens": prompt_toks,
                                "completion_tokens": comp_toks or eff_toks,
                                "cached_tokens": cached_toks,
                            },
                            "telemetry": finished,
                        }
                    body_buf = bytearray()
                    while True:
                        rem = stream_deadline - time.monotonic()
                        if rem <= 0.0:
                            raise OSError("stream deadline exceeded")
                        if conn.sock is not None:
                            try:
                                conn.sock.settimeout(min(float(timeout_s), max(0.05, rem)))
                            except OSError:
                                pass
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        body_buf.extend(chunk)
                        if len(body_buf) > byte_cap:
                            raise OSError("stream byte limit exceeded")
                    out_body = bytes(body_buf)
                    mesh.drain_and_release_pooled_conn(
                        self.pool,
                        pinned,
                        conn,
                        resp,
                        reusable=True,
                    )
                    conn = None
                    resp = None
                    try:
                        parsed = json.loads(out_body.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError):
                        parsed = None
                    if isinstance(parsed, dict):
                        _merge_anthropic_usage(parsed.get("usage"), usage_counts)
                    lat_ms = (time.monotonic() - t0) * 1000.0
                    prompt_toks = usage_counts["prompt_tokens"]
                    comp_toks = usage_counts["completion_tokens"]
                    cached_toks = usage_counts["cached_tokens"]
                    self.record_success(nid, prefix_hash=prefix_hash, model=model_use)
                    finished = self.hub.finish_call(
                        call_id,
                        status=200,
                        latency_ms=lat_ms,
                        prompt_tokens=prompt_toks,
                        completion_tokens=comp_toks,
                        cached_tokens=cached_toks,
                    )
                    return {
                        "ok": True,
                        "native": True,
                        "streaming": False,
                        "status": 200,
                        "headers": up_headers,
                        "body": out_body,
                        "call_id": call_id,
                        "node_id": nid,
                        "node": nname,
                        "model": model_use,
                        "link_mode": link_mode,
                        "failover": failover_tag,
                        "usage": {
                            "prompt_tokens": prompt_toks,
                            "completion_tokens": comp_toks,
                            "cached_tokens": cached_toks,
                        },
                        "telemetry": finished,
                    }
                except _NativeMessagesUnsupported:
                    raise
                except _MessagesUpstreamError:
                    raise
                except _ClientDisconnected:
                    lat_ms = (time.monotonic() - t0) * 1000.0
                    prompt_toks = usage_counts["prompt_tokens"]
                    comp_toks = usage_counts["completion_tokens"]
                    cached_toks = usage_counts["cached_tokens"]
                    eff_toks = comp_toks if comp_toks > 0 else stream_chunks
                    finished = self.hub.finish_call(
                        call_id,
                        status=499,
                        ttft_ms=first_tok_ms,
                        latency_ms=lat_ms,
                        prompt_tokens=prompt_toks,
                        completion_tokens=eff_toks,
                        cached_tokens=cached_toks,
                        error="client_disconnected",
                    )
                    return {
                        "ok": False,
                        "client_disconnected": True,
                        "native": True,
                        "streaming": want_stream,
                        "call_id": call_id,
                        "node_id": nid,
                        "node": nname,
                        "model": model_use,
                        "link_mode": link_mode,
                        "failover": failover_tag,
                        "telemetry": finished,
                    }
                except (OSError, http.client.HTTPException, ValueError) as exc:
                    last_err = _sanitize_text(exc, 120)
                    self.record_failure(nid, last_err)
                    self.hub.finish_call(call_id, status=502, error=last_err)
                    if emitted_any:
                        raise RuntimeError(f"stream interrupted on {nname}: {last_err}") from exc
                finally:
                    if resp is not None:
                        try:
                            resp.close()
                        except OSError:
                            pass
                    if conn is not None:
                        self.pool.discard(conn)
            if last_upstream_error is not None:
                raise last_upstream_error
            raise RuntimeError(f"all mesh candidates failed: {last_err}")
        finally:
            self.gate.release()

    def stream_completions_routed(
        self,
        *,
        nodes: list[dict[str, Any]],
        body: dict[str, Any],
        route: str = "auto",
        priority: str = "P1",
        client: str = "router",
        on_event: Callable[[dict[str, Any]], None] | None = None,
        saved_path: Path | None = None,
        timeout_s: float = 90.0,
        trusted_only: bool = True,
        max_stream_bytes: int = MAX_STREAM_BYTES,
        stream_deadline_s: float = STREAM_DEADLINE_S,
    ) -> dict[str, Any]:
        """Execute an OpenAI-compatible /v1/completions request with MO-08 and SV-03 support."""
        req_model = str(body.get("model") or "")
        prompt_text = _completions_prompt_text(body.get("prompt"))
        prompt_preview = prompt_text[:96]
        prefix_hash = compute_prefix_hash([{"role": "user", "content": prompt_text}]) if prompt_text else ""
        kloop_plan = self._evaluate_kloop_plan(prompt_text)
        trusted_nodes = [n for n in nodes if mesh.is_trusted_mesh_node(n)] if trusted_only else nodes
        prefix_nid = self.lookup_prefix_node(prefix_hash, req_model)
        candidates = self.select_candidates(
            trusted_nodes,
            requested_model=req_model,
            route=route,
            prefix_hash=prefix_hash,
        )
        if not candidates:
            raise RuntimeError("no healthy serving mesh nodes available")
        if not self.gate.acquire(priority=priority, timeout_s=min(timeout_s, 30.0)):
            raise RuntimeError("router concurrency queue timed out")
        want_stream = bool(body.get("stream", False))
        try:
            saved_by_id = {sp["id"]: sp for sp in mesh.load_saved_peers(saved_path)}
            last_err = ""
            disagg_ctx: dict[str, Any] | None = None
            disagg_plan = self._plan_disagg_pd(candidates, prompt_text, body)
            if disagg_plan is not None:
                p_cand = disagg_plan["prefill_node"]
                d_cand = disagg_plan["decode_node"]
                p_nid = str(p_cand.get("id") or p_cand.get("node_id") or "")
                d_nid = str(d_cand.get("id") or d_cand.get("node_id") or "")
                p_name = str(p_cand.get("name") or p_cand.get("host") or "")
                d_name = str(d_cand.get("name") or d_cand.get("host") or "")
                p_model = req_model if req_model and req_model != "auto" else (p_cand.get("active_model") or "local")
                p_call_id = self.hub.start_call(
                    route=route,
                    node_id=p_nid,
                    node_name=p_name,
                    model=p_model,
                    priority=priority,
                    client=client,
                    stream=False,
                    link_mode=str(p_cand.get("link_mode") or "unknown"),
                    prompt_preview=prompt_preview,
                )
                try:
                    s1 = self._execute_disagg_stage1_prefill(
                        endpoint="/v1/completions",
                        p_cand=p_cand,
                        d_cand=d_cand,
                        body=body,
                        model_use=p_model,
                        saved_by_id=saved_by_id,
                        kloop_plan=kloop_plan,
                        call_id=p_call_id,
                        timeout_s=timeout_s,
                    )
                    self.record_success(p_nid, prefix_hash=prefix_hash, model=p_model, prefix_hit=False)
                    self.hub.finish_call(
                        p_call_id,
                        status=200,
                        latency_ms=s1["prefill_ms"],
                        prompt_tokens=s1["prompt_tokens"],
                        cached_tokens=s1["cached_tokens"],
                        kloop_plan=kloop_plan,
                        disagg_pd={
                            "mode": "disaggregated",
                            "prefill_node": p_name,
                            "prefill_node_id": p_nid,
                            "decode_node": d_name,
                            "decode_node_id": d_nid,
                            "prefill_ms": s1["prefill_ms"],
                            "transfer_kv_dtype": disagg_plan["receipt"]["transfer_kv_dtype"],
                            "kv_transfer_bytes": disagg_plan["receipt"]["kv_transfer_bytes"],
                            "est_speedup": disagg_plan["receipt"]["speedup_vs_colocated"],
                            "slot_transfer": s1["slot_transfer"],
                        },
                    )
                    disagg_ctx = {
                        "prefill_node": p_name,
                        "prefill_node_id": p_nid,
                        "decode_node": d_name,
                        "decode_node_id": d_nid,
                        "prefill_ms": s1["prefill_ms"],
                        "prefill_prompt_tokens": s1["prompt_tokens"],
                        "prefill_cached_tokens": s1["cached_tokens"],
                        "slot_transfer": s1["slot_transfer"],
                        "receipt": disagg_plan["receipt"],
                    }
                    candidates = [d_cand] + [c for c in candidates if str(c.get("id") or c.get("node_id") or "") != d_nid]
                except (OSError, http.client.HTTPException, ValueError, RuntimeError) as exc:
                    last_err = _sanitize_text(exc, 120)
                    self.record_failure(p_nid, last_err)
                    self._inc_disagg_stat("fallbacks")
                    self.hub.finish_call(p_call_id, status=502, error=last_err, kloop_plan=kloop_plan)
                    candidates = [d_cand] + [
                        c for c in candidates
                        if str(c.get("id") or c.get("node_id") or "") not in (d_nid, p_nid)
                    ] + [p_cand]
            primary_name = str(candidates[0].get("name") or candidates[0].get("host") or "")
            for cur_idx, cand in enumerate(candidates):
                nid = str(cand.get("id") or "")
                nname = str(cand.get("name") or cand.get("host") or "")
                link_mode = str(cand.get("link_mode") or "unknown")
                model_use = req_model if req_model and req_model != "auto" else (cand.get("active_model") or "local")
                failover_tag = f"{primary_name}->{nname}" if cur_idx > 0 else ""
                is_disagg_stage2 = disagg_ctx is not None and cur_idx == 0 and (
                    str(cand.get("id") or cand.get("node_id") or "") == disagg_ctx["decode_node_id"]
                )
                call_id = self.hub.start_call(
                    route=route,
                    node_id=nid,
                    node_name=nname,
                    model=model_use,
                    priority=priority,
                    client=client,
                    stream=want_stream,
                    link_mode=link_mode,
                    failover=failover_tag,
                    prompt_preview=prompt_preview,
                )
                t0 = time.monotonic()
                stream_deadline = t0 + max(0.05, float(stream_deadline_s))
                byte_cap = max(1, int(max_stream_bytes))
                first_tok_ms: float | None = None
                text_parts: list[str] = []
                upstream_finish = ""
                stream_chunks = 0
                stream_bytes = 0
                prompt_toks = 0
                comp_toks = 0
                cached_toks = 0
                emitted_any = False
                conn: http.client.HTTPConnection | None = None
                resp: http.client.HTTPResponse | None = None
                pinned: dict[str, Any] | None = None
                from_pool = False
                try:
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
                    conn, from_pool = self.pool.acquire_ex(pinned, timeout_s=timeout_s)
                    out_body = {**body, "model": model_use, "stream": want_stream}
                    if is_disagg_stage2:
                        out_body["cache_prompt"] = True
                    raw_payload = json.dumps(out_body, ensure_ascii=True).encode("utf-8")
                    headers = {
                        "Content-Type": "application/json",
                        "Accept": "text/event-stream" if want_stream else "application/json",
                        "Content-Length": str(len(raw_payload)),
                        "Connection": "keep-alive",
                    }
                    if kloop_plan is not None:
                        headers["X-Sandrune-Kloop-Plan"] = _sanitize_text(kloop_plan.get("plan_name"), 32)
                    if is_disagg_stage2 and disagg_ctx is not None:
                        headers["X-Sandrune-Disagg-Stage"] = "decode"
                        headers["X-Sandrune-Prefill-Node"] = _sanitize_text(disagg_ctx["prefill_node"], 64)
                        headers["X-Sandrune-Prefill-Ms"] = f"{float(disagg_ctx['prefill_ms']):.2f}"
                    if pinned["pinned_ip"] != pinned["host"]:
                        headers["Host"] = pinned["host_header"]
                    if token:
                        headers["Authorization"] = f"Bearer {token}"
                    try:
                        conn.request("POST", "/v1/completions", body=raw_payload, headers=headers)
                        resp = conn.getresponse()
                    except (OSError, http.client.HTTPException):
                        if not from_pool:
                            raise
                        self.pool.discard(conn)
                        conn = mesh.open_connection_for_pinned(pinned, timeout_s=timeout_s)
                        from_pool = False
                        conn.request("POST", "/v1/completions", body=raw_payload, headers=headers)
                        resp = conn.getresponse()
                    if resp.status >= 500:
                        status_code = resp.status
                        resp.close()
                        resp = None
                        raise OSError(f"upstream HTTP {status_code}")
                    if resp.status >= 400:
                        err_txt = ""
                        has_body = bool(resp.chunked) or (resp.length is not None and resp.length > 0)
                        if has_body:
                            try:
                                if conn.sock is not None:
                                    conn.sock.settimeout(1.0)
                                err_txt = resp.read(4096).decode("utf-8", "replace")
                            except (OSError, http.client.HTTPException):
                                err_txt = ""
                        status_code = resp.status
                        resp.close()
                        resp = None
                        self.hub.finish_call(call_id, status=status_code, error=err_txt[:120], kloop_plan=kloop_plan)
                        raise RuntimeError(f"mesh peer {nname} returned HTTP {status_code}")
                    if want_stream:
                        while True:
                            rem = stream_deadline - time.monotonic()
                            if rem <= 0.0:
                                raise OSError("stream deadline exceeded")
                            if conn.sock is not None:
                                try:
                                    conn.sock.settimeout(min(float(timeout_s), max(0.05, rem)))
                                except OSError:
                                    pass
                            line = resp.readline(65536)
                            if not line:
                                break
                            stream_bytes += len(line)
                            if stream_bytes > byte_cap:
                                raise OSError("stream byte limit exceeded")
                            line_s = line.decode("utf-8", "replace").strip()
                            if not line_s.startswith("data:"):
                                continue
                            data_s = line_s[5:].strip()
                            if data_s == "[DONE]":
                                break
                            try:
                                ev = json.loads(data_s)
                            except ValueError:
                                continue
                            if not isinstance(ev, dict):
                                continue
                            usage = ev.get("usage")
                            if isinstance(usage, dict):
                                prompt_toks = int(usage.get("prompt_tokens") or prompt_toks)
                                comp_toks = int(usage.get("completion_tokens") or comp_toks)
                                pd = usage.get("prompt_tokens_details")
                                if isinstance(pd, dict):
                                    cached_toks = int(pd.get("cached_tokens") or cached_toks)
                            choices = ev.get("choices")
                            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                                ch0 = choices[0]
                                fr = ch0.get("finish_reason")
                                if isinstance(fr, str) and fr:
                                    upstream_finish = fr
                                piece = ch0.get("text")
                                if isinstance(piece, str) and piece:
                                    if first_tok_ms is None:
                                        first_tok_ms = (time.monotonic() - t0) * 1000.0
                                    text_parts.append(piece)
                                    stream_chunks += 1
                                    emitted_any = True
                                    if on_event is not None:
                                        try:
                                            on_event(ch0)
                                        except OSError as exc:
                                            raise _ClientDisconnected(str(exc)) from exc
                        mesh.drain_and_release_pooled_conn(self.pool, pinned, conn, resp, reusable=True)
                        conn = None
                        resp = None
                    else:
                        buf = bytearray()
                        while True:
                            rem = stream_deadline - time.monotonic()
                            if rem <= 0.0:
                                raise OSError("stream deadline exceeded")
                            chunk = resp.read(65536)
                            if not chunk:
                                break
                            buf.extend(chunk)
                            if len(buf) > byte_cap:
                                raise OSError("stream byte limit exceeded")
                        mesh.drain_and_release_pooled_conn(self.pool, pinned, conn, resp, reusable=True)
                        conn = None
                        resp = None
                        parsed = json.loads(bytes(buf).decode("utf-8"))
                        if isinstance(parsed, dict):
                            usage = parsed.get("usage")
                            if isinstance(usage, dict):
                                prompt_toks = int(usage.get("prompt_tokens") or 0)
                                comp_toks = int(usage.get("completion_tokens") or 0)
                                pd = usage.get("prompt_tokens_details")
                                if isinstance(pd, dict):
                                    cached_toks = int(pd.get("cached_tokens") or 0)
                            choices = parsed.get("choices")
                            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                                ch0 = choices[0]
                                if isinstance(ch0.get("text"), str):
                                    text_parts.append(ch0["text"])
                                if isinstance(ch0.get("finish_reason"), str):
                                    upstream_finish = ch0["finish_reason"]
                    lat_ms = (time.monotonic() - t0) * 1000.0
                    eff_toks = comp_toks if comp_toks > 0 else stream_chunks
                    tps = (eff_toks / max(0.001, (lat_ms - (first_tok_ms or 0.0)) / 1000.0)) if eff_toks > 0 else None
                    self.record_success(nid, prefix_hash=prefix_hash, model=model_use, prefix_hit=(prefix_nid == nid))
                    disagg_meta: dict[str, Any] | None = None
                    if is_disagg_stage2 and disagg_ctx is not None:
                        self._inc_disagg_stat("disaggregated")
                        disagg_meta = {
                            "mode": "disaggregated",
                            "prefill_node": disagg_ctx["prefill_node"],
                            "prefill_node_id": disagg_ctx["prefill_node_id"],
                            "decode_node": disagg_ctx["decode_node"],
                            "decode_node_id": disagg_ctx["decode_node_id"],
                            "prefill_ms": round(float(disagg_ctx["prefill_ms"]), 2),
                            "decode_ms": round(lat_ms, 2),
                            "transfer_kv_dtype": disagg_ctx["receipt"]["transfer_kv_dtype"],
                            "kv_transfer_bytes": disagg_ctx["receipt"]["kv_transfer_bytes"],
                            "est_speedup": disagg_ctx["receipt"]["speedup_vs_colocated"],
                            "slot_transfer": bool(disagg_ctx["slot_transfer"]),
                        }
                        if prompt_toks == 0:
                            prompt_toks = int(disagg_ctx.get("prefill_prompt_tokens") or 0)
                        if cached_toks == 0:
                            cached_toks = int(disagg_ctx.get("prefill_cached_tokens") or 0)
                    finished = self.hub.finish_call(
                        call_id,
                        status=200,
                        ttft_ms=first_tok_ms,
                        latency_ms=lat_ms,
                        tok_per_sec=tps,
                        prompt_tokens=prompt_toks,
                        completion_tokens=eff_toks,
                        cached_tokens=cached_toks,
                        kloop_plan=kloop_plan,
                        disagg_pd=disagg_meta,
                    )
                    result: dict[str, Any] = {
                        "ok": True,
                        "call_id": call_id,
                        "node_id": nid,
                        "node": nname,
                        "model": model_use,
                        "link_mode": link_mode,
                        "failover": failover_tag,
                        "text": "".join(text_parts),
                        "finish_reason": upstream_finish or "stop",
                        "usage": {
                            "prompt_tokens": prompt_toks,
                            "completion_tokens": comp_toks or eff_toks,
                            "cached_tokens": cached_toks,
                        },
                        "telemetry": finished,
                    }
                    if kloop_plan is not None:
                        result["kloop_plan"] = _sanitize_kloop_plan(kloop_plan)
                    if disagg_meta is not None:
                        result["disagg_pd"] = _sanitize_disagg_meta(disagg_meta)
                    return result
                except _ClientDisconnected:
                    lat_ms = (time.monotonic() - t0) * 1000.0
                    finished = self.hub.finish_call(
                        call_id,
                        status=499,
                        ttft_ms=first_tok_ms,
                        latency_ms=lat_ms,
                        prompt_tokens=prompt_toks,
                        completion_tokens=comp_toks or stream_chunks,
                        cached_tokens=cached_toks,
                        error="client_disconnected",
                        kloop_plan=kloop_plan,
                    )
                    return {
                        "ok": False,
                        "client_disconnected": True,
                        "call_id": call_id,
                        "node_id": nid,
                        "node": nname,
                        "model": model_use,
                        "link_mode": link_mode,
                        "failover": failover_tag,
                        "text": "",
                        "finish_reason": upstream_finish,
                        "usage": {
                            "prompt_tokens": prompt_toks,
                            "completion_tokens": comp_toks or stream_chunks,
                            "cached_tokens": cached_toks,
                        },
                        "telemetry": finished,
                    }
                except (OSError, http.client.HTTPException, ValueError) as exc:
                    last_err = _sanitize_text(exc, 120)
                    if is_disagg_stage2 and not emitted_any:
                        self._inc_disagg_stat("fallbacks")
                        disagg_ctx = None
                    self.record_failure(nid, last_err)
                    self.hub.finish_call(call_id, status=502, error=last_err, kloop_plan=kloop_plan)
                    if emitted_any:
                        raise RuntimeError(f"stream interrupted on {nname}: {last_err}") from exc
                finally:
                    if resp is not None:
                        try:
                            resp.close()
                        except OSError:
                            pass
                    if conn is not None:
                        self.pool.discard(conn)
            raise RuntimeError(f"all mesh candidates failed: {last_err}")
        finally:
            self.gate.release()

    def _post_peer_json(
        self,
        *,
        cand: dict[str, Any],
        endpoint: str,
        payload_obj: dict[str, Any],
        saved_by_id: dict[str, Any],
        timeout_s: float,
        extra_headers: dict[str, str] | None = None,
        max_bytes: int = MAX_STREAM_BYTES,
    ) -> tuple[int, bytes, dict[str, Any] | None]:
        """POST JSON to a pinned mesh peer via the keep-alive pool and return (status, raw_bytes, parsed_dict)."""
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
        raw_payload = json.dumps(payload_obj, ensure_ascii=True, allow_nan=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Content-Length": str(len(raw_payload)),
            "Connection": "keep-alive",
        }
        if extra_headers:
            for k, v in extra_headers.items():
                headers[_sanitize_text(k, 64)] = _sanitize_text(v, 160)
        if pinned["pinned_ip"] != pinned["host"]:
            headers["Host"] = pinned["host_header"]
        if token:
            headers["Authorization"] = f"Bearer {token}"
        conn: http.client.HTTPConnection | None = None
        resp: http.client.HTTPResponse | None = None
        from_pool = False
        try:
            conn, from_pool = self.pool.acquire_ex(pinned, timeout_s=timeout_s)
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
            status_code = resp.status
            if status_code >= 500:
                resp.close()
                resp = None
                raise OSError(f"upstream HTTP {status_code}")
            buf = bytearray()
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise OSError("response byte limit exceeded")
            mesh.drain_and_release_pooled_conn(
                self.pool,
                pinned,
                conn,
                resp,
                reusable=(200 <= status_code < 400),
            )
            conn = None
            resp = None
            raw_out = bytes(buf)
            parsed: dict[str, Any] | None = None
            try:
                obj = json.loads(raw_out.decode("utf-8"))
                if isinstance(obj, dict):
                    parsed = obj
            except (UnicodeDecodeError, ValueError):
                parsed = None
            return status_code, raw_out, parsed
        finally:
            if resp is not None:
                try:
                    resp.close()
                except OSError:
                    pass
            if conn is not None:
                self.pool.discard(conn)

    def shared_prefix_n_routed(
        self,
        *,
        endpoint: str,
        nodes: list[dict[str, Any]],
        body: dict[str, Any],
        n_branches: int,
        route: str = "auto",
        priority: str = "P1",
        client: str = "router",
        saved_path: Path | None = None,
        timeout_s: float = 90.0,
        trusted_only: bool = True,
    ) -> dict[str, Any]:
        """SV-07: warm shared prefix once (max_tokens=1, n=1), then fan out n parallel n=1 branches."""
        if endpoint not in ("/v1/chat/completions", "/v1/completions"):
            raise ValueError(f"unsupported endpoint for shared-prefix N: {endpoint}")
        if isinstance(n_branches, bool) or not isinstance(n_branches, int) or not (SHARED_PREFIX_N_MIN <= n_branches <= SHARED_PREFIX_N_MAX):
            raise ValueError(f"shared-prefix n must be in [{SHARED_PREFIX_N_MIN}, {SHARED_PREFIX_N_MAX}]")
        req_model = str(body.get("model") or "")
        messages = body.get("messages") if endpoint == "/v1/chat/completions" and isinstance(body.get("messages"), list) else None
        prompt_text = _messages_to_prompt_text(messages) if messages is not None else _completions_prompt_text(body.get("prompt"))
        prefix_hash = (
            compute_prefix_hash(messages)
            if messages is not None
            else (compute_prefix_hash([{"role": "user", "content": prompt_text}]) if prompt_text else "")
        )
        trusted_nodes = [n for n in nodes if mesh.is_trusted_mesh_node(n)] if trusted_only else nodes
        prefix_nid = self.lookup_prefix_node(prefix_hash, req_model)
        candidates = self.select_candidates(
            trusted_nodes,
            messages=messages,
            requested_model=req_model,
            route=route,
            prefix_hash=prefix_hash,
        )
        if not candidates:
            raise RuntimeError("no healthy serving mesh nodes available")
        if not self.gate.acquire(priority=priority, timeout_s=min(timeout_s, 30.0)):
            raise RuntimeError("router concurrency queue timed out")
        cand = candidates[0]
        nid = str(cand.get("id") or cand.get("node_id") or "")
        nname = str(cand.get("name") or cand.get("host") or "")
        link_mode = str(cand.get("link_mode") or "unknown")
        model_use = req_model if req_model and req_model != "auto" else str(cand.get("active_model") or "local")
        call_id = self.hub.start_call(
            route=route,
            node_id=nid,
            node_name=nname,
            model=model_use,
            priority=priority,
            client=client,
            stream=False,
            link_mode=link_mode,
            prompt_preview=prompt_text[:96],
        )
        t0 = time.monotonic()
        try:
            saved_by_id = {sp["id"]: sp for sp in mesh.load_saved_peers(saved_path)}
            # Stage 1: warm shared prefix once on the chosen peer.
            warm_body = {
                **body,
                "model": model_use,
                "n": 1,
                "max_tokens": 1,
                "stream": False,
                "cache_prompt": True,
            }
            w_status, _w_raw, w_parsed = self._post_peer_json(
                cand=cand,
                endpoint=endpoint,
                payload_obj=warm_body,
                saved_by_id=saved_by_id,
                timeout_s=timeout_s,
                extra_headers={"X-Sandrune-Shared-Prefix-Stage": "warm"},
            )
            if w_status >= 400 or w_parsed is None:
                raise RuntimeError(f"shared-prefix warm failed on {nname}: HTTP {w_status}")

            # Stage 2: fan out n parallel n=1 completions to the same warm peer.
            def _run_branch(idx: int) -> tuple[int, dict[str, Any]]:
                branch_body = {
                    **body,
                    "model": model_use,
                    "n": 1,
                    "stream": False,
                    "cache_prompt": True,
                }
                b_status, _b_raw, b_parsed = self._post_peer_json(
                    cand=cand,
                    endpoint=endpoint,
                    payload_obj=branch_body,
                    saved_by_id=saved_by_id,
                    timeout_s=timeout_s,
                    extra_headers={
                        "X-Sandrune-Shared-Prefix-Stage": "branch",
                        "X-Sandrune-Shared-Prefix-Index": str(idx),
                    },
                )
                if b_status >= 400 or b_parsed is None:
                    raise RuntimeError(f"shared-prefix branch {idx} failed on {nname}: HTTP {b_status}")
                choices = b_parsed.get("choices")
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    raise RuntimeError(f"shared-prefix branch {idx} returned empty choices")
                return idx, b_parsed

            branch_results: list[tuple[int, dict[str, Any]]] = []
            with ThreadPoolExecutor(max_workers=min(n_branches, SHARED_PREFIX_N_MAX)) as pool:
                futures = [pool.submit(_run_branch, i) for i in range(n_branches)]
                for fut in futures:
                    branch_results.append(fut.result())
            branch_results.sort(key=lambda item: item[0])

            merged_choices: list[dict[str, Any]] = []
            prompt_toks = 0
            comp_toks = 0
            cached_toks = 0
            for idx, parsed in branch_results:
                ch = dict(parsed["choices"][0])
                ch["index"] = idx
                merged_choices.append(ch)
                usage = parsed.get("usage")
                if isinstance(usage, dict):
                    pt = usage.get("prompt_tokens")
                    ct = usage.get("completion_tokens")
                    if isinstance(pt, int) and not isinstance(pt, bool) and pt > 0:
                        prompt_toks += pt
                    if isinstance(ct, int) and not isinstance(ct, bool) and ct > 0:
                        comp_toks += ct
                    pd = usage.get("prompt_tokens_details")
                    if isinstance(pd, dict):
                        kt = pd.get("cached_tokens")
                        if isinstance(kt, int) and not isinstance(kt, bool) and kt > 0:
                            cached_toks += kt

            lat_ms = (time.monotonic() - t0) * 1000.0
            tps = (comp_toks / max(0.001, lat_ms / 1000.0)) if comp_toks > 0 else None
            self.record_success(nid, prefix_hash=prefix_hash, model=model_use, prefix_hit=(prefix_nid == nid))
            with self._lock:
                self._shared_prefix_n_stats["calls"] += 1
                self._shared_prefix_n_stats["branches"] += n_branches
            self.hub.finish_call(
                call_id,
                status=200,
                latency_ms=lat_ms,
                tok_per_sec=tps,
                prompt_tokens=prompt_toks,
                completion_tokens=comp_toks,
                cached_tokens=cached_toks,
            )
            merged_usage: dict[str, Any] = {
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_toks + comp_toks,
            }
            if cached_toks > 0:
                merged_usage["prompt_tokens_details"] = {"cached_tokens": cached_toks}
            obj_kind = "chat.completion" if endpoint == "/v1/chat/completions" else "text_completion"
            return {
                "ok": True,
                "call_id": call_id,
                "node_id": nid,
                "node": nname,
                "model": model_use,
                "link_mode": link_mode,
                "n_branches": n_branches,
                "response": {
                    "id": call_id,
                    "object": obj_kind,
                    "model": model_use,
                    "choices": merged_choices,
                    "usage": merged_usage,
                },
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

    def embeddings_routed(
        self,
        *,
        nodes: list[dict[str, Any]],
        body: dict[str, Any],
        route: str = "auto",
        priority: str = "P1",
        client: str = "router",
        saved_path: Path | None = None,
        timeout_s: float = 90.0,
        trusted_only: bool = True,
    ) -> dict[str, Any]:
        """Forward a non-streaming /v1/embeddings request across ranked mesh candidates."""
        req_model = str(body.get("model") or "")
        trusted_nodes = [n for n in nodes if mesh.is_trusted_mesh_node(n)] if trusted_only else nodes
        candidates = self.select_candidates(
            trusted_nodes,
            requested_model=req_model,
            route=route,
            exclude_utility=False,
        )
        if not candidates:
            raise RuntimeError("no healthy serving mesh nodes available")
        if not self.gate.acquire(priority=priority, timeout_s=min(timeout_s, 30.0)):
            raise RuntimeError("router concurrency queue timed out")
        try:
            saved_by_id = {sp["id"]: sp for sp in mesh.load_saved_peers(saved_path)}
            last_err = ""
            primary_name = str(candidates[0].get("name") or candidates[0].get("host") or "")
            for idx, cand in enumerate(candidates):
                nid = str(cand.get("id") or cand.get("node_id") or "")
                nname = str(cand.get("name") or cand.get("host") or "")
                link_mode = str(cand.get("link_mode") or "unknown")
                model_use = req_model if req_model and req_model != "auto" else str(cand.get("active_model") or "local")
                failover_tag = f"{primary_name}->{nname}" if idx > 0 else ""
                call_id = self.hub.start_call(
                    route=route,
                    node_id=nid,
                    node_name=nname,
                    model=model_use,
                    priority=priority,
                    client=client,
                    stream=False,
                    link_mode=link_mode,
                    failover=failover_tag,
                )
                t0 = time.monotonic()
                try:
                    out_body = {**body, "model": model_use}
                    status_code, raw_out, parsed = self._post_peer_json(
                        cand=cand,
                        endpoint="/v1/embeddings",
                        payload_obj=out_body,
                        saved_by_id=saved_by_id,
                        timeout_s=timeout_s,
                    )
                    if status_code >= 400:
                        self.hub.finish_call(call_id, status=status_code, error=f"HTTP {status_code}")
                        raise RuntimeError(f"mesh peer {nname} returned HTTP {status_code}")
                    lat_ms = (time.monotonic() - t0) * 1000.0
                    prompt_toks = 0
                    if isinstance(parsed, dict) and isinstance(parsed.get("usage"), dict):
                        pt = parsed["usage"].get("prompt_tokens")
                        if isinstance(pt, int) and not isinstance(pt, bool) and pt > 0:
                            prompt_toks = pt
                    self.record_success(nid, model=model_use)
                    self.hub.finish_call(
                        call_id,
                        status=200,
                        latency_ms=lat_ms,
                        prompt_tokens=prompt_toks,
                    )
                    return {
                        "ok": True,
                        "call_id": call_id,
                        "node_id": nid,
                        "node": nname,
                        "model": model_use,
                        "link_mode": link_mode,
                        "failover": failover_tag,
                        "body": raw_out,
                    }
                except (OSError, http.client.HTTPException, ValueError) as exc:
                    last_err = _sanitize_text(exc, 120)
                    self.record_failure(nid, last_err)
                    self.hub.finish_call(call_id, status=502, error=last_err)
            raise RuntimeError(f"all mesh candidates failed: {last_err}")
        finally:
            self.gate.release()

    def systemone_routed(
        self,
        *,
        nodes: list[dict[str, Any]],
        body: dict[str, Any],
        route: str = "auto",
        priority: str = "P1",
        client: str = "router",
        saved_path: Path | None = None,
        timeout_s: float = 30.0,
        trusted_only: bool = True,
    ) -> dict[str, Any]:
        """Forward a non-streaming zero-token /v1/systemone request to decision/d1 mesh peers."""
        ok_body, err_msg = _validate_systemone_body(body)
        if not ok_body:
            raise ValueError(err_msg)
        req_model = str(body.get("model") or "")
        req_m_low = req_model.strip().lower()
        explicit_model = bool(req_m_low and req_m_low not in ("auto", "local", "default"))
        trusted_nodes = [n for n in nodes if mesh.is_trusted_mesh_node(n)] if trusted_only else nodes
        base_candidates = self.select_candidates(
            trusted_nodes,
            requested_model=req_model,
            route=route,
            exclude_utility=False,
        )
        d1_cands = [n for n in base_candidates if _is_systemone_candidate(n)]
        other_cands = [n for n in base_candidates if not _is_systemone_candidate(n)]
        candidates = (d1_cands + other_cands) if explicit_model else d1_cands
        if not candidates:
            raise RuntimeError("no healthy decision/systemone mesh nodes available")
        if not self.gate.acquire(priority=priority, timeout_s=min(timeout_s, 15.0)):
            raise RuntimeError("router concurrency queue timed out")
        try:
            saved_by_id = {sp["id"]: sp for sp in mesh.load_saved_peers(saved_path)}
            last_err = ""
            primary_name = str(candidates[0].get("name") or candidates[0].get("host") or "")
            for idx, cand in enumerate(candidates):
                nid = str(cand.get("id") or cand.get("node_id") or "")
                nname = str(cand.get("name") or cand.get("host") or "")
                link_mode = str(cand.get("link_mode") or "unknown")
                model_use = req_model if explicit_model else str(cand.get("active_model") or "d1")
                failover_tag = f"{primary_name}->{nname}" if idx > 0 else ""
                call_id = self.hub.start_call(
                    route=route,
                    node_id=nid,
                    node_name=nname,
                    model=model_use,
                    priority=priority,
                    client=client,
                    stream=False,
                    link_mode=link_mode,
                    failover=failover_tag,
                )
                t0 = time.monotonic()
                try:
                    out_body = dict(body)
                    out_body["model"] = model_use
                    status_code, raw_out, parsed = self._post_peer_json(
                        cand=cand,
                        endpoint="/v1/systemone",
                        payload_obj=out_body,
                        saved_by_id=saved_by_id,
                        timeout_s=timeout_s,
                    )
                    if status_code in (404, 405, 501):
                        last_err = f"mesh peer {nname} does not support /v1/systemone (HTTP {status_code})"
                        self.hub.finish_call(call_id, status=status_code, error=f"HTTP {status_code}")
                        continue
                    if status_code in (400, 413, 422):
                        self.hub.finish_call(call_id, status=status_code, error=f"HTTP {status_code}")
                        raise _UpstreamProxyStatusError(
                            status_code,
                            raw_out,
                            content_type="application/json",
                            node=nname,
                            call_id=call_id,
                            link_mode=link_mode,
                            failover=failover_tag,
                        )
                    if status_code >= 400:
                        last_err = f"mesh peer {nname} returned HTTP {status_code}"
                        self.record_failure(nid, last_err)
                        self.hub.finish_call(call_id, status=status_code, error=f"HTTP {status_code}")
                        continue
                    if not isinstance(parsed, dict):
                        raise ValueError(f"mesh peer {nname} returned non-object JSON for /v1/systemone")
                    usage = parsed.get("usage")
                    input_toks = 0
                    if isinstance(usage, dict):
                        if "output_tokens" in usage:
                            ot = usage["output_tokens"]
                            if type(ot) is not int or ot != 0:
                                raise ValueError(f"mesh peer {nname} returned non-zero output_tokens={ot!r}")
                        it = usage.get("input_tokens")
                        if type(it) is int and it > 0:
                            input_toks = it
                    lat_ms = (time.monotonic() - t0) * 1000.0
                    self.record_success(nid, model=model_use)
                    self.hub.finish_call(
                        call_id,
                        status=200,
                        latency_ms=lat_ms,
                        prompt_tokens=input_toks,
                    )
                    return {
                        "ok": True,
                        "call_id": call_id,
                        "node_id": nid,
                        "node": nname,
                        "model": model_use,
                        "link_mode": link_mode,
                        "failover": failover_tag,
                        "body": raw_out,
                    }
                except _UpstreamProxyStatusError:
                    raise
                except (OSError, http.client.HTTPException, ValueError) as exc:
                    last_err = _sanitize_text(exc, 120)
                    self.record_failure(nid, last_err)
                    self.hub.finish_call(call_id, status=502, error=last_err)
            raise RuntimeError(f"all decision/systemone candidates failed: {last_err}")
        finally:
            self.gate.release()

    def _post_peer_raw(
        self,
        *,
        cand: dict[str, Any],
        endpoint: str,
        payload_obj: dict[str, Any],
        saved_by_id: dict[str, Any],
        timeout_s: float,
        accept: str = "*/*",
        extra_headers: dict[str, str] | None = None,
        max_bytes: int = MAX_STREAM_BYTES,
        on_stream_start: Callable[[int, str], None] | None = None,
        on_stream_chunk: Callable[[bytes], None] | None = None,
    ) -> tuple[int, str, bytes]:
        """POST JSON to a pinned mesh peer preserving exact status, Content-Type, and optional streaming."""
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
        raw_payload = json.dumps(payload_obj, ensure_ascii=True, allow_nan=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": accept,
            "Content-Length": str(len(raw_payload)),
            "Connection": "keep-alive",
        }
        if extra_headers:
            for k, v in extra_headers.items():
                headers[_sanitize_text(k, 64)] = _sanitize_text(v, 160)
        if pinned["pinned_ip"] != pinned["host"]:
            headers["Host"] = pinned["host_header"]
        if token:
            headers["Authorization"] = f"Bearer {token}"
        conn: http.client.HTTPConnection | None = None
        resp: http.client.HTTPResponse | None = None
        from_pool = False
        try:
            conn, from_pool = self.pool.acquire_ex(pinned, timeout_s=timeout_s)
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
            status_code = resp.status
            ctype = _sanitize_text(resp.getheader("Content-Type") or "application/octet-stream", 120)
            if status_code >= 500:
                resp.close()
                resp = None
                raise OSError(f"upstream HTTP {status_code}")
            if on_stream_chunk is not None and 200 <= status_code < 300:
                if on_stream_start is not None:
                    on_stream_start(status_code, ctype)
                total = 0
                while True:
                    chunk = resp.read(4096)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise OSError("stream byte limit exceeded")
                    on_stream_chunk(chunk)
                mesh.drain_and_release_pooled_conn(self.pool, pinned, conn, resp, reusable=True)
                conn = None
                resp = None
                return status_code, ctype, b""
            buf = bytearray()
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise OSError("response byte limit exceeded")
            mesh.drain_and_release_pooled_conn(
                self.pool,
                pinned,
                conn,
                resp,
                reusable=(200 <= status_code < 400),
            )
            conn = None
            resp = None
            return status_code, ctype, bytes(buf)
        finally:
            if resp is not None:
                try:
                    resp.close()
                except OSError:
                    pass
            if conn is not None:
                self.pool.discard(conn)

    def proxy_json_routed(
        self,
        *,
        endpoint: str,
        nodes: list[dict[str, Any]],
        body: dict[str, Any],
        route: str = "auto",
        priority: str = "P1",
        client: str = "router",
        saved_path: Path | None = None,
        timeout_s: float = 120.0,
        trusted_only: bool = True,
        inject_model: bool = True,
        on_stream_start: Callable[[int, str, dict[str, str]], None] | None = None,
        on_stream_chunk: Callable[[bytes], None] | None = None,
    ) -> dict[str, Any]:
        """Forward a JSON/SSE/audio endpoint across ranked serving mesh nodes, preserving status & Content-Type."""
        req_model = str(body.get("model") or "")
        trusted_nodes = [n for n in nodes if mesh.is_trusted_mesh_node(n)] if trusted_only else nodes
        candidates = self.select_candidates(
            trusted_nodes,
            requested_model=req_model,
            route=route,
            exclude_utility=False,
        )
        if not candidates:
            raise RuntimeError("no healthy serving mesh nodes available")
        if not self.gate.acquire(priority=priority, timeout_s=min(timeout_s, 30.0)):
            raise RuntimeError("router concurrency queue timed out")
        try:
            saved_by_id = {sp["id"]: sp for sp in mesh.load_saved_peers(saved_path)}
            last_err = ""
            primary_name = str(candidates[0].get("name") or candidates[0].get("host") or "")
            for idx, cand in enumerate(candidates):
                nid = str(cand.get("id") or cand.get("node_id") or "")
                nname = str(cand.get("name") or cand.get("host") or "")
                link_mode = str(cand.get("link_mode") or "unknown")
                model_use = req_model if req_model and req_model != "auto" else str(cand.get("active_model") or "local")
                failover_tag = f"{primary_name}->{nname}" if idx > 0 else ""
                call_id = self.hub.start_call(
                    route=route,
                    node_id=nid,
                    node_name=nname,
                    model=model_use,
                    priority=priority,
                    client=client,
                    stream=(on_stream_chunk is not None),
                    link_mode=link_mode,
                    failover=failover_tag,
                )
                t0 = time.monotonic()
                meta = {"node": nname, "call_id": call_id, "link_mode": link_mode, "failover": failover_tag}
                try:
                    out_body = {**body, "model": model_use} if inject_model else dict(body)
                    status_code, ctype, raw_out = self._post_peer_raw(
                        cand=cand,
                        endpoint=endpoint,
                        payload_obj=out_body,
                        saved_by_id=saved_by_id,
                        timeout_s=timeout_s,
                        accept="text/event-stream, application/json, */*" if on_stream_chunk is not None else "*/*",
                        on_stream_start=(lambda sc, ct: on_stream_start(sc, ct, meta)) if on_stream_start else None,
                        on_stream_chunk=on_stream_chunk,
                    )
                    if status_code >= 400:
                        self.hub.finish_call(call_id, status=status_code, error=f"HTTP {status_code}")
                        raise _UpstreamProxyStatusError(
                            status_code,
                            raw_out,
                            content_type=ctype,
                            node=nname,
                            call_id=call_id,
                            link_mode=link_mode,
                            failover=failover_tag,
                        )
                    lat_ms = (time.monotonic() - t0) * 1000.0
                    self.record_success(nid, model=model_use)
                    self.hub.finish_call(call_id, status=status_code, latency_ms=lat_ms)
                    return {
                        "ok": True,
                        "call_id": call_id,
                        "node_id": nid,
                        "node": nname,
                        "model": model_use,
                        "link_mode": link_mode,
                        "failover": failover_tag,
                        "content_type": ctype,
                        "body": raw_out,
                        "streaming": on_stream_chunk is not None,
                    }
                except _UpstreamProxyStatusError:
                    raise
                except (OSError, http.client.HTTPException, ValueError) as exc:
                    last_err = _sanitize_text(exc, 120)
                    self.record_failure(nid, last_err)
                    self.hub.finish_call(call_id, status=502, error=last_err)
            raise RuntimeError(f"all mesh candidates failed: {last_err}")
        finally:
            self.gate.release()

    def close(self) -> None:
        self.pool.close_all()


AUTO_ROUTE_ALIASES = frozenset({"auto", "sandrunes-auto"})
DEFAULT_SINGLE_SLOT_MODELS: frozenset[str] = frozenset()
_UTILITY_MODEL_TOKENS = ("d1-", "reranker", "compaction")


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
            for it in c:
                if isinstance(it, dict) and isinstance(it.get("text"), str):
                    parts.append(it["text"])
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
            for item in raw:
                val = str(item).strip().lower()
                if val:
                    aliases.add(val)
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
                        can_reuse = all(
                            now < self._s1_dead_until.get(str(endpoints[idx]["url"]), 0.0)
                            for idx in range(min(crank, len(endpoints)))
                        )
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
                    "criteria": {
                        "routine_s1": "Simple lookup, short formatting, direct single-step answer",
                        "deep_s2": "Multi-step debugging, architecture, careful verification",
                    },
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
            is_last = idx == len(endpoints) - 1
            now = time.monotonic()
            if not is_last:
                with self._s1_dead_lock:
                    if now < self._s1_dead_until.get(ep_url, 0.0):
                        continue
            try:
                if ep_timeout <= 0.5:
                    parsed = urllib.parse.urlparse(ep_url)
                    if parsed.hostname:
                        sock = socket.create_connection(
                            (parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)),
                            timeout=ep_timeout,
                        )
                        sock.close()
                req = urllib.request.Request(
                    ep_url,
                    data=payload_bytes,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=max(ep_timeout, 0.5)) as resp:
                    obj = json.loads(resp.read().decode("utf-8"))
                ans = obj.get("answers") or obj.get("decisions") or {}
                cand_jc = ans.get("job_class")
                cand_cx = ans.get("complexity")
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
                stale_keys = [
                    k for k, (_, _, csrc) in self._s1_cache.items()
                    if rank_by_src.get(csrc, len(endpoints)) > chosen_rank
                ]
                for k in stale_keys:
                    self._s1_cache.pop(k, None)
            self._s1_cache[key] = (jc, cx or "routine_s1", src)
            while len(self._s1_cache) > 256:
                self._s1_cache.popitem(last=False)
        return jc, cx or "routine_s1", (time.monotonic() - t0) * 1000.0, src

    def _burst_model_healthy(self, model_id: str, policy: dict[str, Any]) -> bool:
        import urllib.error  # noqa: PLC0415
        import urllib.request  # noqa: PLC0415

        burst_map = policy.get("burst_health_urls")
        if not isinstance(burst_map, dict):
            return True
        urls = burst_map.get(model_id)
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
            rtag = str(n.get("role_tag") or n.get("utility_role") or "").strip().lower()
            if rtag in ("utility", "systemone", "reranker", "compaction"):
                continue
            node_label = str(n.get("name") or n.get("host") or n.get("id") or "unknown")
            for mid in n.get("models") or []:
                m_str = str(mid).strip()
                if not m_str or _is_utility_model_id(m_str):
                    continue
                if m_str not in live_models:
                    live_models.append(m_str)
                    host_by_model[m_str] = node_label
            am = n.get("active_model")
            if am:
                m_str = str(am).strip()
                if m_str and not _is_utility_model_id(m_str) and m_str not in live_models:
                    live_models.append(m_str)
                    host_by_model[m_str] = node_label
        filtered = [m for m in live_models if self._burst_model_healthy(m, policy)]
        return filtered, {m: host_by_model[m] for m in filtered if m in host_by_model}

    def select_model(self, job_class: str, live_models: Sequence[str], policy: dict[str, Any]) -> str | None:
        clean_live = [m for m in live_models if not _is_utility_model_id(m)]
        routes = policy.get("routes") or {}
        cands = list(routes.get(job_class) or routes.get("fast_interactive") or [])
        for mid in cands:
            if mid in clean_live and not _is_utility_model_id(mid):
                return str(mid)
        return clean_live[0] if clean_live else None

    def normalize_chat_body(
        self,
        model_id: str,
        path: str,
        body_obj: dict[str, Any],
        policy: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        pol = policy if policy is not None else self.load_policy()
        req_sys = {
            str(x).strip()
            for x in (pol.get("require_system_turn_models") or [])
            if str(x).strip()
        }
        if path in ("/v1/chat/completions", "/api/chat") and model_id in req_sys:
            msgs = body_obj.get("messages")
            if isinstance(msgs, list) and msgs and not any(isinstance(m, dict) and m.get("role") == "system" for m in msgs):
                updated = dict(body_obj)
                updated["messages"] = [{"role": "system", "content": "You are a concise, accurate assistant."}] + list(msgs)
                return updated, True
        return body_obj, False

    def prepare_request(
        self,
        path: str,
        body_obj: dict[str, Any],
        nodes: Sequence[dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, str], str]:
        policy = self.load_policy()
        req_model = str(body_obj.get("model") or "").strip()
        extra_hdrs: dict[str, str] = {}
        out_body = body_obj
        if req_model.lower() in self.auto_route_aliases(policy) or (not req_model and path in ("/v1/chat/completions", "/v1/messages", "/api/chat")):
            text = _extract_prompt_text_for_policy(body_obj)
            jc, cx, s1_ms, src = self.classify(text, policy)
            live_models, host_by_model = self.eligible_models_and_hosts(nodes, policy)
            chosen = self.select_model(jc, live_models, policy)
            if chosen:
                out_body = dict(body_obj)
                out_body["model"] = chosen
                req_model = chosen
                extra_hdrs["X-Sandrune-Routed-Model"] = _sanitize_text(chosen, 64)
                extra_hdrs["X-Sandrune-Routed-Host"] = _sanitize_text(host_by_model.get(chosen, "unknown"), 64)
                extra_hdrs["X-Sandrune-Task-Class"] = _sanitize_text(jc, 48)
                extra_hdrs["X-Sandrune-Complexity"] = _sanitize_text(cx, 32)
                extra_hdrs["X-Sandrune-SystemOne-Ms"] = f"{s1_ms:.1f}"
                extra_hdrs["X-Sandrune-Router-Source"] = _sanitize_text(src, 48)
        out_body, normalized = self.normalize_chat_body(req_model, path, out_body, policy=policy)
        if normalized:
            extra_hdrs["X-Sandrune-System-Normalized"] = "1"
        return out_body, extra_hdrs, req_model

    def explain(self, body_obj: dict[str, Any], nodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
        policy = self.load_policy()
        text = _extract_prompt_text_for_policy(body_obj)
        jc, cx, s1_ms, src = self.classify(text, policy)
        live_models, host_by_model = self.eligible_models_and_hosts(nodes, policy)
        chosen = self.select_model(jc, live_models, policy)
        routes = policy.get("routes") or {}
        policy_cands = [str(m) for m in (routes.get(jc) or routes.get("fast_interactive") or [])]
        return {
            "job_class": jc,
            "complexity": cx,
            "routed_model": chosen,
            "routed_host": host_by_model.get(chosen) if chosen else None,
            "router_source": src,
            "systemone_ms": round(s1_ms, 2),
            "candidates": policy_cands,
            "eligible_live_models": live_models,
        }

    def acquire_slot(self, model_id: str) -> threading.Semaphore | None:
        if model_id not in self.single_slot_models():
            return None
        with self._sem_lock:
            sem = self._sems.get(model_id)
            if sem is None:
                sem = threading.Semaphore(1)
                self._sems[model_id] = sem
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
            return {
                m: {
                    "active": int(self._slot_active.get(m, 0)),
                    "waiting": int(self._slot_waiting.get(m, 0)),
                }
                for m in models
            }


class SandruneRouterHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        router: MeshRouter,
        *,
        auth_token: str | None = None,
        tailnet_only: bool = False,
        routing_policy_path: str | Path | None = None,
    ) -> None:
        self.address_family = socket.AF_INET6 if ":" in str(server_address[0]) else socket.AF_INET
        self.router = router
        self.auth_token = auth_token
        self.tailnet_only = bool(tailnet_only)
        self.policy_router: PolicyAutoRouter | None = (
            PolicyAutoRouter(routing_policy_path) if routing_policy_path else None
        )
        self.auth_throttle = mesh.AuthFailureThrottle()
        self.tailnet_dns_name: str | None = mesh.detect_self_tailnet_dns() if self.tailnet_only else None
        self._dns_lock = threading.Lock()
        self._dns_probe_at = 0.0
        self._topology_lock = threading.Lock()
        self._topology_cache: dict[str, Any] | None = None
        self._topology_cache_at = 0.0
        self._topology_last_good: dict[str, Any] | None = None
        self._topology_last_good_at = 0.0
        self._shutdown_event = threading.Event()
        super().__init__(server_address, _RouterRequestHandler)

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)):
            return
        super().handle_error(request, client_address)

    def get_topology(self, refresh: bool = False) -> dict[str, Any]:
        """Return a short-lived cached mesh topology (5s) to de-storm discovery.

        The default 0.8s per-peer probe window can transiently mark a live
        tailnet peer offline, so a fresh discovery that finds zero serving
        online nodes while a recent snapshot still had healthy peers is
        retried once and, if it still comes back empty, the last known-good
        snapshot is served for up to LAST_GOOD_TOPO_TTL_S instead of failing
        live inference with a spurious 503. The fallback stays bounded: past
        the TTL (or after any control-plane invalidation) the honest empty
        topology is returned again.
        """
        now = time.monotonic()
        with self._topology_lock:
            if (
                not refresh
                and self._topology_cache is not None
                and (now - self._topology_cache_at) < TOPOLOGY_CACHE_TTL_S
            ):
                return self._topology_cache
            last_good = self._topology_last_good
            last_good_at = self._topology_last_good_at
        topo = mesh.discover_mesh_topology()
        if (
            not _topology_has_serving(topo)
            and last_good is not None
            and (time.monotonic() - last_good_at) <= LAST_GOOD_TOPO_TTL_S
        ):
            # Probable transient probe flap on a live peer: retry discovery
            # once before trusting the empty result.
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
            # A control-plane change (drain/override/circuit clear) must not be
            # masked by a stale last-known-good snapshot.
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

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, obj: dict[str, Any], extra: dict[str, str] | None = None) -> None:
        body = json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra:
            for k, v in extra.items():
                self.send_header(_sanitize_text(k, 64), _sanitize_text(v, 160))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(
        self,
        code: int,
        body: bytes,
        *,
        content_type: str = "application/json; charset=utf-8",
        extra: dict[str, str] | None = None,
    ) -> None:
        self.send_response(code)
        self.send_header("Content-Type", _sanitize_text(content_type, 160) or "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra:
            for k, v in extra.items():
                self.send_header(_sanitize_text(k, 64), _sanitize_text(v, 160))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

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
            if req_path == "/v1/audio/transcriptions":
                if ctype != "multipart/form-data":
                    return 415, "unsupported_media_type"
            elif ctype != "application/json":
                return 415, "unsupported_media_type"
        return None

    def _cascade_headers(self) -> tuple[bool, float | None]:
        """Parse X-Mesh-Escalate / X-Mesh-Confidence (SV-09); fail closed on malformed values."""
        raw_escalate = (self.headers.get("X-Mesh-Escalate") or "").strip().lower()
        if raw_escalate not in ("", "0", "1", "true", "false", "yes", "no"):
            raise ValueError("X-Mesh-Escalate must be a boolean flag")
        escalate = raw_escalate in ("1", "true", "yes")
        raw_conf = (self.headers.get("X-Mesh-Confidence") or "").strip()
        confidence: float | None = None
        if raw_conf:
            try:
                confidence = float(raw_conf)
            except ValueError as exc:
                raise ValueError("X-Mesh-Confidence must be a number in [0, 1]") from exc
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError("X-Mesh-Confidence must be a number in [0, 1]")
        return escalate, confidence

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
        if path == "/api/sessions":
            try:
                import session_store as _ss  # noqa: PLC0415
                self._send_json(200, {"sessions": _ss.list_sessions()})
            except ImportError:
                self._send_json(503, {"error": "session_store_unavailable"})
            return
        if path.startswith("/api/sessions/"):
            try:
                from urllib.parse import parse_qs as _parse_qs, urlsplit as _urlsplit
                import session_store as _ss  # noqa: PLC0415
                sid_raw = path[len("/api/sessions/"):].strip("/")
                qs = _parse_qs(_urlsplit(self.path).query)
                raw_after = (qs.get("after_seq") or ["0"])[0].strip()
                if not raw_after.isdigit():
                    self._send_json(400, {"error": "invalid_after_seq"})
                    return
                self._send_json(200, _ss.read_session_events(sid_raw, after_seq=int(raw_after)))
            except ValueError as exc:
                self._send_json(400, {"error": "invalid_session", "detail": str(exc)})
            except ImportError:
                self._send_json(503, {"error": "session_store_unavailable"})
            return
        if path in ("/v1/mesh/topology", "/v1/sandrune/topology"):
            topo = dict(srv.get_topology())
            nodes_list = list(topo.get("nodes") or [])
            models: list[str] = []
            for n in nodes_list:
                if n.get("role") == "serving" and n.get("online"):
                    for m in n.get("models") or []:
                        if m not in models:
                            models.append(m)
                    am = n.get("active_model")
                    if am and am not in models:
                        models.append(am)
            topo["models"] = models
            topo["prefix_cache"] = srv.router.prefix_cache_state()
            topo["control"] = srv.router.control_state()
            topo["kpi"] = srv.router.hub.kpi_summary()
            topo["kloop_adaptive"] = srv.router.kloop_stats()
            topo["disagg_pd"] = srv.router.disagg_stats()
            rc_stats = srv.router.result_cache_stats()
            spn_stats = srv.router.shared_prefix_n_stats()
            topo["result_cache"] = rc_stats
            topo["result_cache_hits"] = rc_stats["hits"]
            topo["result_cache_misses"] = rc_stats["misses"]
            topo["shared_prefix_n"] = spn_stats
            topo["shared_prefix_n_calls"] = spn_stats["calls"]
            topo["shared_prefix_n_branches"] = spn_stats["branches"]
            self._send_json(200, topo)
            return
        if path == "/v1/sandrune/discover":
            try:
                from urllib.parse import parse_qs as _parse_qs, urlsplit as _urlsplit
                import hub_cli as _hub_cli
                qs = _parse_qs(_urlsplit(self.path).query)
                src_param = (qs.get("source") or ["all"])[0]
                san_param = (qs.get("sanitized") or ["1"])[0]
                inv = _hub_cli.discover_local_ggufs(
                    source=src_param,
                    sanitized=san_param not in ("0", "false", "no"),
                )
                self._send_json(200, inv)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": f"discovery failed: {exc}"})
            return
        if path == "/v1/sandrune/optimize/status":
            try:
                import self_optimize as _self_opt
                self._send_json(200, _self_opt.get_optimize_status())
            except Exception as exc:
                self._send_json(500, {"error": f"optimize status failed: {exc}"})
            return
        if path == "/v1/sandrune/constrained-plan":
            try:
                from urllib.parse import parse_qs as _parse_qs, urlsplit as _urlsplit
                import autoconfig_serve as _acfg
                import constrained_proof as _cp
                qs = _parse_qs(_urlsplit(self.path).query)
                hw = _acfg.probe_host_profile()
                ram_q = float((qs.get("ram_gib") or [str(hw.total_ram_gib)])[0])
                ctx_q = int((qs.get("ctx") or ["8192"])[0])
                kv_q = str((qs.get("kv_type") or ["q8_0"])[0])
                mat = _cp.recommend_constrained_matrix(
                    ram_gib=ram_q,
                    is_uma=bool(hw.is_uma),
                    n_ctx=ctx_q,
                    kv_type=kv_q,
                    hardware_label=hw.label,
                )
                self._send_json(200, mat)
            except ValueError as exc:
                self._send_json(400, {"error": _sanitize_text(exc, 160)})
            except Exception as exc:
                self._send_json(500, {"error": _sanitize_text(exc, 160)})
            return
        if path == "/v1/sandrune/fleet/plan":
            try:
                from urllib.parse import parse_qs as _parse_qs, urlsplit as _urlsplit
                import fleet_orchestrator as _fo
                qs = _parse_qs(_urlsplit(self.path).query)
                mode_q = str((qs.get("mode") or ["auto"])[0])
                w_q = float((qs.get("weights_gib") or ["8.0"])[0])
                topo_nodes = list((srv.get_topology() or {}).get("nodes") or [])
                if not topo_nodes:
                    topo_nodes, _demo_model = _fo._default_demo_cluster()
                plan = _fo.plan_fleet_execution(topo_nodes, {"weights_gib": w_q}, requested_mode=mode_q)
                self._send_json(200, plan)
            except ValueError as exc:
                self._send_json(400, {"error": _sanitize_text(exc, 160)})
            except Exception as exc:
                self._send_json(500, {"error": _sanitize_text(exc, 160)})
            return
        if path == "/v1/mesh/calls":
            snap = srv.router.hub.snapshot_payload()
            snap["control"] = srv.router.control_state()
            self._send_json(200, snap)
            return
        if path in ("/v1/mesh/status", "/v1/sandrune/status", "/status"):
            topo = dict(srv.get_topology())
            nodes: list[dict[str, Any]] = list(topo.get("nodes") or [])
            serving_online = any(
                n.get("role") == "serving" and n.get("online") for n in nodes
            )
            default_model: str | None = None
            for n in nodes:
                if n.get("role") == "serving" and n.get("online") and n.get("active_model") is not None:
                    default_model = n.get("active_model")
                    break
            self._send_json(200, {
                "status": "ok",
                "serving_online": serving_online,
                "nodes": nodes,
                "default_model": default_model,
                "ts": topo.get("generated_at"),
                "prefix_cache": srv.router.prefix_cache_state(),
                "kloop_adaptive": srv.router.kloop_stats(),
                "disagg_pd": srv.router.disagg_stats(),
                "result_cache": srv.router.result_cache_stats(),
                "result_cache_hits": srv.router.result_cache_stats()["hits"],
                "result_cache_misses": srv.router.result_cache_stats()["misses"],
                "shared_prefix_n": srv.router.shared_prefix_n_stats(),
                "shared_prefix_n_calls": srv.router.shared_prefix_n_stats()["calls"],
                "shared_prefix_n_branches": srv.router.shared_prefix_n_stats()["branches"],
            })
            return
        if path == "/v1/fleet/status":
            topo = dict(srv.get_topology())
            peers_out: list[dict[str, Any]] = []
            for n in topo.get("nodes") or []:
                peers_out.append({
                    "id": n.get("id"),
                    "name": n.get("name"),
                    "role": n.get("role"),
                    "role_tag": n.get("role_tag") or n.get("utility_role"),
                    "chat_eligible": n.get("chat_eligible", True),
                    "is_utility": bool(n.get("is_utility", False)),
                    "online": bool(n.get("online", False)),
                    "active_model": n.get("active_model"),
                    "models": list(n.get("models") or []),
                })
            self._send_json(200, {
                "status": "ok",
                "policy_router_enabled": srv.policy_router is not None,
                "peers": peers_out,
                "single_slot_queues": srv.policy_router.slot_queue_snapshot() if srv.policy_router is not None else {},
            })
            return
        if path == "/v1/models":
            topo = srv.get_topology()
            ids: list[str] = []
            if srv.policy_router is not None:
                ids.extend(["auto", "sandrunes-auto"])
                pol = srv.policy_router.load_policy()
                for extra in pol.get("auto_aliases") or []:
                    alias = str(extra).strip().lower()
                    if alias and alias not in ids:
                        ids.append(alias)
            for n in topo["nodes"]:
                if n["role"] == "serving" and n["online"]:
                    for m in n.get("models") or []:
                        if m not in ids:
                            ids.append(m)
            self._send_json(200, {"object": "list", "data": [{"id": mid, "object": "model"} for mid in ids]})
            return
        if path == "/api/version":
            self._send_json(200, ollama_compat.build_version_response())
            return
        if path == "/api/tags":
            topo = srv.get_topology()
            model_rows: list[dict[str, Any]] = []
            for n in topo["nodes"]:
                if n["role"] == "serving" and n["online"]:
                    for m in n.get("models") or []:
                        model_rows.append({"id": m})
                    am = n.get("active_model")
                    if am:
                        model_rows.append({"id": am})
            self._send_json(200, ollama_compat.openai_models_to_ollama_tags(model_rows))
            return
        if path == "/api/ps":
            topo = srv.get_topology()
            active_rows: list[dict[str, Any]] = []
            for n in topo["nodes"]:
                if n["role"] == "serving" and n["online"]:
                    am = n.get("active_model")
                    if am:
                        active_rows.append({"id": am})
            self._send_json(200, ollama_compat.openai_models_to_ollama_ps(active_rows))
            return
        if path == "/v1/mesh/stream":
            try:
                sub = srv.router.hub.subscribe()
            except RuntimeError:
                self._send_json(503, {"error": "too_many_sse_subscribers"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                snap = srv.router.hub.snapshot_payload()
                snap["control"] = srv.router.control_state()
                self.wfile.write(b"event: snapshot\ndata: " + json.dumps(snap, ensure_ascii=True).encode("ascii") + b"\n\n")
                self.wfile.flush()
                while not srv._shutdown_event.is_set():
                    try:
                        ev_type, payload = sub.get(timeout=5.0)
                        frame = f"event: {ev_type}\ndata: {json.dumps(payload, ensure_ascii=True)}\n\n".encode("ascii")
                        self.wfile.write(frame)
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
            except OSError:
                return
            finally:
                srv.router.hub.unsubscribe(sub)
            return
        self._send_json(404, {"error": "not_found"})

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
        raw_len = (self.headers.get("Content-Length") or "").strip()
        if not raw_len.isascii() or not raw_len.isdigit():
            self._send_json(400, {"error": "invalid_content_length"})
            return
        length = int(raw_len)
        if path in (
            "/v1/messages",
            "/v1/messages/count_tokens",
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/responses",
            "/v1/responses/input_tokens",
            "/v1/embeddings",
            "/v1/systemone",
            "/v1/rerank",
            "/v1/reranking",
            "/v1/audio/speech",
            "/v1/audio/transcriptions",
            "/tts",
            "/api/chat",
            "/api/generate",
            "/api/embed",
            "/api/embeddings",
            "/api/show",
            "/api/pull",
            "/v1/sandrune/optimize",
            "/v1/sandrune/constrained-plan",
            "/v1/sandrune/fleet/plan",
            "/v1/sandrune/fleet/failover-drill",
            "/v1/route/explain",
        ):
            body_limit = MAX_INFERENCE_BODY_BYTES
        elif path == "/v1/mesh/control":
            body_limit = MAX_CONTROL_BODY_BYTES
        else:
            body_limit = MAX_CONTROL_BODY_BYTES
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
            try:
                import session_store as _ss  # noqa: PLC0415
                parts = [p for p in path[len("/api/sessions/"):].split("/") if p]
                if len(parts) != 2 or parts[1] != "events":
                    self._send_json(404, {"error": "not_found"})
                    return
                body_obj = json.loads(raw.decode("utf-8"))
                if not isinstance(body_obj, dict):
                    raise ValueError("JSON object required")
                ev = _ss.append_session_event(
                    parts[0],
                    str(body_obj.get("source") or "user"),
                    body_obj.get("payload", {}),
                    event_type=str(body_obj.get("type") or "message"),
                )
                self._send_json(200, {"ok": True, "event": ev})
            except (UnicodeDecodeError, ValueError, OSError) as exc:
                self._send_json(400, {"error": "invalid_session_event", "detail": str(exc)})
            except ImportError:
                self._send_json(503, {"error": "session_store_unavailable"})
            return
        if path == "/v1/audio/transcriptions":
            # Multipart audio transcription proxy: preserve exact Content-Type boundary & raw bytes.
            topo = srv.get_topology()
            route = _read_hdr(self.headers, _HDR_ROUTE, _LEGACY_HDR_ROUTE) or "default"
            ct_in = self.headers.get("Content-Type") or "application/octet-stream"
            trusted_nodes = [n for n in topo["nodes"] if mesh.is_trusted_mesh_node(n)]
            ranked = srv.router.select_candidates(trusted_nodes, requested_model="", route=route)
            if not ranked:
                self._send_json(503, {"error": "no_serving_nodes"})
                return
            chosen = ranked[0]
            try:
                pinned = mesh.resolve_and_pin_mesh_host(
                    str(chosen["host"]),
                    int(chosen["port"]),
                    scheme=str(chosen.get("scheme") or "http"),
                )
                saved_by_id = {sp["id"]: sp for sp in mesh.load_saved_peers()}
                tok = (saved_by_id.get(chosen.get("id")) or {}).get("token") or chosen.get("token")
                hdrs: dict[str, str] = {
                    "Content-Type": ct_in,
                    "Content-Length": str(len(raw)),
                    "Accept": "application/json",
                }
                if pinned["pinned_ip"] != pinned["host"]:
                    hdrs["Host"] = pinned["host_header"]
                if tok:
                    hdrs["Authorization"] = f"Bearer {tok}"
                conn = mesh.open_connection_for_pinned(pinned, timeout_s=60.0)
                try:
                    conn.request("POST", "/v1/audio/transcriptions", body=raw, headers=hdrs)
                    resp = conn.getresponse()
                    out_ct = resp.getheader("Content-Type") or "application/json; charset=utf-8"
                    out_bytes = resp.read(MAX_INFERENCE_BODY_BYTES + 1)
                    if len(out_bytes) > MAX_INFERENCE_BODY_BYTES:
                        self._send_json(502, {"error": "upstream_response_too_large"})
                        return
                    self._send_bytes(
                        resp.status,
                        out_bytes,
                        content_type=out_ct,
                        extra={"X-Sandrune-Node": _sanitize_text(chosen.get("name") or chosen.get("id") or "node", 64)},
                    )
                finally:
                    conn.close()
            except (OSError, ValueError, http.client.HTTPException) as exc:
                self._send_json(503, {"error": _sanitize_text(exc, 160)})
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
        if path == "/v1/sandrune/optimize":
            try:
                import self_optimize as _self_opt
                action = str(body.get("action") or "dry_run").strip().lower()
                model_key = str(body.get("model") or "default-model.gguf")
                backend = str(body.get("backend") or "auto")
                if action == "rollback":
                    res_opt = _self_opt.rollback_profile(model_key, backend=backend)
                elif action == "status":
                    res_opt = _self_opt.get_optimize_status()
                else:
                    res_opt = _self_opt.run_self_optimize(model_key, backend=backend, dry_run=True)
                self._send_json(200, res_opt)
            except ValueError as exc:
                self._send_json(400, {"error": _sanitize_text(exc, 160)})
            except Exception as exc:
                self._send_json(500, {"error": _sanitize_text(exc, 160)})
            return
        if path == "/v1/sandrune/constrained-plan":
            try:
                import autoconfig_serve as _acfg
                import constrained_proof as _cp
                hw = _acfg.probe_host_profile()
                plan = _cp.estimate_constrained_plan(
                    model_name=str(body.get("model_name") or body.get("model") or "custom-model"),
                    params_b=float(body.get("params_b", 27.0)),
                    active_params_b=float(body["active_params_b"]) if body.get("active_params_b") is not None else None,
                    quant=str(body.get("quant") or "Q1_0_SB8"),
                    ram_gib=float(body.get("ram_gib", hw.total_ram_gib)),
                    vram_gib=float(body["vram_gib"]) if body.get("vram_gib") is not None else None,
                    is_uma=bool(body.get("is_uma", hw.is_uma)),
                    n_ctx=int(body.get("n_ctx", body.get("ctx", 8192))),
                    kv_type=str(body.get("kv_type") or "q8_0"),
                    hardware_label=str(body.get("hardware_label") or hw.label),
                )
                self._send_json(200, plan.to_dict())
            except (ValueError, TypeError) as exc:
                self._send_json(400, {"error": _sanitize_text(exc, 160)})
            except Exception as exc:
                self._send_json(500, {"error": _sanitize_text(exc, 160)})
            return
        if path == "/v1/sandrune/fleet/plan":
            try:
                import fleet_orchestrator as _fo
                nodes_in = body.get("nodes")
                if not isinstance(nodes_in, list) or not nodes_in:
                    nodes_in = list((srv.get_topology() or {}).get("nodes") or [])
                if not nodes_in:
                    nodes_in, _dm = _fo._default_demo_cluster()
                model_in = body.get("model") if isinstance(body.get("model"), dict) else {"weights_gib": float(body.get("weights_gib", 18.0))}
                plan = _fo.plan_fleet_execution(
                    nodes_in,
                    model_in,
                    requested_mode=str(body.get("mode") or "auto"),
                    act_quant=str(body.get("act_quant") or "q8_0"),
                    reserve_frac=float(body.get("reserve_frac", 0.10)),
                )
                self._send_json(200, plan)
            except (ValueError, TypeError) as exc:
                self._send_json(400, {"error": _sanitize_text(exc, 160)})
            except Exception as exc:
                self._send_json(500, {"error": _sanitize_text(exc, 160)})
            return
        if path == "/v1/sandrune/fleet/failover-drill":
            try:
                import fleet_orchestrator as _fo
                drop_peer = str(body.get("drop_peer_id") or body.get("drop") or "").strip()
                if not drop_peer:
                    self._send_json(400, {"error": "drop_peer_id is required"})
                    return
                nodes_in = body.get("nodes")
                if not isinstance(nodes_in, list) or not nodes_in:
                    nodes_in = list((srv.get_topology() or {}).get("nodes") or [])
                if not nodes_in:
                    nodes_in, _dm = _fo._default_demo_cluster()
                model_in = body.get("model") if isinstance(body.get("model"), dict) else {"weights_gib": float(body.get("weights_gib", 18.0))}
                rec = _fo.run_deterministic_failover_drill(
                    nodes_in,
                    model_in,
                    drop_peer_id=drop_peer,
                    requested_mode=str(body.get("mode") or "auto"),
                    reserve_frac=float(body.get("reserve_frac", 0.10)),
                )
                self._send_json(200, rec)
            except (ValueError, TypeError, RuntimeError) as exc:
                self._send_json(400, {"error": _sanitize_text(exc, 160)})
            except Exception as exc:
                self._send_json(500, {"error": _sanitize_text(exc, 160)})
            return
        if path == "/api/pull":
            try:
                import hub_cli as _hub_cli
                m_name = str(body.get("model") or body.get("name") or "").strip()
                if not m_name:
                    self._send_json(400, {"error": "model is required"})
                    return
                plan = _hub_cli.build_pull_command(m_name)
                self._send_json(200, {
                    "status": "already_local" if plan.get("already_local") else "planned",
                    "model": m_name,
                    "hf_spec": plan.get("hf_spec"),
                    "command": " ".join(plan.get("argv") or []),
                })
            except ValueError as exc:
                self._send_json(400, {"error": _sanitize_text(exc, 160)})
            return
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
            # SV-09 pure planning endpoint: same auth/origin/body guards as every other POST above;
            # never contacts a node. Invalid input answers 400 (never 429, never swallowed).
            try:
                plan = srv.router.plan_cascade(body)
            except ValueError as exc:
                self._send_json(400, {"error": _sanitize_text(exc, 160)})
                return
            except RuntimeError as exc:
                self._send_json(503, {"error": _sanitize_text(exc, 160)})
                return
            self._send_json(200, plan)
            return
        if path == "/v1/systemone":
            ok_body, err_msg = _validate_systemone_body(body)
            if not ok_body:
                self._send_json(400, {"error": err_msg})
                return
            cache_key, cached_bytes = srv.router.result_cache_lookup("/v1/systemone", body)
            if cached_bytes is not None:
                self._send_bytes(
                    200,
                    cached_bytes,
                    extra={"X-Sandrune-Result-Cache": "HIT"},
                )
                return
            topo = srv.get_topology()
            route = _read_hdr(self.headers, _HDR_ROUTE, _LEGACY_HDR_ROUTE) or "auto"
            prio = normalize_priority(_read_hdr(self.headers, _HDR_PRIORITY, _LEGACY_HDR_PRIORITY))
            client = _read_hdr(self.headers, _HDR_CLIENT, _LEGACY_HDR_CLIENT) or "api"
            try:
                res = srv.router.systemone_routed(
                    nodes=topo["nodes"],
                    body=body,
                    route=route,
                    priority=prio,
                    client=client,
                )
            except ValueError as exc:
                self._send_json(400, {"error": _sanitize_text(exc, 160)})
                return
            except _UpstreamProxyStatusError as exc:
                extra_err = {
                    "X-Sandrune-Node": _sanitize_text(exc.node, 64),
                    "X-Sandrune-Call-Id": _sanitize_text(exc.call_id, 48),
                    "X-Sandrune-Link": _sanitize_text(exc.link_mode, 24),
                }
                if exc.failover:
                    extra_err["X-Sandrune-Failover"] = _sanitize_text(exc.failover, 96)
                self._send_bytes(exc.status, exc.body, content_type=exc.content_type, extra=extra_err)
                return
            except RuntimeError as exc:
                self._send_json(503, {"error": _sanitize_text(exc, 160)})
                return
            extra = {
                "X-Sandrune-Node": _sanitize_text(res["node"], 64),
                "X-Sandrune-Call-Id": _sanitize_text(res["call_id"], 48),
                "X-Sandrune-Link": _sanitize_text(res["link_mode"], 24),
            }
            if res.get("failover"):
                extra["X-Sandrune-Failover"] = _sanitize_text(res["failover"], 96)
            if cache_key is not None:
                srv.router.result_cache_store(cache_key, res["body"], model=res["model"])
                extra["X-Sandrune-Result-Cache"] = "MISS"
            self._send_bytes(200, res["body"], extra=extra)
            return
        if path == "/v1/embeddings":
            cache_key, cached_bytes = srv.router.result_cache_lookup("/v1/embeddings", body)
            if cached_bytes is not None:
                self._send_bytes(
                    200,
                    cached_bytes,
                    extra={"X-Sandrune-Result-Cache": "HIT"},
                )
                return
            topo = srv.get_topology()
            route = _read_hdr(self.headers, _HDR_ROUTE, _LEGACY_HDR_ROUTE) or "auto"
            prio = normalize_priority(_read_hdr(self.headers, _HDR_PRIORITY, _LEGACY_HDR_PRIORITY))
            client = _read_hdr(self.headers, _HDR_CLIENT, _LEGACY_HDR_CLIENT) or "api"
            try:
                res = srv.router.embeddings_routed(
                    nodes=topo["nodes"],
                    body=body,
                    route=route,
                    priority=prio,
                    client=client,
                )
            except RuntimeError as exc:
                self._send_json(503, {"error": _sanitize_text(exc, 160)})
                return
            extra = {
                "X-Sandrune-Node": _sanitize_text(res["node"], 64),
                "X-Sandrune-Call-Id": _sanitize_text(res["call_id"], 48),
                "X-Sandrune-Link": _sanitize_text(res["link_mode"], 24),
            }
            if res.get("failover"):
                extra["X-Sandrune-Failover"] = _sanitize_text(res["failover"], 96)
            if cache_key is not None:
                srv.router.result_cache_store(cache_key, res["body"], model=res["model"])
                extra["X-Sandrune-Result-Cache"] = "MISS"
            self._send_bytes(200, res["body"], extra=extra)
            return
        if path == "/v1/completions":
            topo = srv.get_topology()
            route = _read_hdr(self.headers, _HDR_ROUTE, _LEGACY_HDR_ROUTE) or "auto"
            prio = normalize_priority(_read_hdr(self.headers, _HDR_PRIORITY, _LEGACY_HDR_PRIORITY))
            client = _read_hdr(self.headers, _HDR_CLIENT, _LEGACY_HDR_CLIENT) or "api"
            want_stream = bool(body.get("stream", False))
            if want_stream:
                stream_state = {"sent": False}

                def _ensure_comp_sse() -> None:
                    if stream_state["sent"]:
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    stream_state["sent"] = True

                def _emit_comp(choice: dict[str, Any]) -> None:
                    _ensure_comp_sse()
                    chunk = {"choices": [choice]}
                    self.wfile.write(b"data: " + json.dumps(chunk).encode("utf-8") + b"\n\n")
                    self.wfile.flush()

                try:
                    stream_res = srv.router.stream_completions_routed(
                        nodes=topo["nodes"],
                        body=body,
                        route=route,
                        priority=prio,
                        client=client,
                        on_event=_emit_comp,
                    )
                except RuntimeError as exc:
                    if not stream_state["sent"]:
                        self._send_json(503, {"error": _sanitize_text(exc, 160)})
                        return
                    try:
                        self.wfile.write(b"data: " + json.dumps({"error": _sanitize_text(exc, 120)}).encode("utf-8") + b"\n\n")
                        self.wfile.flush()
                    except OSError:
                        pass
                    return
                except OSError:
                    if not stream_state["sent"]:
                        self._send_json(503, {"error": "stream_failed"})
                    return
                if stream_res.get("client_disconnected"):
                    return
                _ensure_comp_sse()
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    return
                return
            cache_key, cached_bytes = srv.router.result_cache_lookup("/v1/completions", body)
            if cached_bytes is not None:
                self._send_bytes(
                    200,
                    cached_bytes,
                    extra={"X-Sandrune-Result-Cache": "HIT"},
                )
                return
            if srv.router._shared_prefix_n_enabled():
                try:
                    n_branches = _parse_shared_prefix_n(body)
                except ValueError as exc:
                    self._send_json(400, {"error": _sanitize_text(exc, 120)})
                    return
                if n_branches is not None:
                    try:
                        spn_res = srv.router.shared_prefix_n_routed(
                            endpoint="/v1/completions",
                            nodes=topo["nodes"],
                            body=body,
                            n_branches=n_branches,
                            route=route,
                            priority=prio,
                            client=client,
                        )
                    except RuntimeError as exc:
                        self._send_json(503, {"error": _sanitize_text(exc, 160)})
                        return
                    extra = {
                        "X-Sandrune-Node": _sanitize_text(spn_res["node"], 64),
                        "X-Sandrune-Call-Id": _sanitize_text(spn_res["call_id"], 48),
                        "X-Sandrune-Link": _sanitize_text(spn_res["link_mode"], 24),
                        "X-Sandrune-Shared-Prefix-N": str(n_branches),
                    }
                    payload_bytes = json.dumps(
                        spn_res["response"], sort_keys=True, ensure_ascii=True, allow_nan=False
                    ).encode("utf-8")
                    if cache_key is not None:
                        srv.router.result_cache_store(cache_key, payload_bytes, model=spn_res["model"])
                        extra["X-Sandrune-Result-Cache"] = "MISS"
                    self._send_bytes(200, payload_bytes, extra=extra)
                    return
            try:
                res = srv.router.stream_completions_routed(
                    nodes=topo["nodes"],
                    body=body,
                    route=route,
                    priority=prio,
                    client=client,
                )
            except RuntimeError as exc:
                self._send_json(503, {"error": _sanitize_text(exc, 160)})
                return
            extra = {
                "X-Sandrune-Node": _sanitize_text(res["node"], 64),
                "X-Sandrune-Call-Id": _sanitize_text(res["call_id"], 48),
                "X-Sandrune-Link": _sanitize_text(res["link_mode"], 24),
            }
            if res.get("failover"):
                extra["X-Sandrune-Failover"] = _sanitize_text(res["failover"], 96)
            kloop_info = res.get("kloop_plan")
            if isinstance(kloop_info, dict) and kloop_info.get("plan_name"):
                extra["X-Sandrune-Kloop-Plan"] = _sanitize_text(kloop_info.get("plan_name"), 32)
            disagg_info = res.get("disagg_pd")
            if isinstance(disagg_info, dict) and disagg_info.get("mode"):
                extra["X-Sandrune-Disagg-Mode"] = _sanitize_text(disagg_info.get("mode"), 32)
                if disagg_info.get("prefill_node"):
                    extra["X-Sandrune-Prefill-Node"] = _sanitize_text(disagg_info.get("prefill_node"), 64)
            resp_obj = {
                "id": res["call_id"],
                "object": "text_completion",
                "model": res["model"],
                "choices": [{
                    "index": 0,
                    "text": res["text"],
                    "finish_reason": res["finish_reason"] or "stop",
                }],
                "usage": res["usage"],
            }
            payload_bytes = json.dumps(resp_obj, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
            if cache_key is not None:
                srv.router.result_cache_store(cache_key, payload_bytes, model=res["model"])
                extra["X-Sandrune-Result-Cache"] = "MISS"
            self._send_bytes(200, payload_bytes, extra=extra)
            return
        if path == "/v1/route/explain":
            topo = srv.get_topology()
            if srv.policy_router is not None:
                self._send_json(200, srv.policy_router.explain(body, topo["nodes"]))
            else:
                req_m = str(body.get("model") or "").strip()
                cands = srv.router.select_candidates(topo["nodes"], requested_model=req_m, route="auto")
                chosen = cands[0] if cands else None
                self._send_json(200, {
                    "job_class": "default",
                    "complexity": "routine_s1",
                    "routed_model": (chosen.get("active_model") or (chosen.get("models") or [None])[0]) if chosen else None,
                    "routed_host": (chosen.get("name") or chosen.get("host")) if chosen else None,
                    "router_source": "mesh_router",
                    "systemone_ms": 0.0,
                    "candidates": [str(n.get("name") or n.get("id")) for n in cands],
                })
            return
        if path == "/v1/chat/completions":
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
                route = _read_hdr(self.headers, _HDR_ROUTE, _LEGACY_HDR_ROUTE) or "auto"
                prio = normalize_priority(_read_hdr(self.headers, _HDR_PRIORITY, _LEGACY_HDR_PRIORITY))
                client = _read_hdr(self.headers, _HDR_CLIENT, _LEGACY_HDR_CLIENT) or "api"
                want_stream = bool(body.get("stream", False))
                try:
                    escalate, confidence = self._cascade_headers()
                except ValueError as exc:
                    self._send_json(400, {"error": _sanitize_text(exc, 120)}, extra=policy_hdrs)
                    return
                if want_stream:
                    # Defer the 200 until the first real chunk so a pre-first-byte
                    # failure can still answer with an honest HTTP 503 JSON body.
                    stream_state = {"sent": False}

                    def _ensure_sse_headers() -> None:
                        if stream_state["sent"]:
                            return
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-store")
                        for hk, hv in policy_hdrs.items():
                            self.send_header(_sanitize_text(hk, 64), _sanitize_text(hv, 160))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        stream_state["sent"] = True

                    def _emit(delta: dict[str, Any]) -> None:
                        _ensure_sse_headers()
                        chunk = {"choices": [{"index": 0, "delta": delta}]}
                        self.wfile.write(b"data: " + json.dumps(chunk).encode("utf-8") + b"\n\n")
                        self.wfile.flush()

                    try:
                        stream_res = srv.router.stream_chat_routed(
                            nodes=topo["nodes"],
                            body=body,
                            route=route,
                            priority=prio,
                            client=client,
                            on_event=_emit,
                            escalate=escalate,
                            confidence=confidence,
                        )
                    except RuntimeError as exc:
                        if not stream_state["sent"]:
                            self._send_json(503, {"error": _sanitize_text(exc, 160)}, extra=policy_hdrs)
                            return
                        try:
                            self.wfile.write(b"data: " + json.dumps({"error": _sanitize_text(exc, 120)}).encode("utf-8") + b"\n\n")
                            self.wfile.flush()
                        except OSError:
                            pass
                        return
                    except OSError:
                        if not stream_state["sent"]:
                            self._send_json(503, {"error": "stream_failed"}, extra=policy_hdrs)
                        return
                    if stream_res.get("client_disconnected"):
                        return
                    _ensure_sse_headers()
                    try:
                        term_fr = stream_res.get("finish_reason") or ("tool_calls" if stream_res.get("tool_calls") else "stop")
                        term_chunk: dict[str, Any] = {
                            "choices": [{"index": 0, "delta": {}, "finish_reason": term_fr}],
                        }
                        if isinstance(stream_res.get("usage"), dict):
                            term_chunk["usage"] = stream_res["usage"]
                        self.wfile.write(b"data: " + json.dumps(term_chunk).encode("utf-8") + b"\n\n")
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except OSError:
                        return
                    return
                cache_key, cached_bytes = srv.router.result_cache_lookup("/v1/chat/completions", body)
                if cached_bytes is not None:
                    hit_extra = dict(policy_hdrs)
                    hit_extra["X-Sandrune-Result-Cache"] = "HIT"
                    self._send_bytes(200, cached_bytes, extra=hit_extra)
                    return
                if srv.router._shared_prefix_n_enabled():
                    try:
                        n_branches = _parse_shared_prefix_n(body)
                    except ValueError as exc:
                        self._send_json(400, {"error": _sanitize_text(exc, 120)}, extra=policy_hdrs)
                        return
                    if n_branches is not None:
                        try:
                            spn_res = srv.router.shared_prefix_n_routed(
                                endpoint="/v1/chat/completions",
                                nodes=topo["nodes"],
                                body=body,
                                n_branches=n_branches,
                                route=route,
                                priority=prio,
                                client=client,
                            )
                        except RuntimeError as exc:
                            self._send_json(503, {"error": _sanitize_text(exc, 160)}, extra=policy_hdrs)
                            return
                        extra = dict(policy_hdrs)
                        extra.update({
                            "X-Sandrune-Node": _sanitize_text(spn_res["node"], 64),
                            "X-Sandrune-Call-Id": _sanitize_text(spn_res["call_id"], 48),
                            "X-Sandrune-Link": _sanitize_text(spn_res["link_mode"], 24),
                            "X-Sandrune-Shared-Prefix-N": str(n_branches),
                        })
                        payload_bytes = json.dumps(
                            spn_res["response"], sort_keys=True, ensure_ascii=True, allow_nan=False
                        ).encode("utf-8")
                        if cache_key is not None:
                            srv.router.result_cache_store(cache_key, payload_bytes, model=spn_res["model"])
                            extra["X-Sandrune-Result-Cache"] = "MISS"
                        self._send_bytes(200, payload_bytes, extra=extra)
                        return
                try:
                    res = srv.router.stream_chat_routed(
                        nodes=topo["nodes"],
                        body=body,
                        route=route,
                        priority=prio,
                        client=client,
                        escalate=escalate,
                        confidence=confidence,
                    )
                except RuntimeError as exc:
                    self._send_json(503, {"error": _sanitize_text(exc, 160)}, extra=policy_hdrs)
                    return
                extra = dict(policy_hdrs)
                extra.update({
                    "X-Sandrune-Node": _sanitize_text(res["node"], 64),
                    "X-Sandrune-Call-Id": _sanitize_text(res["call_id"], 48),
                    "X-Sandrune-Link": _sanitize_text(res["link_mode"], 24),
                })
                if res.get("failover"):
                    extra["X-Sandrune-Failover"] = _sanitize_text(res["failover"], 96)
                cascade_info = res.get("cascade")
                if isinstance(cascade_info, dict):
                    extra["X-Sandrune-Cascade"] = _sanitize_text(cascade_info.get("tier"), 64)
                    extra["X-Sandrune-Escalated"] = "true" if cascade_info.get("escalated") else "false"
                kloop_info = res.get("kloop_plan")
                if isinstance(kloop_info, dict) and kloop_info.get("plan_name"):
                    extra["X-Sandrune-Kloop-Plan"] = _sanitize_text(kloop_info.get("plan_name"), 32)
                disagg_info = res.get("disagg_pd")
                if isinstance(disagg_info, dict) and disagg_info.get("mode"):
                    extra["X-Sandrune-Disagg-Mode"] = _sanitize_text(disagg_info.get("mode"), 32)
                    if disagg_info.get("prefill_node"):
                        extra["X-Sandrune-Prefill-Node"] = _sanitize_text(disagg_info.get("prefill_node"), 64)
                msg: dict[str, Any] = {"role": "assistant", "content": res["content"]}
                if res.get("reasoning_content"):
                    msg["reasoning_content"] = res["reasoning_content"]
                if res.get("tool_calls"):
                    msg["tool_calls"] = res["tool_calls"]
                resp_obj = {
                    "id": res["call_id"],
                    "object": "chat.completion",
                    "model": res["model"],
                    "choices": [{
                        "index": 0,
                        "message": msg,
                        "finish_reason": res["finish_reason"] or ("tool_calls" if res.get("tool_calls") else "stop"),
                    }],
                    "usage": res["usage"],
                }
                payload_bytes = json.dumps(resp_obj, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
                if cache_key is not None:
                    srv.router.result_cache_store(cache_key, payload_bytes, model=res["model"])
                    extra["X-Sandrune-Result-Cache"] = "MISS"
                self._send_bytes(200, payload_bytes, extra=extra)
                return
            finally:
                if srv.policy_router is not None:
                    srv.policy_router.release_slot(slot_model, slot_sem)
        if path == "/v1/messages":
            # Anthropic Messages API ingress: translate the request to the same
            # OpenAI chat pipeline used by /v1/chat/completions (auth, 512 KiB
            # body cap, origin checks, priority gate, keep-alive pooling and
            # bounded drain all shared), then translate the response back.
            # Prefix affinity hashes the translated system + messages.
            def _anth_err(code: int, etype: str, message: str) -> None:
                self._send_json(code, {"type": "error", "error": {"type": etype, "message": _sanitize_text(message, 200)}})

            model = str(body.get("model") or "").strip()
            if not model:
                _anth_err(400, "invalid_request_error", "model is required")
                return
            max_tokens = body.get("max_tokens")
            if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
                _anth_err(400, "invalid_request_error", "max_tokens must be a positive integer")
                return
            try:
                openai_msgs = anthropic_messages_to_openai(body)
            except ValueError as exc:
                _anth_err(400, "invalid_request_error", str(exc))
                return
            openai_body: dict[str, Any] = {"model": model, "messages": openai_msgs, "max_tokens": int(max_tokens)}
            oai_tools = anthropic_tools_to_openai(body.get("tools"))
            if oai_tools:
                openai_body["tools"] = oai_tools
                tc = body.get("tool_choice")
                if isinstance(tc, dict):
                    tc_type = str(tc.get("type") or "").strip().lower()
                    if tc_type == "auto":
                        openai_body["tool_choice"] = "auto"
                    elif tc_type == "any":
                        openai_body["tool_choice"] = "required"
                    elif tc_type == "none":
                        openai_body["tool_choice"] = "none"
                    elif tc_type == "tool" and isinstance(tc.get("name"), str) and tc["name"].strip():
                        openai_body["tool_choice"] = {"type": "function", "function": {"name": tc["name"].strip()}}
            for passthrough in ("temperature", "top_p"):
                val = body.get(passthrough)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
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
                    budget = max(0, int(raw_budget)) if isinstance(raw_budget, int) and not isinstance(raw_budget, bool) else 10000
                    openai_body["thinking_budget_tokens"] = budget
                    openai_body["reasoning_budget_tokens"] = budget
                elif t_type == "disabled":
                    openai_body["thinking_budget_tokens"] = 0
                    openai_body["reasoning_budget_tokens"] = 0
                    ctk = dict(openai_body.get("chat_template_kwargs") or {})
                    ctk["enable_thinking"] = False
                    openai_body["chat_template_kwargs"] = ctk
            output_cfg = body.get("output_config")
            if isinstance(output_cfg, dict):
                effort = output_cfg.get("effort")
                if isinstance(effort, str) and effort.strip():
                    openai_body["reasoning_effort"] = effort.strip()
            topo = srv.get_topology()
            policy_hdrs_m: dict[str, str] = {}
            if srv.policy_router is not None:
                openai_body, policy_hdrs_m, slot_m = srv.policy_router.prepare_request(path, openai_body, topo["nodes"])
                if slot_m:
                    body = dict(body)
                    body["model"] = slot_m
                    model = slot_m
                    raw = json.dumps(body).encode("utf-8")
            route = _read_hdr(self.headers, _HDR_ROUTE, _LEGACY_HDR_ROUTE) or "auto"
            prio = normalize_priority(_read_hdr(self.headers, _HDR_PRIORITY, _LEGACY_HDR_PRIORITY))
            client = _read_hdr(self.headers, _HDR_CLIENT, _LEGACY_HDR_CLIENT) or "api"
            anth_version = _sanitize_text(self.headers.get("anthropic-version") or ANTHROPIC_VERSION_DEFAULT, 32)
            anth_beta_hdr = self.headers.get("anthropic-beta") or ""
            anth_beta = _sanitize_text(anth_beta_hdr, 160) if anth_beta_hdr else ""
            native_stream = {"started": False}

            def _native_start(up_hdrs: dict[str, str], meta: dict[str, str]) -> None:
                if native_stream["started"]:
                    return
                self.send_response(200)
                self.send_header("Content-Type", up_hdrs.get("content-type") or "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                resp_ver = up_hdrs.get("anthropic-version") or anth_version
                self.send_header("anthropic-version", _sanitize_text(resp_ver, 32))
                resp_beta = up_hdrs.get("anthropic-beta") or anth_beta
                if resp_beta:
                    self.send_header("anthropic-beta", _sanitize_text(resp_beta, 160))
                self.send_header("X-Sandrune-Node", _sanitize_text(meta.get("node", ""), 64))
                self.send_header("X-Sandrune-Call-Id", _sanitize_text(meta.get("call_id", ""), 48))
                self.send_header("X-Sandrune-Link", _sanitize_text(meta.get("link_mode", ""), 24))
                for hk, hv in policy_hdrs_m.items():
                    self.send_header(_sanitize_text(hk, 64), _sanitize_text(hv, 160))
                if meta.get("failover"):
                    self.send_header("X-Sandrune-Failover", _sanitize_text(meta["failover"], 96))
                self.send_header("Connection", "close")
                self.end_headers()
                native_stream["started"] = True

            def _native_chunk(data: bytes) -> None:
                self.wfile.write(data)
                self.wfile.flush()

            try:
                native_res = srv.router.stream_messages_routed(
                    nodes=topo["nodes"],
                    body=body,
                    raw_body=raw,
                    anthropic_version=anth_version,
                    anthropic_beta=anth_beta,
                    route=route,
                    priority=prio,
                    client=client,
                    on_stream_start=_native_start,
                    on_stream_chunk=_native_chunk,
                )
            except _NativeMessagesUnsupported:
                native_res = None
            except _MessagesUpstreamError as exc:
                extra_err = {
                    "anthropic-version": _sanitize_text(exc.headers.get("anthropic-version") or anth_version, 32),
                    "X-Sandrune-Node": _sanitize_text(exc.node, 64),
                    "X-Sandrune-Call-Id": _sanitize_text(exc.call_id, 48),
                    "X-Sandrune-Link": _sanitize_text(exc.link_mode, 24),
                }
                if exc.failover:
                    extra_err["X-Sandrune-Failover"] = _sanitize_text(exc.failover, 96)
                if exc.headers.get("anthropic-beta") or anth_beta:
                    extra_err["anthropic-beta"] = _sanitize_text(
                        exc.headers.get("anthropic-beta") or anth_beta, 160
                    )
                self._send_bytes(
                    exc.status,
                    exc.body,
                    content_type=exc.headers.get("content-type") or "application/json; charset=utf-8",
                    extra=extra_err,
                )
                return
            except RuntimeError as exc:
                if native_stream["started"]:
                    try:
                        frame = (
                            "event: error\ndata: "
                            + json.dumps(
                                {"type": "error", "error": {"type": "api_error", "message": _sanitize_text(exc, 160)}},
                                ensure_ascii=True,
                            )
                            + "\n\n"
                        )
                        self.wfile.write(frame.encode("utf-8"))
                        self.wfile.flush()
                    except OSError:
                        pass
                else:
                    _anth_err(503, "api_error", _sanitize_text(exc, 160))
                return
            except OSError:
                if not native_stream["started"]:
                    _anth_err(503, "api_error", "stream_failed")
                return
            if native_res is not None:
                if native_res.get("client_disconnected"):
                    return
                if native_res.get("streaming"):
                    return
                native_hdrs = native_res.get("headers") or {}
                extra_native = dict(policy_hdrs_m)
                extra_native.update({
                    "anthropic-version": _sanitize_text(native_hdrs.get("anthropic-version") or anth_version, 32),
                    "X-Sandrune-Node": _sanitize_text(native_res["node"], 64),
                    "X-Sandrune-Call-Id": _sanitize_text(native_res["call_id"], 48),
                    "X-Sandrune-Link": _sanitize_text(native_res["link_mode"], 24),
                })
                if native_hdrs.get("anthropic-beta") or anth_beta:
                    extra_native["anthropic-beta"] = _sanitize_text(
                        native_hdrs.get("anthropic-beta") or anth_beta, 160
                    )
                if native_res.get("failover"):
                    extra_native["X-Sandrune-Failover"] = _sanitize_text(native_res["failover"], 96)
                self._send_bytes(
                    200,
                    native_res["body"],
                    content_type=native_hdrs.get("content-type") or "application/json; charset=utf-8",
                    extra=extra_native,
                )
                return
            if not bool(body.get("stream", False)):
                try:
                    res = srv.router.stream_chat_routed(
                        nodes=topo["nodes"],
                        body=openai_body,
                        route=route,
                        priority=prio,
                        client=client,
                    )
                except RuntimeError as exc:
                    _anth_err(503, "api_error", _sanitize_text(exc, 160))
                    return
                content_blocks: list[dict[str, Any]] = []
                if res.get("reasoning_content"):
                    content_blocks.append({"type": "thinking", "thinking": res["reasoning_content"]})
                if res.get("content"):
                    content_blocks.append({"type": "text", "text": res["content"]})
                for tc_item in (res.get("tool_calls") or []):
                    fn = tc_item.get("function") if isinstance(tc_item, dict) else {}
                    fn = fn if isinstance(fn, dict) else {}
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed_in = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args if isinstance(raw_args, dict) else {})
                    except ValueError:
                        parsed_in = {}
                    if not isinstance(parsed_in, dict):
                        parsed_in = {"value": parsed_in}
                    content_blocks.append({
                        "type": "tool_use",
                        "id": str(tc_item.get("id") or f"toolu_{res['call_id']}"),
                        "name": str(fn.get("name") or ""),
                        "input": parsed_in,
                    })
                usage = res["usage"]
                extra = dict(policy_hdrs_m)
                extra.update({
                    "anthropic-version": anth_version,
                    "X-Sandrune-Node": _sanitize_text(res["node"], 64),
                    "X-Sandrune-Call-Id": _sanitize_text(res["call_id"], 48),
                    "X-Sandrune-Link": _sanitize_text(res["link_mode"], 24),
                })
                if res.get("failover"):
                    extra["X-Sandrune-Failover"] = _sanitize_text(res["failover"], 96)
                self._send_json(200, {
                    "id": f"msg_{res['call_id']}",
                    "type": "message",
                    "role": "assistant",
                    "model": res["model"],
                    "content": content_blocks,
                    "stop_reason": _anthropic_stop_reason(res["finish_reason"]),
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": int(usage.get("prompt_tokens") or 0),
                        "output_tokens": int(usage.get("completion_tokens") or 0),
                    },
                }, extra=extra)
                return
            stream_state: dict[str, Any] = {"sent": False, "open_kind": "", "open_idx": 0, "next_idx": 0}
            msg_id = f"msg_{int(time.time())}-{_sanitize_text(client, 24) or 'api'}"

            def _sse(event_type: str, payload: dict[str, Any]) -> None:
                self.wfile.write(
                    f"event: {event_type}\ndata: ".encode("ascii")
                    + json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("utf-8")
                    + b"\n\n"
                )
                self.wfile.flush()

            def _ensure_sse_headers() -> None:
                if stream_state["sent"]:
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("anthropic-version", anth_version)
                for hk, hv in policy_hdrs_m.items():
                    self.send_header(_sanitize_text(hk, 64), _sanitize_text(hv, 160))
                self.send_header("Connection", "close")
                self.end_headers()
                _sse("message_start", {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 0, "output_tokens": 0},
                    },
                })
                stream_state["sent"] = True

            def _sse_close_open() -> None:
                if stream_state["open_kind"]:
                    _sse("content_block_stop", {"type": "content_block_stop", "index": stream_state["open_idx"]})
                    stream_state["open_kind"] = ""

            def _emit(delta: dict[str, Any]) -> None:
                r_txt = delta.get("reasoning_content")
                th_txt = delta.get("thinking")
                c_txt = delta.get("content")
                raw_tcs = delta.get("tool_calls")
                r_str = r_txt if isinstance(r_txt, str) else ""
                th_str = th_txt if isinstance(th_txt, str) else ""
                c_str = c_txt if isinstance(c_txt, str) else ""
                has_tc = isinstance(raw_tcs, list) and bool(raw_tcs)
                if not (r_str or th_str or c_str or has_tc):
                    return
                _ensure_sse_headers()
                if r_str or th_str:
                    if stream_state["open_kind"] != "thinking":
                        _sse_close_open()
                        idx = stream_state["next_idx"]
                        stream_state["next_idx"] = idx + 1
                        stream_state["open_kind"] = "thinking"
                        stream_state["open_idx"] = idx
                        _sse("content_block_start", {"type": "content_block_start", "index": idx, "content_block": {"type": "thinking", "thinking": ""}})
                    _sse("content_block_delta", {"type": "content_block_delta", "index": stream_state["open_idx"], "delta": {"type": "thinking_delta", "thinking": r_str + th_str}})
                if c_str:
                    if stream_state["open_kind"] != "text":
                        _sse_close_open()
                        idx = stream_state["next_idx"]
                        stream_state["next_idx"] = idx + 1
                        stream_state["open_kind"] = "text"
                        stream_state["open_idx"] = idx
                        _sse("content_block_start", {"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}})
                    _sse("content_block_delta", {"type": "content_block_delta", "index": stream_state["open_idx"], "delta": {"type": "text_delta", "text": c_str}})
                if has_tc:
                    _assemble_tool_call_delta(pending_anth_tcs, raw_tcs)

            pending_anth_tcs: dict[int, dict[str, Any]] = {}
            try:
                stream_res = srv.router.stream_chat_routed(
                    nodes=topo["nodes"],
                    body=openai_body,
                    route=route,
                    priority=prio,
                    client=client,
                    on_event=_emit,
                )
            except RuntimeError as exc:
                if not stream_state["sent"]:
                    _anth_err(503, "api_error", _sanitize_text(exc, 160))
                    return
                try:
                    _sse("error", {"type": "error", "error": {"type": "api_error", "message": _sanitize_text(exc, 160)}})
                except OSError:
                    pass
                return
            except OSError:
                if not stream_state["sent"]:
                    _anth_err(503, "api_error", "stream_failed")
                return
            if stream_res.get("client_disconnected"):
                return
            _ensure_sse_headers()
            try:
                _sse_close_open()
                for tc_idx in sorted(pending_anth_tcs):
                    tc_obj = pending_anth_tcs[tc_idx]
                    fn = tc_obj.get("function") if isinstance(tc_obj.get("function"), dict) else {}
                    idx = stream_state["next_idx"]
                    stream_state["next_idx"] = idx + 1
                    _sse("content_block_start", {
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": str(tc_obj.get("id") or f"toolu_{idx}"),
                            "name": str(fn.get("name") or ""),
                            "input": {},
                        },
                    })
                    part_args = fn.get("arguments")
                    if isinstance(part_args, str) and part_args:
                        _sse("content_block_delta", {
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "input_json_delta", "partial_json": part_args},
                        })
                    _sse("content_block_stop", {"type": "content_block_stop", "index": idx})
                usage = stream_res["usage"]
                _sse("message_delta", {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": _anthropic_stop_reason(stream_res["finish_reason"]),
                        "stop_sequence": None,
                    },
                    "usage": {
                        "input_tokens": int(usage.get("prompt_tokens") or 0),
                        "output_tokens": int(usage.get("completion_tokens") or 0),
                    },
                })
                _sse("message_stop", {"type": "message_stop"})
            except OSError:
                return
            return
        if path in (
            "/v1/responses",
            "/v1/responses/input_tokens",
            "/v1/messages/count_tokens",
            "/v1/rerank",
            "/v1/reranking",
            "/v1/audio/speech",
            "/v1/audio/transcriptions",
            "/tts",
        ):
            topo = srv.get_topology()
            route = _read_hdr(self.headers, _HDR_ROUTE, _LEGACY_HDR_ROUTE) or "auto"
            prio = normalize_priority(_read_hdr(self.headers, _HDR_PRIORITY, _LEGACY_HDR_PRIORITY))
            client = _read_hdr(self.headers, _HDR_CLIENT, _LEGACY_HDR_CLIENT) or "api"
            want_sse = (path == "/v1/responses" and bool(body.get("stream", False)))
            stream_started = {"sent": False}

            def _start_raw_stream(status_code: int, ctype: str, meta: dict[str, str]) -> None:
                if stream_started["sent"]:
                    return
                self.send_response(status_code)
                self.send_header("Content-Type", ctype or "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Sandrune-Node", _sanitize_text(meta.get("node", ""), 64))
                self.send_header("X-Sandrune-Call-Id", _sanitize_text(meta.get("call_id", ""), 48))
                self.send_header("X-Sandrune-Link", _sanitize_text(meta.get("link_mode", ""), 24))
                if meta.get("failover"):
                    self.send_header("X-Sandrune-Failover", _sanitize_text(meta["failover"], 96))
                self.send_header("Connection", "close")
                self.end_headers()
                stream_started["sent"] = True

            def _write_raw_chunk(data: bytes) -> None:
                self.wfile.write(data)
                self.wfile.flush()

            try:
                res = srv.router.proxy_json_routed(
                    endpoint=path,
                    nodes=topo["nodes"],
                    body=body,
                    route=route,
                    priority=prio,
                    client=client,
                    inject_model=(path not in ("/tts",)),
                    on_stream_start=_start_raw_stream if want_sse else None,
                    on_stream_chunk=_write_raw_chunk if want_sse else None,
                )
            except _UpstreamProxyStatusError as exc:
                if stream_started["sent"]:
                    return
                extra_err = {
                    "X-Sandrune-Node": _sanitize_text(exc.node, 64),
                    "X-Sandrune-Call-Id": _sanitize_text(exc.call_id, 48),
                    "X-Sandrune-Link": _sanitize_text(exc.link_mode, 24),
                }
                if exc.failover:
                    extra_err["X-Sandrune-Failover"] = _sanitize_text(exc.failover, 96)
                self._send_bytes(exc.status, exc.body, content_type=exc.content_type, extra=extra_err)
                return
            except RuntimeError as exc:
                if not stream_started["sent"]:
                    self._send_json(503, {"error": _sanitize_text(exc, 160)})
                return
            if want_sse:
                return
            extra = {
                "X-Sandrune-Node": _sanitize_text(res["node"], 64),
                "X-Sandrune-Call-Id": _sanitize_text(res["call_id"], 48),
                "X-Sandrune-Link": _sanitize_text(res["link_mode"], 24),
            }
            if res.get("failover"):
                extra["X-Sandrune-Failover"] = _sanitize_text(res["failover"], 96)
            ctype = res.get("content_type") or "application/json; charset=utf-8"
            self._send_bytes(200, res["body"], content_type=ctype, extra=extra)
            return
        if path == "/api/show":
            model_name = str(body.get("model") or body.get("name") or "").strip()
            if not model_name:
                self._send_json(400, {"error": "model is required"})
                return
            topo = srv.get_topology()
            known_models: set[str] = set()
            for n in topo["nodes"]:
                if n["role"] == "serving" and n["online"]:
                    for m in n.get("models") or []:
                        known_models.add(str(m))
                    if n.get("active_model"):
                        known_models.add(str(n["active_model"]))
            if model_name not in known_models:
                self._send_json(404, {"error": f"model '{_sanitize_text(model_name, 80)}' not found"})
                return
            self._send_json(200, ollama_compat.build_show_response(model_name))
            return
        if path in ("/api/embed", "/api/embeddings"):
            try:
                oai_req = ollama_compat.ollama_embed_to_openai_request(body)
            except ValueError as exc:
                self._send_json(400, {"error": _sanitize_text(exc, 120)})
                return
            topo = srv.get_topology()
            route = _read_hdr(self.headers, _HDR_ROUTE, _LEGACY_HDR_ROUTE) or "auto"
            prio = normalize_priority(_read_hdr(self.headers, _HDR_PRIORITY, _LEGACY_HDR_PRIORITY))
            client = _read_hdr(self.headers, _HDR_CLIENT, _LEGACY_HDR_CLIENT) or "ollama-compat"
            try:
                res = srv.router.embeddings_routed(
                    nodes=topo["nodes"],
                    body=oai_req,
                    route=route,
                    priority=prio,
                    client=client,
                )
                parsed_emb = json.loads(res["body"].decode("utf-8"))
            except (RuntimeError, ValueError) as exc:
                self._send_json(503, {"error": _sanitize_text(exc, 160)})
                return
            out_obj = ollama_compat.openai_embed_to_ollama_response(
                parsed_emb,
                model=res["model"],
                legacy=(path == "/api/embeddings"),
            )
            self._send_json(200, out_obj)
            return
        if path in ("/api/chat", "/api/generate"):
            is_gen = path == "/api/generate"
            try:
                oai_req = (
                    ollama_compat.ollama_generate_to_openai_request(body)
                    if is_gen
                    else ollama_compat.ollama_chat_to_openai_request(body)
                )
            except ValueError as exc:
                self._send_json(400, {"error": _sanitize_text(exc, 120)})
                return
            topo = srv.get_topology()
            policy_hdrs_o: dict[str, str] = {}
            if srv.policy_router is not None:
                oai_req, policy_hdrs_o, req_model_o = srv.policy_router.prepare_request(path, oai_req, topo["nodes"])
                if req_model_o:
                    oai_req["model"] = req_model_o
            route = _read_hdr(self.headers, _HDR_ROUTE, _LEGACY_HDR_ROUTE) or "auto"
            prio = normalize_priority(_read_hdr(self.headers, _HDR_PRIORITY, _LEGACY_HDR_PRIORITY))
            client = _read_hdr(self.headers, _HDR_CLIENT, _LEGACY_HDR_CLIENT) or "ollama-compat"
            want_stream = bool(oai_req.get("stream", True))
            req_model = str(oai_req.get("model") or "local")
            if want_stream:
                stream_state = {"sent": False}
                ollama_stream_tcs: dict[int, dict[str, Any]] = {}

                def _ensure_ndjson_headers() -> None:
                    if stream_state["sent"]:
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Cache-Control", "no-store")
                    for hk, hv in policy_hdrs_o.items():
                        self.send_header(_sanitize_text(hk, 64), _sanitize_text(hv, 160))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    stream_state["sent"] = True

                def _emit_ollama(delta: dict[str, Any]) -> None:
                    if isinstance(delta.get("tool_calls"), list) and delta["tool_calls"]:
                        _assemble_tool_call_delta(ollama_stream_tcs, delta["tool_calls"])
                    emit_delta = {k: v for k, v in delta.items() if k != "tool_calls"}
                    if not emit_delta.get("content") and not emit_delta.get("reasoning_content"):
                        return
                    _ensure_ndjson_headers()
                    sse_line = "data: " + json.dumps({"model": req_model, "choices": [{"index": 0, "delta": emit_delta}]})
                    nd = ollama_compat.openai_sse_line_to_ollama_ndjson(sse_line, model=req_model, is_generate=is_gen)
                    if nd:
                        self.wfile.write(nd)
                        self.wfile.flush()

                try:
                    stream_res = srv.router.stream_chat_routed(
                        nodes=topo["nodes"],
                        body=oai_req,
                        route=route,
                        priority=prio,
                        client=client,
                        on_event=_emit_ollama,
                    )
                except RuntimeError as exc:
                    if not stream_state["sent"]:
                        self._send_json(503, {"error": _sanitize_text(exc, 160)})
                        return
                    return
                except OSError:
                    if not stream_state["sent"]:
                        self._send_json(503, {"error": "stream_failed"})
                    return
                if stream_res.get("client_disconnected"):
                    return
                _ensure_ndjson_headers()
                if ollama_stream_tcs and not is_gen:
                    assembled_list = [ollama_stream_tcs[k] for k in sorted(ollama_stream_tcs)]
                    tc_sse = "data: " + json.dumps({
                        "model": str(stream_res.get("model") or req_model),
                        "choices": [{"index": 0, "delta": {"tool_calls": assembled_list}}],
                    })
                    tc_nd = ollama_compat.openai_sse_line_to_ollama_ndjson(
                        tc_sse,
                        model=str(stream_res.get("model") or req_model),
                        is_generate=False,
                    )
                    if tc_nd:
                        try:
                            self.wfile.write(tc_nd)
                            self.wfile.flush()
                        except OSError:
                            pass
                done_nd = ollama_compat.openai_sse_line_to_ollama_ndjson(
                    "data: [DONE]",
                    model=str(stream_res.get("model") or req_model),
                    is_generate=is_gen,
                    done_reason=str(stream_res.get("finish_reason") or "stop"),
                )
                if done_nd:
                    try:
                        self.wfile.write(done_nd)
                        self.wfile.flush()
                    except OSError:
                        pass
                return
            collected_tc_by_idx: dict[int, dict[str, Any]] = {}
            collected_content: list[str] = []
            collected_reasoning: list[str] = []

            def _collect_tc(delta: dict[str, Any]) -> None:
                if delta.get("content"):
                    collected_content.append(str(delta["content"]))
                if delta.get("reasoning_content"):
                    collected_reasoning.append(str(delta["reasoning_content"]))
                raw_tcs = delta.get("tool_calls")
                if not isinstance(raw_tcs, list):
                    return
                for pos, tc in enumerate(raw_tcs):
                    if not isinstance(tc, dict):
                        continue
                    idx = tc.get("index") if isinstance(tc.get("index"), int) else pos
                    slot = collected_tc_by_idx.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        slot["id"] = str(tc["id"])
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    if fn.get("name"):
                        slot["function"]["name"] += str(fn["name"])
                    if fn.get("arguments") is not None:
                        if isinstance(fn["arguments"], dict):
                            slot["function"]["arguments"] = fn["arguments"]
                        else:
                            slot["function"]["arguments"] = str(slot["function"]["arguments"]) + str(fn["arguments"])

            try:
                res = srv.router.stream_chat_routed(
                    nodes=topo["nodes"],
                    body=oai_req,
                    route=route,
                    priority=prio,
                    client=client,
                    on_event=_collect_tc,
                )
            except RuntimeError as exc:
                self._send_json(503, {"error": _sanitize_text(exc, 160)})
                return
            full_content = res.get("content") or "".join(collected_content)
            full_reasoning = res.get("reasoning_content") or "".join(collected_reasoning)
            msg_payload: dict[str, Any] = {
                "role": "assistant",
                "content": full_content,
            }
            if full_reasoning:
                msg_payload["reasoning_content"] = full_reasoning
            if collected_tc_by_idx:
                msg_payload["tool_calls"] = [collected_tc_by_idx[k] for k in sorted(collected_tc_by_idx)]
            oai_obj = {
                "model": res["model"],
                "choices": [{
                    "index": 0,
                    "message": msg_payload,
                    "finish_reason": res["finish_reason"] or ("tool_calls" if collected_tc_by_idx else "stop"),
                }],
                "usage": res["usage"],
            }
            self._send_json(
                200,
                ollama_compat.openai_chat_to_ollama_response(oai_obj, model=res["model"], is_generate=is_gen),
                extra=policy_hdrs_o,
            )
            return
        self._send_json(404, {"error": "not_found"})


def serve_router(
    *,
    host: str = "127.0.0.1",
    port: int = ROUTER_DEFAULT_PORT,
    auth_token: str | None = None,
    tailnet_only: bool = False,
    advertise_mdns: bool = True,
    routing_policy_path: str | Path | None = None,
) -> int:
    canon_host = mesh.resolve_bind_host_ip(host, tailnet_only=tailnet_only)
    tok = auth_token
    if tailnet_only and not tok:
        tok = mesh.generate_share_token()
        print(f"Generated SandRunes router bearer token: {tok}", file=sys.stderr)
    router = MeshRouter(control_state_path=Path.home() / ".config" / "sandrune" / "mesh_control.json")
    httpd = SandruneRouterHTTPServer(
        (canon_host, int(port)),
        router,
        auth_token=tok,
        tailnet_only=tailnet_only,
        routing_policy_path=routing_policy_path,
    )
    bound_h, bound_p = httpd.server_address[:2]
    advertiser: mesh.MeshAdvertiser | None = None
    if advertise_mdns:
        try:
            ts_ip = mesh.detect_local_tailnet_ip()
            advertiser = mesh.MeshAdvertiser(
                port=int(bound_p),
                node_name=None,
                gpu="fleet-router",
                model="sandrunes-router",
                scope="tailnet" if (tailnet_only or ts_ip) else "lan",
                auth_required=bool(tok),
                tailnet_ip=ts_ip,
                extra_txt={"role": "router", "hub": "1"},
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
