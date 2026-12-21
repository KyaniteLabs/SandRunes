"""KE-05 shape-specialized autotune database (sandrune.autotune_db_ke05.v1).

Persistent, fail-closed store of ABBA-verified winning kernel configs keyed by the
full execution identity ``(gpu_vendor, device_id, driver_version, op, quant, m, n, k,
kv_type)``. Only ``WIN`` verdicts (the roofline_ceiling ``PASS_WIN`` equivalent is
accepted as an alias) are promotable: recordings carrying ``LOSS`` / ``NOISE`` /
``INCONCLUSIVE`` (or their ``evaluate_abba_dominance`` spellings ``FAIL_REGRESSION`` /
``HOLD_NO_DOMINANCE`` / ``BLOCKED_QUALITY`` / ``REGRESSION`` / ``NEUTRAL``), unknown
verdict tokens, or non-finite / non-positive timings are refused, and an existing
entry is only replaced when the new candidate is strictly faster.

Lookups are deterministic: exact key first, with an optional bounded shape-bucket
fallback (power-of-two buckets, per-dimension exponent distance capped) that never
crosses the ``(gpu_vendor, device_id, driver_version, op, quant, kv_type)``
identity boundary. Persistence is crash-atomic (``<path>.tmp.<pid>.<seq>`` +
fsync + ``os.replace``) and corrupt files fail closed on load; an explicit
``recover=True`` quarantines the file instead.

Minimal CLI (kept out of ``cli.py`` to avoid merge conflicts with in-flight PRs):

    python3 -m tools.sandrune.evolve.autotune_db db-record [...]
    python3 -m tools.sandrune.evolve.autotune_db db-lookup [...]
    python3 -m tools.sandrune.evolve.autotune_db db-export [...]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .bootstrap import (
    _assert_all_finite_json,
    _is_valid_sha256_hex,
    _reject_json_constant,
    canonical_json_dumps,
)

AUTOTUNE_DB_SCHEMA = "sandrune.autotune_db_ke05.v1"

#: The only verdict that promotes a candidate into the database.
ABBA_VERDICT_WIN = "WIN"

#: Known verdict tokens mapped onto the canonical KE-05 vocabulary. Sources: this
#: module's own LOSS/NOISE/INCONCLUSIVE set plus the verdicts emitted by
#: ``tools/sandrune/roofline_ceiling.py`` (``evaluate_abba_dominance`` /
#: ``abba_receipt_verdict``) and its per-metric statuses.
_VERDICT_ALIASES: Dict[str, str] = {
    "WIN": "WIN",
    "PASS_WIN": "WIN",
    "LOSS": "LOSS",
    "FAIL_REGRESSION": "LOSS",
    "BLOCKED_QUALITY": "LOSS",
    "REGRESSION": "LOSS",
    "NOISE": "NOISE",
    "INCONCLUSIVE": "INCONCLUSIVE",
    "HOLD_NO_DOMINANCE": "INCONCLUSIVE",
    "NEUTRAL": "INCONCLUSIVE",
}

IDENTITY_FIELDS: Tuple[str, ...] = ("gpu_vendor", "device_id", "driver_version", "op", "quant", "kv_type")
SHAPE_FIELDS: Tuple[str, ...] = ("m", "n", "k")
KEY_FIELDS: Tuple[str, ...] = IDENTITY_FIELDS + SHAPE_FIELDS

_DEFAULT_BUCKET_DISTANCE = 2
_TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


class AutotuneDBError(ValueError):
    """Fail-closed error for an invalid recording, lookup, or database payload."""


class AutotuneDBCorruptError(AutotuneDBError):
    """The database file exists but cannot be trusted (corrupt or invalid)."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _has_control_chars(val: str) -> bool:
    return any(ord(c) < 0x20 or ord(c) == 0x7F for c in val)


def _strict_key_str(val: Any, name: str) -> str:
    if type(val) is not str:
        raise AutotuneDBError(f"{name} must be a str, got {type(val).__name__}")
    if _has_control_chars(val):
        raise AutotuneDBError(f"{name} must not contain control characters")
    stripped = val.strip()
    if not stripped:
        raise AutotuneDBError(f"{name} must be a non-empty str")
    return stripped


def _strict_positive_int(val: Any, name: str) -> int:
    if type(val) is not int:
        raise AutotuneDBError(f"{name} must be an int, got {type(val).__name__}")
    if val <= 0:
        raise AutotuneDBError(f"{name} must be > 0, got {val}")
    return val


def _strict_positive_float(val: Any, name: str) -> float:
    if type(val) not in (int, float):
        raise AutotuneDBError(f"{name} must be int or float, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise AutotuneDBError(f"{name} must be finite, got {val!r}")
    if fval <= 0.0:
        raise AutotuneDBError(f"{name} must be > 0, got {val!r}")
    return fval


def _strict_optional_positive_float(val: Any, name: str) -> Optional[float]:
    if val is None:
        return None
    return _strict_positive_float(val, name)


def canonical_abba_verdict(raw: Any) -> str:
    """Canonicalize a verdict token; unknown tokens fail closed."""
    if type(raw) is not str:
        raise AutotuneDBError(f"verdict must be a str, got {type(raw).__name__}")
    canonical = _VERDICT_ALIASES.get(raw)
    if canonical is None:
        raise AutotuneDBError(
            f"unknown ABBA verdict {raw!r}; expected one of {', '.join(sorted(_VERDICT_ALIASES))}"
        )
    return canonical


def db_key(
    gpu_vendor: str,
    device_id: str,
    driver_version: str,
    op: str,
    quant: str,
    m: int,
    n: int,
    k: int,
    kv_type: str,
) -> str:
    """Deterministic collision-safe string key for the nine-field identity."""
    identity = {
        "gpu_vendor": _strict_key_str(gpu_vendor, "gpu_vendor"),
        "device_id": _strict_key_str(device_id, "device_id"),
        "driver_version": _strict_key_str(driver_version, "driver_version"),
        "op": _strict_key_str(op, "op"),
        "quant": _strict_key_str(quant, "quant"),
        "kv_type": _strict_key_str(kv_type, "kv_type"),
        "m": _strict_positive_int(m, "m"),
        "n": _strict_positive_int(n, "n"),
        "k": _strict_positive_int(k, "k"),
    }
    return json.dumps([identity[f] for f in KEY_FIELDS], separators=(",", ":"), ensure_ascii=True)


_CONFIG_SCALARS = (str, int, float, bool)


def _validate_config_value(val: Any, path: str, seen: set[int]) -> None:
    if type(val) in _CONFIG_SCALARS:
        return
    if isinstance(val, list):
        oid = id(val)
        if oid in seen:
            raise AutotuneDBError(f"{path} contains a circular reference")
        seen.add(oid)
        try:
            for idx, item in enumerate(val):
                _validate_config_value(item, f"{path}[{idx}]", seen)
        finally:
            seen.remove(oid)
        return
    if isinstance(val, dict):
        oid = id(val)
        if oid in seen:
            raise AutotuneDBError(f"{path} contains a circular reference")
        seen.add(oid)
        try:
            for ckey, cval in val.items():
                if type(ckey) is not str or not ckey.strip():
                    raise AutotuneDBError(f"{path} keys must be non-empty strings")
                _validate_config_value(cval, f"{path}.{ckey}", seen)
        finally:
            seen.remove(oid)
        return
    raise AutotuneDBError(f"{path} must be a JSON scalar, list, or object, got {type(val).__name__}")


def _validate_config(config: Any) -> Dict[str, Any]:
    if not isinstance(config, dict):
        raise AutotuneDBError(f"config must be an object, got {type(config).__name__}")
    if not config:
        raise AutotuneDBError("config must not be empty")
    seen: set[int] = {id(config)}
    for ckey, cval in config.items():
        if type(ckey) is not str or not ckey.strip():
            raise AutotuneDBError("config keys must be non-empty strings")
        _validate_config_value(cval, f"config.{ckey}", seen)
    env = config.get("env_overrides")
    if env is not None:
        if not isinstance(env, dict):
            raise AutotuneDBError("config.env_overrides must be an object of string values")
        for ekey, eval_ in env.items():
            if type(ekey) is not str or not ekey.strip():
                raise AutotuneDBError("config.env_overrides keys must be non-empty strings")
            if "=" in ekey or _has_control_chars(ekey):
                raise AutotuneDBError(f"invalid env key {ekey!r}")
            if type(eval_) is not str:
                raise AutotuneDBError(f"config.env_overrides[{ekey!r}] must be a str, got {type(eval_).__name__}")
            if _has_control_chars(eval_):
                raise AutotuneDBError(f"config.env_overrides[{ekey!r}] must not contain control characters")
    try:
        _assert_all_finite_json(config, "config")
    except AutotuneDBError:
        raise
    except ValueError as exc:
        raise AutotuneDBError(str(exc)) from exc
    return copy.deepcopy(dict(config))


def _validate_timestamp(val: Any, name: str) -> str:
    if type(val) is not str or _TIMESTAMP_RE.fullmatch(val) is None:
        raise AutotuneDBError(f"{name} must match YYYY-MM-DDTHH:MM:SSZ, got {val!r}")
    try:
        datetime.strptime(val, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise AutotuneDBError(f"{name} is not a valid UTC timestamp, got {val!r}") from exc
    return val


def _build_entry(
    *,
    gpu_vendor: str,
    device_id: str,
    driver_version: str,
    op: str,
    quant: str,
    m: int,
    n: int,
    k: int,
    kv_type: str,
    config: Mapping[str, Any],
    baseline_us: float,
    candidate_us: float,
    verdict: str,
    receipt_sha256: str,
    commit: str,
    baseline_t_s: Optional[float] = None,
    candidate_t_s: Optional[float] = None,
    recorded_at: Optional[str] = None,
) -> Dict[str, Any]:
    key_obj = {
        "gpu_vendor": _strict_key_str(gpu_vendor, "gpu_vendor"),
        "device_id": _strict_key_str(device_id, "device_id"),
        "driver_version": _strict_key_str(driver_version, "driver_version"),
        "op": _strict_key_str(op, "op"),
        "quant": _strict_key_str(quant, "quant"),
        "kv_type": _strict_key_str(kv_type, "kv_type"),
        "m": _strict_positive_int(m, "m"),
        "n": _strict_positive_int(n, "n"),
        "k": _strict_positive_int(k, "k"),
    }
    canonical = canonical_abba_verdict(verdict)
    if canonical != ABBA_VERDICT_WIN:
        raise AutotuneDBError(
            f"refusing to record non-promotable verdict {verdict!r} (canonical {canonical!r}); "
            f"only {ABBA_VERDICT_WIN} entries may be stored"
        )
    sha = receipt_sha256.strip().lower() if type(receipt_sha256) is str else receipt_sha256
    if not _is_valid_sha256_hex(sha):
        raise AutotuneDBError("receipt_sha256 must be a 64-char lowercase hex string")
    b_us = _strict_positive_float(baseline_us, "baseline_us")
    c_us = _strict_positive_float(candidate_us, "candidate_us")
    if c_us >= b_us:
        raise AutotuneDBError("WIN entry must have candidate_us < baseline_us")
    safe_config = _validate_config(config if type(config) is dict else (dict(config) if isinstance(config, Mapping) else config))
    entry: Dict[str, Any] = {
        "key": key_obj,
        "config": safe_config,
        "verdict": canonical,
        "baseline_us": b_us,
        "candidate_us": c_us,
        "baseline_t_s": _strict_optional_positive_float(baseline_t_s, "baseline_t_s"),
        "candidate_t_s": _strict_optional_positive_float(candidate_t_s, "candidate_t_s"),
        "speedup_pct": round((b_us - c_us) / b_us * 100.0, 3),
        "receipt_sha256": sha,
        "commit": _strict_key_str(commit, "commit"),
        "recorded_at": _validate_timestamp(recorded_at if recorded_at is not None else _utc_now(), "recorded_at"),
    }
    _assert_all_finite_json(entry, "entry")
    return entry


def _entry_from_stored(raw: Any) -> Dict[str, Any]:
    """Re-validate one stored entry, failing closed on tampered payloads."""
    if not isinstance(raw, dict):
        raise AutotuneDBError(f"entry must be an object, got {type(raw).__name__}")
    key_obj = raw.get("key")
    if not isinstance(key_obj, dict):
        raise AutotuneDBError("entry.key must be an object")
    missing = [f for f in KEY_FIELDS if f not in key_obj]
    if missing:
        raise AutotuneDBError(f"entry.key missing fields: {', '.join(missing)}")
    for f in ("verdict", "baseline_us", "candidate_us", "receipt_sha256", "commit", "recorded_at", "config"):
        if f not in raw:
            raise AutotuneDBError(f"entry missing field {f!r}")
    return _build_entry(
        gpu_vendor=key_obj["gpu_vendor"],
        device_id=key_obj["device_id"],
        driver_version=key_obj["driver_version"],
        op=key_obj["op"],
        quant=key_obj["quant"],
        m=key_obj["m"],
        n=key_obj["n"],
        k=key_obj["k"],
        kv_type=key_obj["kv_type"],
        config=raw["config"],
        baseline_us=raw["baseline_us"],
        candidate_us=raw["candidate_us"],
        verdict=raw["verdict"],
        receipt_sha256=raw["receipt_sha256"],
        commit=raw["commit"],
        baseline_t_s=raw.get("baseline_t_s"),
        candidate_t_s=raw.get("candidate_t_s"),
        recorded_at=raw["recorded_at"],
    )


def _shape_exponent(value: int) -> int:
    return value.bit_length() - 1


def _validate_query(query: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(query, Mapping):
        raise AutotuneDBError(f"query must be a mapping, got {type(query).__name__}")
    missing = [f for f in KEY_FIELDS if f not in query]
    if missing:
        raise AutotuneDBError(f"query missing fields: {', '.join(missing)}")
    out: Dict[str, Any] = {}
    for f in IDENTITY_FIELDS:
        out[f] = _strict_key_str(query[f], f)
    for f in SHAPE_FIELDS:
        out[f] = _strict_positive_int(query[f], f)
    return out


class ShapeSpecializedAutotuneDB:
    """Persistent ABBA-verified autotune database (sandrune.autotune_db_ke05.v1)."""

    SCHEMA = AUTOTUNE_DB_SCHEMA

    def __init__(self, path: Path | str, *, recover: bool = False) -> None:
        self.path = Path(path)
        self._entries: Dict[str, Dict[str, Any]] = {}
        self._save_seq = 0
        if self.path.is_symlink():
            raise AutotuneDBCorruptError(f"{self.path}: refusing symlink database path")
        if self.path.exists() and not self.path.is_file():
            raise AutotuneDBCorruptError(f"{self.path}: database path is not a regular file")
        if not self.path.exists():
            return
        try:
            text = self.path.read_text(encoding="utf-8")
            raw = json.loads(text, parse_constant=_reject_json_constant)
            self._entries = self._validate_payload(raw)
        except AutotuneDBError as exc:
            if not recover:
                raise AutotuneDBCorruptError(f"{self.path}: {exc}") from exc
            self._quarantine_corrupt()
        except (json.JSONDecodeError, ValueError, OSError) as exc:
            if not recover:
                raise AutotuneDBCorruptError(f"{self.path}: corrupt autotune database: {exc}") from exc
            self._quarantine_corrupt()

    def _quarantine_corrupt(self) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        quarantine = self.path.with_name(f"{self.path.name}.corrupt.{os.getpid()}.{stamp}.{secrets.token_hex(4)}")
        os.replace(self.path, quarantine)
        self._entries = {}

    @staticmethod
    def _validate_payload(raw: Any) -> Dict[str, Dict[str, Any]]:
        if not isinstance(raw, dict):
            raise AutotuneDBError(f"database payload must be an object, got {type(raw).__name__}")
        if raw.get("schema") != AUTOTUNE_DB_SCHEMA:
            raise AutotuneDBError(f"schema mismatch: expected {AUTOTUNE_DB_SCHEMA!r}, got {raw.get('schema')!r}")
        entries = raw.get("entries")
        if not isinstance(entries, dict):
            raise AutotuneDBError("database payload 'entries' must be an object")
        out: Dict[str, Dict[str, Any]] = {}
        for key, ent in entries.items():
            rebuilt = _entry_from_stored(ent)
            expected = db_key(**rebuilt["key"])
            if key != expected:
                raise AutotuneDBError(f"entry key mismatch: stored {key!r} vs canonical {expected!r}")
            out[key] = rebuilt
        return out

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def keys(self) -> Tuple[str, ...]:
        return tuple(sorted(self._entries))

    def entry(self, key: str) -> Optional[Dict[str, Any]]:
        found = self._entries.get(key)
        return copy.deepcopy(found) if found is not None else None

    def record(self, **kwargs: Any) -> Dict[str, Any]:
        """Record one WIN-verified candidate; dominance replaces strictly faster winners only."""
        entry = _build_entry(**kwargs)
        key = db_key(**entry["key"])
        previous = self._entries.get(key)
        if previous is None:
            action = "created"
            self._entries[key] = entry
        elif float(entry["candidate_us"]) < float(previous["candidate_us"]):
            action = "replaced"
            self._entries[key] = entry
        else:
            action = "kept"
        return {
            "action": action,
            "key": key,
            "entry": copy.deepcopy(self._entries[key]),
            "previous": copy.deepcopy(previous),
        }

    def record_seed_candidate(
        self,
        candidate: Mapping[str, Any],
        *,
        baseline_us: float,
        candidate_us: float,
        verdict: str,
        receipt_sha256: str,
        commit: str,
        baseline_t_s: Optional[float] = None,
        candidate_t_s: Optional[float] = None,
        recorded_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Bridge helper for QT-07 seed candidates; strictly enforces ABBA WIN."""
        if not isinstance(candidate, Mapping):
            raise AutotuneDBError(f"candidate must be a mapping, got {type(candidate).__name__}")
        key = candidate.get("key")
        config = candidate.get("config")
        if not isinstance(key, Mapping):
            raise AutotuneDBError("candidate.key must be a mapping")
        if not isinstance(config, Mapping):
            raise AutotuneDBError("candidate.config must be a mapping")
        missing = [f for f in KEY_FIELDS if f not in key]
        if missing:
            raise AutotuneDBError(f"candidate.key missing fields: {', '.join(missing)}")
        return self.record(
            gpu_vendor=key["gpu_vendor"],
            device_id=key["device_id"],
            driver_version=key["driver_version"],
            op=key["op"],
            quant=key["quant"],
            kv_type=key["kv_type"],
            m=key["m"],
            n=key["n"],
            k=key["k"],
            config=dict(config),
            baseline_us=baseline_us,
            candidate_us=candidate_us,
            verdict=verdict,
            receipt_sha256=receipt_sha256,
            commit=commit,
            baseline_t_s=baseline_t_s,
            candidate_t_s=candidate_t_s,
            recorded_at=recorded_at,
        )

    def lookup(
        self,
        query: Mapping[str, Any],
        *,
        allow_nearest: bool = False,
        max_bucket_distance: int = _DEFAULT_BUCKET_DISTANCE,
    ) -> Dict[str, Any]:
        """Deterministic exact-first lookup with optional bounded shape-bucket fallback."""
        q = _validate_query(query)
        if type(max_bucket_distance) is not int or max_bucket_distance < 0:
            raise AutotuneDBError(f"max_bucket_distance must be a non-negative int, got {max_bucket_distance!r}")
        exact_key = db_key(**q)
        exact = self._entries.get(exact_key)
        if exact is not None:
            return {"status": "hit", "match": "exact", "bucket_distance": 0, "entry": copy.deepcopy(exact)}
        miss: Dict[str, Any] = {"status": "miss", "match": None, "bucket_distance": None, "entry": None}
        if not allow_nearest:
            return miss
        identity = tuple(q[f] for f in IDENTITY_FIELDS)
        q_exp = tuple(_shape_exponent(q[f]) for f in SHAPE_FIELDS)
        best: Optional[Tuple[Tuple[int, int, int, int, str], Dict[str, Any], int]] = None
        for cand_key, cand in sorted(self._entries.items()):
            ck = cand["key"]
            if tuple(ck[f] for f in IDENTITY_FIELDS) != identity:
                continue
            total = 0
            ok = True
            for idx, f in enumerate(SHAPE_FIELDS):
                dist = abs(_shape_exponent(ck[f]) - q_exp[idx])
                if dist > max_bucket_distance:
                    ok = False
                    break
                total += dist
            if not ok:
                continue
            rank = (total, ck["m"], ck["n"], ck["k"], cand_key)
            if best is None or rank < best[0]:
                best = (rank, cand, total)
        if best is None:
            return miss
        return {
            "status": "hit",
            "match": "nearest",
            "bucket_distance": best[2],
            "entry": copy.deepcopy(best[1]),
        }

    def export_env_overrides(
        self,
        query: Mapping[str, Any],
        *,
        allow_nearest: bool = False,
        max_bucket_distance: int = _DEFAULT_BUCKET_DISTANCE,
    ) -> Dict[str, str]:
        """Deterministic sorted env dict for runtime replay; empty on miss."""
        res = self.lookup(query, allow_nearest=allow_nearest, max_bucket_distance=max_bucket_distance)
        if res["status"] != "hit":
            return {}
        env = res["entry"]["config"].get("env_overrides") or {}
        return {str(ekey): str(eval_) for ekey, eval_ in sorted(env.items())}

    def save(self) -> Path:
        """Crash-atomic persist: O_NOFOLLOW|O_EXCL tmp file + fsync + os.replace (+ best-effort dir fsync)."""
        if self.path.is_symlink():
            raise AutotuneDBError(f"{self.path}: refusing to save to symlink")
        if self.path.exists() and not self.path.is_file():
            raise AutotuneDBError(f"{self.path}: refusing to save to non-file path")
        payload = {"schema": AUTOTUNE_DB_SCHEMA, "entries": self._entries}
        text = canonical_json_dumps(payload, indent=2) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._save_seq += 1
        tmp = self.path.with_name(f"{self.path.name}.tmp.{os.getpid()}.{self._save_seq}.{secrets.token_hex(6)}")
        fd: Optional[int] = None
        created = False
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            created = True
            fh = os.fdopen(fd, "w", encoding="ascii", newline="\n")
            fd = None
            with fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if created:
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise
        try:
            dir_fd = os.open(str(self.path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
        return self.path


# --- Minimal CLI (db-record / db-lookup / db-export) ---------------------------------


def _add_query_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--db", required=True, help="Path to the autotune database JSON file")
    sp.add_argument("--gpu-vendor", required=True)
    sp.add_argument("--device-id", required=True)
    sp.add_argument("--driver-version", required=True)
    sp.add_argument("--op", required=True)
    sp.add_argument("--quant", required=True)
    sp.add_argument("--kv-type", default="none")
    sp.add_argument("--m", type=int, required=True)
    sp.add_argument("--n", type=int, required=True)
    sp.add_argument("--k", type=int, required=True)


def _query_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "gpu_vendor": args.gpu_vendor,
        "device_id": args.device_id,
        "driver_version": args.driver_version,
        "op": args.op,
        "quant": args.quant,
        "kv_type": args.kv_type,
        "m": args.m,
        "n": args.n,
        "k": args.k,
    }


def _open_db(path_str: str) -> ShapeSpecializedAutotuneDB:
    return ShapeSpecializedAutotuneDB(Path(path_str))


def _cmd_db_record(args: argparse.Namespace) -> int:
    config = json.loads(args.config, parse_constant=_reject_json_constant)
    db = _open_db(args.db)
    result = db.record(
        **_query_from_args(args),
        config=config,
        baseline_us=args.baseline_us,
        candidate_us=args.candidate_us,
        verdict=args.verdict,
        receipt_sha256=args.receipt_sha256,
        commit=args.commit,
        baseline_t_s=args.baseline_t_s,
        candidate_t_s=args.candidate_t_s,
        recorded_at=args.recorded_at,
    )
    db.save()
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


def _cmd_db_lookup(args: argparse.Namespace) -> int:
    db = _open_db(args.db)
    res = db.lookup(_query_from_args(args), allow_nearest=args.allow_nearest, max_bucket_distance=args.max_bucket_distance)
    print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
    return 0 if res["status"] == "hit" else 1


def _cmd_db_export(args: argparse.Namespace) -> int:
    db = _open_db(args.db)
    res = db.lookup(_query_from_args(args), allow_nearest=args.allow_nearest, max_bucket_distance=args.max_bucket_distance)
    if res["status"] != "hit":
        print(json.dumps({"status": "miss", "env_overrides": {}}, indent=2, sort_keys=True))
        return 1
    env = db.export_env_overrides(_query_from_args(args), allow_nearest=args.allow_nearest, max_bucket_distance=args.max_bucket_distance)
    print(json.dumps({"status": "hit", "match": res["match"], "env_overrides": env}, indent=2, sort_keys=True, allow_nan=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m tools.sandrune.evolve.autotune_db",
        description="KE-05 shape-specialized autotune database (sandrune.autotune_db_ke05.v1)",
    )
    sub = p.add_subparsers(dest="subcommand", required=True)

    sp_rec = sub.add_parser("db-record", help="Record one ABBA WIN entry (dominance replaces strictly faster only)")
    _add_query_args(sp_rec)
    sp_rec.add_argument("--config", required=True, help="Winning tile/kernel config as a JSON object string")
    sp_rec.add_argument("--baseline-us", type=float, required=True)
    sp_rec.add_argument("--candidate-us", type=float, required=True)
    sp_rec.add_argument("--verdict", default=ABBA_VERDICT_WIN, help=f"ABBA verdict (only {ABBA_VERDICT_WIN} promotes)")
    sp_rec.add_argument("--baseline-t-s", type=float, default=None)
    sp_rec.add_argument("--candidate-t-s", type=float, default=None)
    sp_rec.add_argument("--receipt-sha256", required=True)
    sp_rec.add_argument("--commit", required=True)
    sp_rec.add_argument("--recorded-at", default=None, help="UTC timestamp YYYY-MM-DDTHH:MM:SSZ (default: now)")
    sp_rec.set_defaults(func=_cmd_db_record)

    sp_lu = sub.add_parser("db-lookup", help="Deterministic exact-first lookup (exit 1 on miss)")
    _add_query_args(sp_lu)
    sp_lu.add_argument("--allow-nearest", action="store_true", help="Enable bounded shape-bucket fallback")
    sp_lu.add_argument("--max-bucket-distance", type=int, default=_DEFAULT_BUCKET_DISTANCE)
    sp_lu.set_defaults(func=_cmd_db_lookup)

    sp_ex = sub.add_parser("db-export", help="Export deterministic sorted env_overrides for replay")
    _add_query_args(sp_ex)
    sp_ex.add_argument("--allow-nearest", action="store_true", help="Enable bounded shape-bucket fallback")
    sp_ex.add_argument("--max-bucket-distance", type=int, default=_DEFAULT_BUCKET_DISTANCE)
    sp_ex.set_defaults(func=_cmd_db_export)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (AutotuneDBError, ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
