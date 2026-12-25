"""KE-05 shape-specialized autotune database (sandrune.autotune_db_ke05.v1)."""
from __future__ import annotations

import argparse, copy, json, math, os, re, secrets, sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .bootstrap import _assert_all_finite_json, _is_valid_sha256_hex, _reject_json_constant, canonical_json_dumps

AUTOTUNE_DB_SCHEMA, ABBA_VERDICT_WIN = "sandrune.autotune_db_ke05.v1", "WIN"
_VERDICT_ALIASES: Dict[str, str] = {
    "WIN": "WIN", "PASS_WIN": "WIN", "LOSS": "LOSS", "FAIL_REGRESSION": "LOSS", "BLOCKED_QUALITY": "LOSS",
    "REGRESSION": "LOSS", "NOISE": "NOISE", "INCONCLUSIVE": "INCONCLUSIVE", "HOLD_NO_DOMINANCE": "INCONCLUSIVE", "NEUTRAL": "INCONCLUSIVE",
}
IDENTITY_FIELDS: Tuple[str, ...] = ("gpu_vendor", "device_id", "driver_version", "op", "quant", "kv_type")
SHAPE_FIELDS: Tuple[str, ...] = ("m", "n", "k")
KEY_FIELDS: Tuple[str, ...] = IDENTITY_FIELDS + SHAPE_FIELDS
_DEFAULT_BUCKET_DISTANCE, _CONFIG_SCALARS = 2, (str, int, float, bool)
_TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")

class AutotuneDBError(ValueError):
    """Fail-closed error for an invalid recording, lookup, or database payload."""

class AutotuneDBCorruptError(AutotuneDBError):
    """The database file exists but cannot be trusted (corrupt or invalid)."""

def _has_control_chars(val: str) -> bool:
    return any(ord(c) < 0x20 or ord(c) == 0x7F for c in val)

def _strict_key_str(val: Any, name: str) -> str:
    if type(val) is not str:
        raise AutotuneDBError(f"{name} must be a str, got {type(val).__name__}")
    if _has_control_chars(val):
        raise AutotuneDBError(f"{name} must not contain control characters")
    if not (s := val.strip()):
        raise AutotuneDBError(f"{name} must be a non-empty str")
    return s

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

def _extract_key_obj(src: Mapping[str, Any], label: str = "query") -> Dict[str, Any]:
    if not isinstance(src, Mapping):
        raise AutotuneDBError(f"{label} must be a mapping, got {type(src).__name__}")
    if missing := [f for f in KEY_FIELDS if f not in src]:
        raise AutotuneDBError(f"{label} missing fields: {', '.join(missing)}")
    return {**{f: _strict_key_str(src[f], f) for f in IDENTITY_FIELDS}, **{f: _strict_positive_int(src[f], f) for f in SHAPE_FIELDS}}

def canonical_abba_verdict(raw: Any) -> str:
    if type(raw) is not str:
        raise AutotuneDBError(f"verdict must be a str, got {type(raw).__name__}")
    if (canonical := _VERDICT_ALIASES.get(raw)) is None:
        raise AutotuneDBError(f"unknown ABBA verdict {raw!r}; expected one of {', '.join(sorted(_VERDICT_ALIASES))}")
    return canonical

def db_key(gpu_vendor: str, device_id: str, driver_version: str, op: str, quant: str, m: int, n: int, k: int, kv_type: str) -> str:
    ident = _extract_key_obj(dict(gpu_vendor=gpu_vendor, device_id=device_id, driver_version=driver_version, op=op, quant=quant, kv_type=kv_type, m=m, n=n, k=k))
    return json.dumps([ident[f] for f in KEY_FIELDS], separators=(",", ":"), ensure_ascii=True)

def _validate_config_value(val: Any, path: str, seen: set[int]) -> None:
    if type(val) in _CONFIG_SCALARS:
        return
    if not isinstance(val, (list, dict)):
        raise AutotuneDBError(f"{path} must be a JSON scalar, list, or object, got {type(val).__name__}")
    if (oid := id(val)) in seen:
        raise AutotuneDBError(f"{path} contains a circular reference")
    seen.add(oid)
    try:
        if isinstance(val, list):
            for idx, item in enumerate(val):
                _validate_config_value(item, f"{path}[{idx}]", seen)
        else:
            for ck, cv in val.items():
                if type(ck) is not str or not ck.strip():
                    raise AutotuneDBError(f"{path} keys must be non-empty strings")
                _validate_config_value(cv, f"{path}.{ck}", seen)
    finally:
        seen.remove(oid)

def _validate_config(config: Any) -> Dict[str, Any]:
    if not isinstance(config, dict) or not config:
        raise AutotuneDBError("config must not be empty" if isinstance(config, dict) else f"config must be an object, got {type(config).__name__}")
    _validate_config_value(config, "config", set())
    if (env := config.get("env_overrides")) is not None:
        if not isinstance(env, dict):
            raise AutotuneDBError("config.env_overrides must be an object of string values")
        for ek, ev in env.items():
            if type(ek) is not str or not ek.strip():
                raise AutotuneDBError("config.env_overrides keys must be non-empty strings")
            if "=" in ek or _has_control_chars(ek):
                raise AutotuneDBError(f"invalid env key {ek!r}")
            if type(ev) is not str:
                raise AutotuneDBError(f"config.env_overrides[{ek!r}] must be a str, got {type(ev).__name__}")
            if _has_control_chars(ev):
                raise AutotuneDBError(f"config.env_overrides[{ek!r}] must not contain control characters")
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
    *, gpu_vendor: str, device_id: str, driver_version: str, op: str, quant: str, m: int, n: int, k: int, kv_type: str,
    config: Mapping[str, Any], baseline_us: float, candidate_us: float, verdict: str, receipt_sha256: str, commit: str,
    baseline_t_s: Optional[float] = None, candidate_t_s: Optional[float] = None, recorded_at: Optional[str] = None,
) -> Dict[str, Any]:
    key_obj = _extract_key_obj(dict(gpu_vendor=gpu_vendor, device_id=device_id, driver_version=driver_version, op=op, quant=quant, kv_type=kv_type, m=m, n=n, k=k))
    canonical = canonical_abba_verdict(verdict)
    if canonical != ABBA_VERDICT_WIN:
        raise AutotuneDBError(f"refusing to record non-promotable verdict {verdict!r} (canonical {canonical!r}); only {ABBA_VERDICT_WIN} entries may be stored")
    sha = receipt_sha256.strip().lower() if type(receipt_sha256) is str else receipt_sha256
    if not _is_valid_sha256_hex(sha):
        raise AutotuneDBError("receipt_sha256 must be a 64-char lowercase hex string")
    b_us, c_us = _strict_positive_float(baseline_us, "baseline_us"), _strict_positive_float(candidate_us, "candidate_us")
    if c_us >= b_us:
        raise AutotuneDBError("WIN entry must have candidate_us < baseline_us")
    raw_cfg = config if type(config) is dict else (dict(config) if isinstance(config, Mapping) else config)
    entry: Dict[str, Any] = {
        "key": key_obj, "config": _validate_config(raw_cfg), "verdict": canonical, "baseline_us": b_us, "candidate_us": c_us,
        "baseline_t_s": None if baseline_t_s is None else _strict_positive_float(baseline_t_s, "baseline_t_s"),
        "candidate_t_s": None if candidate_t_s is None else _strict_positive_float(candidate_t_s, "candidate_t_s"),
        "speedup_pct": round((b_us - c_us) / b_us * 100.0, 3), "receipt_sha256": sha, "commit": _strict_key_str(commit, "commit"),
        "recorded_at": _validate_timestamp(recorded_at if recorded_at is not None else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "recorded_at"),
    }
    _assert_all_finite_json(entry, "entry")
    return entry

def _entry_from_stored(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise AutotuneDBError(f"entry must be an object, got {type(raw).__name__}")
    if not isinstance(key_obj := raw.get("key"), dict):
        raise AutotuneDBError("entry.key must be an object")
    if missing := [f for f in KEY_FIELDS if f not in key_obj]:
        raise AutotuneDBError(f"entry.key missing fields: {', '.join(missing)}")
    for f in ("verdict", "baseline_us", "candidate_us", "receipt_sha256", "commit", "recorded_at", "config"):
        if f not in raw:
            raise AutotuneDBError(f"entry missing field {f!r}")
    return _build_entry(**{f: key_obj[f] for f in KEY_FIELDS}, config=raw["config"], baseline_us=raw["baseline_us"], candidate_us=raw["candidate_us"], verdict=raw["verdict"], receipt_sha256=raw["receipt_sha256"], commit=raw["commit"], baseline_t_s=raw.get("baseline_t_s"), candidate_t_s=raw.get("candidate_t_s"), recorded_at=raw["recorded_at"])

class ShapeSpecializedAutotuneDB:
    """Persistent ABBA-verified autotune database (sandrune.autotune_db_ke05.v1)."""
    SCHEMA = AUTOTUNE_DB_SCHEMA

    def __init__(self, path: Path | str, *, recover: bool = False) -> None:
        self.path, self._entries, self._save_seq = Path(path), {}, 0
        if self.path.is_symlink():
            raise AutotuneDBCorruptError(f"{self.path}: refusing symlink database path")
        if self.path.exists() and not self.path.is_file():
            raise AutotuneDBCorruptError(f"{self.path}: database path is not a regular file")
        if not self.path.exists():
            return
        try:
            self._entries = self._validate_payload(json.loads(self.path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant))
        except (AutotuneDBError, json.JSONDecodeError, ValueError, OSError) as exc:
            if not recover:
                raise AutotuneDBCorruptError(f"{self.path}: {exc}" if isinstance(exc, AutotuneDBError) else f"{self.path}: corrupt autotune database: {exc}") from exc
            os.replace(self.path, self.path.with_name(f"{self.path.name}.corrupt.{os.getpid()}.{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.{secrets.token_hex(4)}"))
            self._entries = {}

    @staticmethod
    def _validate_payload(raw: Any) -> Dict[str, Dict[str, Any]]:
        if not isinstance(raw, dict):
            raise AutotuneDBError(f"database payload must be an object, got {type(raw).__name__}")
        if raw.get("schema") != AUTOTUNE_DB_SCHEMA:
            raise AutotuneDBError(f"schema mismatch: expected {AUTOTUNE_DB_SCHEMA!r}, got {raw.get('schema')!r}")
        if not isinstance(entries := raw.get("entries"), dict):
            raise AutotuneDBError("database payload 'entries' must be an object")
        out: Dict[str, Dict[str, Any]] = {}
        for key, ent in entries.items():
            rebuilt = _entry_from_stored(ent)
            if key != (expected := db_key(**rebuilt["key"])):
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
        return copy.deepcopy(found) if (found := self._entries.get(key)) is not None else None

    def record(self, **kwargs: Any) -> Dict[str, Any]:
        entry = _build_entry(**kwargs)
        key, prev = db_key(**entry["key"]), self._entries.get(db_key(**entry["key"]))
        action = "created" if prev is None else ("replaced" if float(entry["candidate_us"]) < float(prev["candidate_us"]) else "kept")
        if action != "kept":
            self._entries[key] = entry
        return {"action": action, "key": key, "entry": copy.deepcopy(self._entries[key]), "previous": copy.deepcopy(prev)}

    def record_seed_candidate(self, candidate: Mapping[str, Any], **kwargs: Any) -> Dict[str, Any]:
        if not isinstance(candidate, Mapping):
            raise AutotuneDBError(f"candidate must be a mapping, got {type(candidate).__name__}")
        key, config = candidate.get("key"), candidate.get("config")
        if not isinstance(key, Mapping) or not isinstance(config, Mapping):
            raise AutotuneDBError("candidate.key must be a mapping" if not isinstance(key, Mapping) else "candidate.config must be a mapping")
        if missing := [f for f in KEY_FIELDS if f not in key]:
            raise AutotuneDBError(f"candidate.key missing fields: {', '.join(missing)}")
        return self.record(**{f: key[f] for f in KEY_FIELDS}, config=dict(config), **kwargs)

    def lookup(self, query: Mapping[str, Any], *, allow_nearest: bool = False, max_bucket_distance: int = _DEFAULT_BUCKET_DISTANCE) -> Dict[str, Any]:
        q = _extract_key_obj(query, "query")
        if type(max_bucket_distance) is not int or max_bucket_distance < 0:
            raise AutotuneDBError(f"max_bucket_distance must be a non-negative int, got {max_bucket_distance!r}")
        if (exact := self._entries.get(db_key(**q))) is not None:
            return {"status": "hit", "match": "exact", "bucket_distance": 0, "entry": copy.deepcopy(exact)}
        miss: Dict[str, Any] = {"status": "miss", "match": None, "bucket_distance": None, "entry": None}
        if not allow_nearest:
            return miss
        ident, q_exp = tuple(q[f] for f in IDENTITY_FIELDS), tuple(q[f].bit_length() - 1 for f in SHAPE_FIELDS)
        best: Optional[Tuple[Tuple[int, int, int, int, str], Dict[str, Any], int]] = None
        for ck_str, cand in sorted(self._entries.items()):
            ck = cand["key"]
            if tuple(ck[f] for f in IDENTITY_FIELDS) != ident:
                continue
            dists = [abs((ck[f].bit_length() - 1) - q_exp[i]) for i, f in enumerate(SHAPE_FIELDS)]
            if any(d > max_bucket_distance for d in dists):
                continue
            rank = (sum(dists), ck["m"], ck["n"], ck["k"], ck_str)
            if best is None or rank < best[0]:
                best = (rank, cand, sum(dists))
        return miss if best is None else {"status": "hit", "match": "nearest", "bucket_distance": best[2], "entry": copy.deepcopy(best[1])}

    def export_env_overrides(self, query: Mapping[str, Any], *, allow_nearest: bool = False, max_bucket_distance: int = _DEFAULT_BUCKET_DISTANCE) -> Dict[str, str]:
        res = self.lookup(query, allow_nearest=allow_nearest, max_bucket_distance=max_bucket_distance)
        return {} if res["status"] != "hit" else {str(k): str(v) for k, v in sorted((res["entry"]["config"].get("env_overrides") or {}).items())}

    def save(self) -> Path:
        if self.path.is_symlink() or (self.path.exists() and not self.path.is_file()):
            raise AutotuneDBError(f"{self.path}: refusing to save to {'symlink' if self.path.is_symlink() else 'non-file path'}")
        text = canonical_json_dumps({"schema": AUTOTUNE_DB_SCHEMA, "entries": self._entries}, indent=2) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._save_seq += 1
        tmp = self.path.with_name(f"{self.path.name}.tmp.{os.getpid()}.{self._save_seq}.{secrets.token_hex(6)}")
        fd: Optional[int] = None
        created = False
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            created = True
            fh, fd = os.fdopen(fd, "w", encoding="ascii", newline="\n"), None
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
                    pass  # best-effort fd cleanup on abort
            if created:
                try:
                    tmp.unlink()
                except OSError:
                    pass  # best-effort tmp unlink on abort
            raise
        try:
            dfd = os.open(str(self.path.parent), os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass  # best-effort directory fsync
        return self.path

def _cmd_db_record(args: argparse.Namespace) -> int:
    db = ShapeSpecializedAutotuneDB(Path(args.db))
    result = db.record(**{f: getattr(args, f) for f in KEY_FIELDS}, config=json.loads(args.config, parse_constant=_reject_json_constant), baseline_us=args.baseline_us, candidate_us=args.candidate_us, verdict=args.verdict, receipt_sha256=args.receipt_sha256, commit=args.commit, baseline_t_s=args.baseline_t_s, candidate_t_s=args.candidate_t_s, recorded_at=args.recorded_at)
    db.save()
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0

def _cmd_db_lookup_or_export(args: argparse.Namespace, *, export: bool = False) -> int:
    db, q = ShapeSpecializedAutotuneDB(Path(args.db)), {f: getattr(args, f) for f in KEY_FIELDS}
    res = db.lookup(q, allow_nearest=args.allow_nearest, max_bucket_distance=args.max_bucket_distance)
    out = ({"status": "miss", "env_overrides": {}} if res["status"] != "hit" else {"status": "hit", "match": res["match"], "env_overrides": db.export_env_overrides(q, allow_nearest=args.allow_nearest, max_bucket_distance=args.max_bucket_distance)}) if export else res
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))
    return 0 if res["status"] == "hit" else 1

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python3 -m tools.sandrune.evolve.autotune_db", description="KE-05 shape-specialized autotune database (sandrune.autotune_db_ke05.v1)")
    sub = p.add_subparsers(dest="subcommand", required=True)
    R, RI, RF = dict(required=True), dict(type=int, required=True), dict(type=float, required=True)
    q_args = (("--db", R), ("--gpu-vendor", R), ("--device-id", R), ("--driver-version", R), ("--op", R), ("--quant", R), ("--kv-type", dict(default="none")), ("--m", RI), ("--n", RI), ("--k", RI))
    n_args = (("--allow-nearest", dict(action="store_true")), ("--max-bucket-distance", dict(type=int, default=_DEFAULT_BUCKET_DISTANCE)))
    for name, help_s, fn, extra in (
        ("db-record", "Record one ABBA WIN entry (dominance replaces strictly faster only)", _cmd_db_record, (("--config", R), ("--baseline-us", RF), ("--candidate-us", RF), ("--verdict", dict(default=ABBA_VERDICT_WIN)), ("--baseline-t-s", dict(type=float, default=None)), ("--candidate-t-s", dict(type=float, default=None)), ("--receipt-sha256", R), ("--commit", R), ("--recorded-at", dict(default=None)))),
        ("db-lookup", "Deterministic exact-first lookup (exit 1 on miss)", lambda a: _cmd_db_lookup_or_export(a, export=False), n_args),
        ("db-export", "Export deterministic sorted env_overrides for replay", lambda a: _cmd_db_lookup_or_export(a, export=True), n_args),
    ):
        sp = sub.add_parser(name, help=help_s)
        for flag, kw in (*q_args, *extra):
            sp.add_argument(flag, **kw)
        sp.set_defaults(func=fn)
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
