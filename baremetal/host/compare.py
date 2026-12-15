#!/usr/bin/env python3
"""Strict BM1 serial log decoder and full-vector numerical oracle comparator."""

from __future__ import annotations

import argparse
import base64
import json
import math
import re
import struct
import zlib
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_FONT_H = _REPO_ROOT / "baremetal" / "core" / "font.h"


_UINT_RE = re.compile(r"^[0-9]+$")


class CompareError(RuntimeError):
    """Raised on missing, malformed, out-of-order, or numerically divergent guest output."""


def _parse_uint(val: str, label: str) -> int:
    if not _UINT_RE.fullmatch(val):
        raise CompareError(f"Invalid unsigned decimal integer for {label}: {val!r}")
    return int(val)


def load_font_tables(font_h: Path = _DEFAULT_FONT_H) -> tuple[list[int], list[list[int]]]:
    text = font_h.read_text(encoding="utf-8")
    unk_m = re.search(r"BM_FONT_UNKNOWN\[8\]\s*=\s*\{([^}]+)\}", text)
    if not unk_m:
        raise CompareError(f"Cannot parse BM_FONT_UNKNOWN from {font_h}")
    unk = [int(x, 16) for x in re.findall(r"0x[0-9A-Fa-f]{2}", unk_m.group(1))]
    if len(unk) != 8:
        raise CompareError("Invalid BM_FONT_UNKNOWN length")

    asc_m = re.search(r"BM_FONT_ASCII\[95\]\[8\]\s*=\s*\{(.+?)\};", text, re.S)
    if not asc_m:
        raise CompareError(f"Cannot parse BM_FONT_ASCII from {font_h}")
    rows: list[list[int]] = []
    for row_m in re.finditer(r"\{([^}]+)\}", asc_m.group(1)):
        vals = [int(x, 16) for x in re.findall(r"0x[0-9A-Fa-f]{2}", row_m.group(1))]
        if len(vals) != 8:
            raise CompareError("Invalid glyph row length in font.h")
        rows.append(vals)
    if len(rows) != 95:
        raise CompareError(f"Expected 95 glyphs in font.h, got {len(rows)}")
    return unk, rows


def expected_gop_tile_crc(font_h: Path = _DEFAULT_FONT_H) -> int:
    unk, ascii_tbl = load_font_tables(font_h)
    fg = (0xE6, 0xED, 0xF3)
    bg = (0x0D, 0x11, 0x17)
    width = 128
    height = 16
    row0 = b"SANDRUNE BM1 GOP"
    row1 = b"X64 UEFI\x80CONSOLE"
    buf = bytearray()
    for y in range(height):
        src_line = row0 if y < 8 else row1
        gy = y & 7
        for x in range(width):
            ch = src_line[x // 8]
            gx = x & 7
            glyph = ascii_tbl[ch - 0x20] if 0x20 <= ch <= 0x7E else unk
            on = (glyph[gy] & (0x80 >> gx)) != 0
            r, g, b = fg if on else bg
            buf.extend((r, g, b, 0))
    return zlib.crc32(buf) & 0xFFFFFFFF


def parse_ref_bin(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    if len(data) < 60 or data[:4] != b"SRRF":
        raise CompareError(f"Invalid reference file header: {path}")
    ver = struct.unpack_from("<I", data, 4)[0]
    if ver != 1:
        raise CompareError(f"Unsupported reference version {ver}")
    model_sha = data[8:40].hex()
    n_ctx, n_prompt, n_gen, n_vocab, n_steps = struct.unpack_from("<IIIII", data, 40)
    off = 60
    prompt_ids = list(struct.unpack_from(f"<{n_prompt}I", data, off))
    off += n_prompt * 4
    gen_ids = list(struct.unpack_from(f"<{n_gen}I", data, off))
    off += n_gen * 4
    gen_eog = list(data[off : off + n_gen])
    off += n_gen

    steps = []
    for _ in range(n_steps):
        if off + 8 + n_vocab * 4 > len(data):
            raise CompareError("Truncated reference logits")
        pos, tok_in = struct.unpack_from("<II", data, off)
        off += 8
        logits = list(struct.unpack_from(f"<{n_vocab}f", data, off))
        off += n_vocab * 4
        for vi, val in enumerate(logits):
            if not math.isfinite(val):
                raise CompareError(f"Non-finite reference logit at pos={pos}, idx={vi}: {val}")
        steps.append({"pos": pos, "token_in": tok_in, "logits": logits})

    if off != len(data):
        raise CompareError(f"Trailing bytes in reference file: {len(data) - off}")

    return {
        "model_sha256": model_sha,
        "n_ctx": n_ctx,
        "n_prompt": n_prompt,
        "n_gen": n_gen,
        "n_vocab": n_vocab,
        "n_steps": n_steps,
        "prompt_ids": prompt_ids,
        "gen_ids": gen_ids,
        "gen_eog": gen_eog,
        "steps": steps,
    }


def _argmax_and_margin(vec: list[float]) -> tuple[int, float]:
    if not vec:
        raise CompareError("Empty logit vector")
    for vi, v in enumerate(vec):
        if not math.isfinite(v):
            raise CompareError(f"Non-finite logit at idx={vi}: {v}")
    best_i = 0
    best_v = vec[0]
    second_v = -math.inf
    for i in range(1, len(vec)):
        v = vec[i]
        if v > best_v:
            second_v = best_v
            best_v = v
            best_i = i
        elif v > second_v:
            second_v = v
    margin = best_v - second_v if math.isfinite(second_v) else 0.0
    return best_i, margin


def _parse_kv_fields(parts: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in parts:
        if "=" not in p:
            raise CompareError(f"Malformed key=value field: {p!r}")
        k, v = p.split("=", 1)
        if not k or k in out:
            raise CompareError(f"Invalid or duplicate key {k!r}")
        out[k] = v
    return out


def _validate_map_ok(map_ok: dict[str, str]) -> None:
    required_keys = ("cr3", "pat", "wb", "uc", "wc", "large_2m", "guard_ok", "nx_ok", "wp_ok")
    for k in required_keys:
        if k not in map_ok:
            raise CompareError(f"Missing mandatory BM1 MAP_OK field: {k}")

    for hex_key in ("cr3", "pat"):
        val_s = map_ok[hex_key]
        if not re.fullmatch(r"0x[0-9a-fA-F]+", val_s):
            raise CompareError(f"Invalid BM1 MAP_OK {hex_key}={val_s!r}")
    cr3_val = int(map_ok["cr3"], 16)
    if cr3_val == 0 or (cr3_val & 0xFFF) != 0:
        raise CompareError(f"Invalid BM1 MAP_OK cr3 address: {map_ok['cr3']!r}")

    for idx_key in ("wb", "uc", "wc"):
        val_s = map_ok[idx_key]
        if not re.fullmatch(r"[0-7]", val_s):
            raise CompareError(f"Invalid BM1 MAP_OK PAT index {idx_key}={val_s!r}")

    for bool_key in ("large_2m", "guard_ok", "nx_ok", "wp_ok"):
        if map_ok[bool_key] != "1":
            raise CompareError(f"BM1 MAP_OK invariant {bool_key} failed: {map_ok[bool_key]!r}")


def parse_bm1_serial(serial_text: str) -> dict[str, object]:
    lines = [ln.rstrip("\r") for ln in serial_text.splitlines()]
    bm_lines = []
    seen_bm1 = False
    for ln in lines:
        if ln.startswith("BM1 "):
            seen_bm1 = True
            bm_lines.append(ln)
        elif seen_bm1 and ln.strip():
            raise CompareError(f"Non-BM1 output interleaved after BM1 framing started: {ln!r}")

    if not bm_lines:
        raise CompareError("No BM1 records found in serial log")

    idx = 0

    def take_next(expected_tag: str) -> list[str]:
        nonlocal idx
        if idx >= len(bm_lines):
            raise CompareError(f"Missing required BM1 {expected_tag} record")
        parts = bm_lines[idx].split(" ")
        idx += 1
        if len(parts) < 2 or parts[0] != "BM1":
            raise CompareError(f"Malformed BM1 line: {parts!r}")
        if parts[1] == "ERROR":
            raise CompareError(f"Guest reported error: {' '.join(parts)}")
        if parts[1] == "TRAP":
            raise CompareError(f"Guest trapped: {' '.join(parts)}")
        if parts[1] != expected_tag:
            raise CompareError(f"Expected BM1 {expected_tag}, got BM1 {parts[1]}")
        return parts[2:]

    post_ebs = _parse_kv_fields(take_next("POST_EBS"))
    cpu_path = _parse_kv_fields(take_next("CPU_PATH"))
    map_ok = _parse_kv_fields(take_next("MAP_OK"))
    _validate_map_ok(map_ok)
    smp_ok = _parse_kv_fields(take_next("SMP_OK"))
    if "cores" not in smp_ok or "pat_ok" not in smp_ok:
        raise CompareError(f"Missing mandatory BM1 SMP_OK fields: {smp_ok}")
    if smp_ok["pat_ok"] != "1":
        raise CompareError(f"BM1 SMP_OK pat_ok failed: {smp_ok}")
    smp_cores = _parse_uint(smp_ok["cores"], "BM1 SMP_OK cores")
    if smp_cores < 1:
        raise CompareError(f"Invalid BM1 SMP_OK cores={smp_cores}")

    pci_ok: dict[str, str] | None = None
    pci_devs: int | None = None
    pci_gpus: int | None = None
    if idx < len(bm_lines) and bm_lines[idx].startswith("BM1 PCI_OK "):
        pci_ok = _parse_kv_fields(take_next("PCI_OK"))
        for k in ("ecam", "devs", "gpus", "gpu", "backend", "reason"):
            if k not in pci_ok:
                raise CompareError(f"Missing mandatory BM1 PCI_OK field: {k}")
        if not re.fullmatch(r"0x[0-9a-fA-F]+", pci_ok["ecam"]):
            raise CompareError(f"Invalid BM1 PCI_OK ecam={pci_ok['ecam']!r}")
        pci_devs = _parse_uint(pci_ok["devs"], "BM1 PCI_OK devs")
        pci_gpus = _parse_uint(pci_ok["gpus"], "BM1 PCI_OK gpus")

    model_sha_kv = _parse_kv_fields(take_next("MODEL_SHA"))

    logits_recs = []
    token_recs = []
    events: list[tuple[str, int]] = []
    last_tag: str | None = None
    last_logits_pos: int | None = None
    smp_stats_kv: dict[str, str] | None = None
    gop_kv: dict[str, str] | None = None
    done_kv: dict[str, str] | None = None

    while idx < len(bm_lines):
        parts = bm_lines[idx].split(" ")
        if len(parts) < 2:
            raise CompareError(f"Malformed BM1 line: {bm_lines[idx]}")
        tag = parts[1]
        if tag == "ERROR" or tag == "TRAP":
            raise CompareError(f"Guest failure during execution: {bm_lines[idx]}")
        if tag == "LOGITS":
            if smp_stats_kv is not None or gop_kv is not None or done_kv is not None:
                raise CompareError("BM1 LOGITS appeared after SMP_STATS/GOP_DIGEST/DONE")
            if len(parts) != 6:
                raise CompareError(f"Malformed BM1 LOGITS line: {bm_lines[idx]}")
            pos = _parse_uint(parts[2], "BM1 LOGITS pos")
            vocab = _parse_uint(parts[3], "BM1 LOGITS vocab")
            if pos != len(logits_recs):
                raise CompareError(f"Out-of-order BM1 LOGITS pos={pos}, expected {len(logits_recs)}")
            if vocab <= 0:
                raise CompareError(f"Invalid vocab size in BM1 LOGITS: {vocab}")
            try:
                raw = base64.b64decode(parts[4], validate=True)
            except Exception as exc:
                raise CompareError(f"Invalid base64 in BM1 LOGITS pos={pos}: {exc}") from exc
            if len(raw) != vocab * 4:
                raise CompareError(f"BM1 LOGITS byte length mismatch at pos={pos}: {len(raw)} vs {vocab * 4}")
            if not re.fullmatch(r"[0-9a-fA-F]{8}", parts[5]):
                raise CompareError(f"Malformed CRC32 in BM1 LOGITS pos={pos}: {parts[5]!r}")
            exp_crc = int(parts[5], 16)
            got_crc = zlib.crc32(raw) & 0xFFFFFFFF
            if got_crc != exp_crc:
                raise CompareError(f"BM1 LOGITS CRC32 mismatch at pos={pos}: got {got_crc:08x}, expected {exp_crc:08x}")
            vec = list(struct.unpack(f"<{vocab}f", raw))
            for vi, val in enumerate(vec):
                if not math.isfinite(val):
                    raise CompareError(f"Non-finite guest logit at pos={pos}, idx={vi}: {val}")
            logits_recs.append({"pos": pos, "vocab": vocab, "logits": vec})
            events.append(("LOGITS", pos))
            last_tag = "LOGITS"
            last_logits_pos = pos
            idx += 1
        elif tag == "TOKEN":
            if smp_stats_kv is not None or gop_kv is not None or done_kv is not None:
                raise CompareError("BM1 TOKEN appeared after SMP_STATS/GOP_DIGEST/DONE")
            if len(parts) != 6:
                raise CompareError(f"Malformed BM1 TOKEN line: {bm_lines[idx]}")
            pos = _parse_uint(parts[2], "BM1 TOKEN pos")
            if last_tag != "LOGITS" or last_logits_pos is None:
                raise CompareError(f"BM1 TOKEN pos={pos} did not immediately follow BM1 LOGITS")
            if pos != last_logits_pos:
                raise CompareError(f"BM1 TOKEN pos={pos} mismatched preceding LOGITS pos={last_logits_pos}")
            tok_id = _parse_uint(parts[3], "BM1 TOKEN id")
            piece = parts[4]
            eog_kv = _parse_kv_fields([parts[5]])
            if "eog" not in eog_kv or eog_kv["eog"] not in ("0", "1"):
                raise CompareError(f"Malformed eog field in BM1 TOKEN: {parts[5]!r}")
            token_recs.append({"pos": pos, "id": tok_id, "piece": piece, "eog": _parse_uint(eog_kv["eog"], "BM1 TOKEN eog")})
            events.append(("TOKEN", pos))
            last_tag = "TOKEN"
            idx += 1
        elif tag == "SMP_STATS":
            if smp_stats_kv is not None:
                raise CompareError("Duplicate BM1 SMP_STATS record")
            if gop_kv is not None or done_kv is not None:
                raise CompareError("BM1 SMP_STATS appeared after GOP_DIGEST/DONE")
            smp_stats_kv = _parse_kv_fields(parts[2:])
            last_tag = "SMP_STATS"
            idx += 1
        elif tag == "GOP_DIGEST":
            if smp_stats_kv is None:
                raise CompareError("BM1 GOP_DIGEST appeared before BM1 SMP_STATS")
            if gop_kv is not None:
                raise CompareError("Duplicate BM1 GOP_DIGEST record")
            gop_kv = _parse_kv_fields(parts[2:])
            last_tag = "GOP_DIGEST"
            idx += 1
        elif tag == "DONE":
            if gop_kv is None:
                raise CompareError("BM1 DONE appeared before BM1 GOP_DIGEST")
            if done_kv is not None:
                raise CompareError("Duplicate BM1 DONE record")
            done_kv = _parse_kv_fields(parts[2:])
            last_tag = "DONE"
            idx += 1
            if idx != len(bm_lines):
                raise CompareError("Extra BM1 records after BM1 DONE")
        else:
            raise CompareError(f"Unexpected or duplicate BM1 record: {bm_lines[idx]}")

    if smp_stats_kv is None or gop_kv is None or done_kv is None:
        raise CompareError("Missing BM1 SMP_STATS, BM1 GOP_DIGEST, or BM1 DONE")

    if "cores" not in smp_stats_kv or "cycles" not in smp_stats_kv or "rows" not in smp_stats_kv:
        raise CompareError(f"Malformed BM1 SMP_STATS: {smp_stats_kv}")
    stats_cores = _parse_uint(smp_stats_kv["cores"], "BM1 SMP_STATS cores")
    stats_cycles = _parse_uint(smp_stats_kv["cycles"], "BM1 SMP_STATS cycles")
    rows_raw = smp_stats_kv["rows"]
    if not rows_raw:
        raise CompareError("Empty rows field in BM1 SMP_STATS")
    row_parts = rows_raw.split(",")
    if any(part == "" for part in row_parts):
        raise CompareError(f"Empty comma segment in BM1 SMP_STATS rows={rows_raw!r}")
    stats_rows = [_parse_uint(part, "BM1 SMP_STATS rows element") for part in row_parts]
    if stats_cores != smp_cores or len(stats_rows) != smp_cores:
        raise CompareError(
            f"BM1 SMP_STATS core count mismatch: smp_ok={smp_cores}, stats={stats_cores}, rows={stats_rows}"
        )
    if logits_recs and any(r <= 0 for r in stats_rows):
        raise CompareError(f"BM1 SMP_STATS shows idle worker(s) on {smp_cores}-core run: rows={stats_rows}")

    if "steps" not in done_kv or "tokens" not in done_kv:
        raise CompareError(f"Malformed BM1 DONE: {done_kv}")
    done_steps = _parse_uint(done_kv["steps"], "BM1 DONE steps")
    done_tokens = _parse_uint(done_kv["tokens"], "BM1 DONE tokens")

    return {
        "post_ebs": post_ebs,
        "cpu_path": cpu_path,
        "map_ok": map_ok,
        "smp_ok": smp_ok,
        "smp_cores": smp_cores,
        "smp_cycles": stats_cycles,
        "smp_rows": stats_rows,
        "pci_ok": pci_ok,
        "pci_devs": pci_devs,
        "pci_gpus": pci_gpus,
        "model_sha": model_sha_kv,
        "logits": logits_recs,
        "tokens": token_recs,
        "events": events,
        "gop_digest": gop_kv,
        "done": done_kv,
        "done_steps": done_steps,
        "done_tokens": done_tokens,
    }


def compare_serial_logits(serial_a: Path, serial_b: Path, nmse_limit: float = 1e-12) -> dict[str, object]:
    ga = parse_bm1_serial(serial_a.read_text(encoding="utf-8", errors="strict"))
    gb = parse_bm1_serial(serial_b.read_text(encoding="utf-8", errors="strict"))
    if ga["model_sha"].get("sha") != gb["model_sha"].get("sha"):
        raise CompareError("Serial pair model SHA mismatch")
    la = ga["logits"]
    lb = gb["logits"]
    if len(la) != len(lb):
        raise CompareError(f"Serial pair step mismatch: {len(la)} vs {len(lb)}")
    if [t["id"] for t in ga["tokens"]] != [t["id"] for t in gb["tokens"]]:
        raise CompareError("Serial pair generated token IDs mismatch")

    max_nmse = 0.0
    max_abs = 0.0
    for s_idx, (sa, sb) in enumerate(zip(la, lb)):
        va = sa["logits"]
        vb = sb["logits"]
        if len(va) != len(vb):
            raise CompareError(f"Vocab length mismatch at step {s_idx}")
        num = 0.0
        den = 0.0
        for a_val, b_val in zip(va, vb):
            d = float(a_val) - float(b_val)
            num += d * d
            den += float(a_val) * float(a_val)
            if abs(d) > max_abs:
                max_abs = abs(d)
        nmse = (num / den) if den != 0.0 else num
        if nmse > max_nmse:
            max_nmse = nmse
        if nmse >= nmse_limit:
            raise CompareError(
                f"SMP parity NMSE exceeded at step {s_idx}: nmse={nmse:.6e} limit={nmse_limit:.6e}"
            )
    return {
        "cores_a": ga["smp_cores"],
        "cores_b": gb["smp_cores"],
        "cycles_a": ga["smp_cycles"],
        "cycles_b": gb["smp_cycles"],
        "rows_a": ga["smp_rows"],
        "rows_b": gb["smp_rows"],
        "max_nmse": max_nmse,
        "max_abs_err": max_abs,
        "tokens_exact": True,
    }


def compare_run(
    ref_path: Path,
    serial_path: Path,
    *,
    expect_cpu_path: str | None = None,
    expect_smp_cores: int | None = None,
    expect_pci_min_devs: int | None = None,
    nmse_limit: float = 1e-4,
    font_h: Path = _DEFAULT_FONT_H,
) -> dict[str, object]:
    ref = parse_ref_bin(ref_path)
    guest = parse_bm1_serial(serial_path.read_text(encoding="utf-8", errors="strict"))

    guest_sha = guest["model_sha"].get("sha", "")
    if guest_sha != ref["model_sha256"]:
        raise CompareError(f"Model SHA mismatch: guest={guest_sha} ref={ref['model_sha256']}")

    cpu_path = guest["cpu_path"].get("path", "")
    if expect_cpu_path and cpu_path != expect_cpu_path:
        raise CompareError(f"Expected CPU_PATH {expect_cpu_path}, got {cpu_path}")

    if expect_smp_cores is not None and guest["smp_cores"] != expect_smp_cores:
        raise CompareError(f"Expected SMP cores={expect_smp_cores}, got {guest['smp_cores']}")

    if expect_pci_min_devs is not None:
        if guest["pci_ok"] is None or guest["pci_devs"] is None:
            raise CompareError("Expected BM1 PCI_OK record, but none was emitted")
        ecam_val = int(guest["pci_ok"]["ecam"], 16)
        if ecam_val == 0 or guest["pci_devs"] < expect_pci_min_devs:
            raise CompareError(
                f"Expected PCIe ECAM scan with >= {expect_pci_min_devs} devs, "
                f"got ecam={guest['pci_ok']['ecam']} devs={guest['pci_devs']}"
            )

    exp_gop_crc = expected_gop_tile_crc(font_h)
    got_gop_crc_s = guest["gop_digest"].get("crc", "")
    if not re.fullmatch(r"[0-9a-fA-F]{8}", got_gop_crc_s):
        raise CompareError(f"Invalid GOP CRC format: {got_gop_crc_s!r}")
    got_gop_crc = int(got_gop_crc_s, 16)
    if got_gop_crc != exp_gop_crc:
        raise CompareError(f"GOP pixel tile CRC mismatch: got {got_gop_crc:08x}, expected {exp_gop_crc:08x}")
    if guest["gop_digest"].get("sentinel") not in ("OK", "NA"):
        raise CompareError(f"GOP pitch padding sentinel failed: {guest['gop_digest']}")

    g_logits = guest["logits"]
    r_steps = ref["steps"]
    if len(g_logits) != len(r_steps):
        raise CompareError(f"Step count mismatch: guest={len(g_logits)} ref={len(r_steps)}")

    max_nmse = 0.0
    max_abs_err = 0.0
    worst_index = -1
    worst_step = -1
    first_divergent_step = None
    step_metrics = []

    for s_idx, (gl, rs) in enumerate(zip(g_logits, r_steps)):
        if gl["pos"] != rs["pos"] or gl["vocab"] != ref["n_vocab"]:
            raise CompareError(f"Step header mismatch at {s_idx}: guest={gl['pos']}/{gl['vocab']} ref={rs['pos']}/{ref['n_vocab']}")
        gv = gl["logits"]
        rv = rs["logits"]
        num = 0.0
        den = 0.0
        step_max_abs = 0.0
        step_worst_i = 0
        for vi, (gval, rval) in enumerate(zip(gv, rv)):
            if not math.isfinite(gval):
                raise CompareError(f"Non-finite guest logit at pos={rs['pos']}, idx={vi}: {gval}")
            if not math.isfinite(rval):
                raise CompareError(f"Non-finite reference logit at pos={rs['pos']}, idx={vi}: {rval}")
            diff = float(gval) - float(rval)
            num += diff * diff
            den += float(rval) * float(rval)
            ad = abs(diff)
            if ad > step_max_abs:
                step_max_abs = ad
                step_worst_i = vi
        if den == 0.0:
            if num != 0.0:
                raise CompareError(f"Non-zero residual against all-zero reference at step {s_idx}: {num}")
            nmse = 0.0
        else:
            nmse = num / den
        if not math.isfinite(nmse) or not math.isfinite(step_max_abs):
            raise CompareError(f"Non-finite error metric at pos={rs['pos']}: nmse={nmse}, max_abs={step_max_abs}")

        g_id, g_margin = _argmax_and_margin(gv)
        r_id, r_margin = _argmax_and_margin(rv)

        if step_max_abs > max_abs_err:
            max_abs_err = step_max_abs
            worst_index = step_worst_i
            worst_step = s_idx
        if nmse > max_nmse:
            max_nmse = nmse
        if first_divergent_step is None and step_max_abs > 0.0:
            first_divergent_step = s_idx

        step_metrics.append({
            "pos": rs["pos"],
            "nmse": nmse,
            "max_abs_err": step_max_abs,
            "worst_idx": step_worst_i,
            "guest_id": g_id,
            "ref_id": r_id,
            "guest_margin": g_margin,
            "ref_margin": r_margin,
        })

        if nmse >= nmse_limit:
            raise CompareError(
                f"NMSE exceeded at pos={rs['pos']}: nmse={nmse:.6e} limit={nmse_limit:.6e} "
                f"max_abs={step_max_abs:.6e} worst_idx={step_worst_i}"
            )
        if g_id != r_id:
            raise CompareError(
                f"Greedy token mismatch at pos={rs['pos']}: guest={g_id} (margin={g_margin:.6e}) "
                f"ref={r_id} (margin={r_margin:.6e})"
            )

    g_tokens = guest["tokens"]
    if len(g_tokens) != len(ref["gen_ids"]):
        raise CompareError(f"Generated token count mismatch: guest={len(g_tokens)} ref={len(ref['gen_ids'])}")
    n_prompt = int(ref["n_prompt"])
    expected_events: list[tuple[str, int]] = []
    for p in range(len(r_steps)):
        expected_events.append(("LOGITS", p))
        if p >= n_prompt - 1:
            expected_events.append(("TOKEN", p))
    if guest["events"] != expected_events:
        raise CompareError(f"BM1 LOGITS/TOKEN frame sequence mismatch: got={guest['events']} expected={expected_events}")
    for idx, (gt, exp_id, exp_eog) in enumerate(zip(g_tokens, ref["gen_ids"], ref["gen_eog"])):
        exp_pos = (n_prompt - 1) + idx
        if gt["pos"] != exp_pos:
            raise CompareError(f"BM1 TOKEN step index mismatch at gen[{idx}]: guest pos={gt['pos']} expected={exp_pos}")
        if gt["id"] != exp_id or gt["eog"] != exp_eog:
            raise CompareError(
                f"BM1 TOKEN mismatch at gen[{idx}]: guest=({gt['id']}, eog={gt['eog']}) "
                f"ref=({exp_id}, eog={exp_eog})"
            )

    if guest["done_steps"] != len(r_steps) or guest["done_tokens"] != len(ref["gen_ids"]):
        raise CompareError(f"BM1 DONE count mismatch: {guest['done']}")

    return {
        "status": "PASS",
        "model_sha256": ref["model_sha256"],
        "cpu_path": cpu_path,
        "smp_cores": guest["smp_cores"],
        "smp_cycles": guest["smp_cycles"],
        "smp_rows": guest["smp_rows"],
        "pci_ok": guest["pci_ok"],
        "pci_devs": guest["pci_devs"],
        "pci_gpus": guest["pci_gpus"],
        "n_steps": len(r_steps),
        "gen_ids": ref["gen_ids"],
        "gen_eog": ref["gen_eog"],
        "max_nmse": max_nmse,
        "max_abs_err": max_abs_err,
        "worst_step": worst_step,
        "worst_index": worst_index,
        "first_divergent_step": first_divergent_step,
        "gop_crc": f"{got_gop_crc:08x}",
        "gop_sentinel": guest["gop_digest"].get("sentinel"),
        "steps": step_metrics,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify SandRunes Bare-Metal BM1 serial log against reference")
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--serial", required=True, type=Path)
    ap.add_argument("--expect-cpu-path", default=None)
    ap.add_argument("--expect-smp-cores", type=int, default=None)
    ap.add_argument("--nmse-limit", type=float, default=1e-4)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    try:
        res = compare_run(
            args.reference,
            args.serial,
            expect_cpu_path=args.expect_cpu_path,
            expect_smp_cores=args.expect_smp_cores,
            nmse_limit=args.nmse_limit,
        )
    except CompareError as exc:
        print(f"COMPARE_FAIL: {exc}")
        return 1

    if args.json_out:
        args.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print(
        f"COMPARE_PASS cpu={res['cpu_path']} steps={res['n_steps']} "
        f"gen_ids={res['gen_ids']} max_nmse={res['max_nmse']:.3e} "
        f"gop_crc={res['gop_crc']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
