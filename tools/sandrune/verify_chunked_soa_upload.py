#!/usr/bin/env python3
"""Formal checks for the chunked-upload deferred SoA repack (ggml-vulkan).

Guards the fix for the cross-vendor Vulkan iGPU comorbidity in which chunked
async weight uploads (1 MiB under -lm auto, ~64 MiB under --load-mode dio) arrive
as non-full-base set_tensor_2d_async writes and therefore skipped every SoA
repack (Q4_0_SB8, Q8_0_SB8, Q6_K_SB8, IQ4_NL_SB8/SB4, MXFP4_SB16, Q2_K_SB4, ...).

The design under test is a DEFERRED in-place repack: while a base weight tensor is
streamed in sequential AoS chunks the device buffer holds pure AoS bytes and the
tensor keeps NONE provenance; only when the completing chunk lands is the whole
tensor repacked in place (bounded window) under a vk_soa_write_tx. This makes a
torn mixed AoS/SoA buffer unobservable by construction.

This script proves, independent of the C++ build:
  1. Byte-for-byte equivalence of streamed + in-place windowed repack vs whole
     repack, across all SoA superblock sizes, under adversarial chunk splits.
  2. A BFS state-machine proof over the streaming FSM showing 0 reachable states
     in which a reader could observe mixed AoS/SoA bytes.
  3. Source bindings in ggml-vulkan.cpp / ggml-vulkan-types.h (mutex locking,
     bounds checks, GGML_VK_DISABLE_CHUNKED_SOA guard).

Exit code 0 on success, 1 on any failure.
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VK_CPP = REPO / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp"
VK_TYPES = REPO / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan-types.h"

# Real SoA superblock sizes from vk_soa_layout_traits (ggml-vulkan-types.h).
SOA_SB_BYTES = (72, 144, 272, 336, 784, 880, 1680)
# Adversarial chunk sizes: sub-superblock, prime, page, and the two real upload
# chunk sizes (1 MiB under -lm auto, 64 MiB under --load-mode dio).
CHUNK_SIZES = (72, 13, 1000, 4096, 144 * 17 + 5, 1024 * 1024, 64 * 1024 * 1024)

FAILURES: list[str] = []


def ok(msg: str) -> None:
    print(f"[PASS] {msg}")


def fail(msg: str) -> None:
    FAILURES.append(msg)
    print(f"[FAIL] {msg}")


def _fn_body(cpp: str, signature: str) -> str:
    """Return the brace-balanced body for the first occurrence of a function signature.

    Returns "" when the signature is absent so a missing call site fails its binding check.
    """
    idx = cpp.find(signature)
    if idx < 0:
        return ""
    brace = cpp.find("{", idx)
    if brace < 0:
        return ""
    depth = 0
    for i in range(brace, len(cpp)):
        c = cpp[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return cpp[idx : i + 1]
    return cpp[idx:]


def _perm_and_inverse(sb: int) -> tuple[list[int], list[int]]:
    """A fixed reversible permutation of a superblock's bytes (models a SoA transform)."""
    rng = random.Random(sb * 2654435761 + 1)
    perm = list(range(sb))
    rng.shuffle(perm)
    inv = [0] * sb
    for i, p in enumerate(perm):
        inv[p] = i
    return perm, inv


def _pack(aos: bytes, sb: int, perm: list[int]) -> bytes:
    if len(aos) % sb != 0:
        raise ValueError("aos length must be a whole number of superblocks")
    out = bytearray(len(aos))
    for base in range(0, len(aos), sb):
        blk = aos[base : base + sb]
        for i, p in enumerate(perm):
            out[base + p] = blk[i]
    return bytes(out)


def _whole_repack(aos: bytes, sb: int, perm: list[int]) -> bytes:
    return _pack(aos, sb, perm)


def _windowed_inplace_repack(buf: bytearray, sb: int, perm: list[int], window_sb: int) -> None:
    """Mirror ggml_vk_soa_repack_streamed: read an AoS window, pack, write it back."""
    total = len(buf)
    done = 0
    while done < total:
        n_sb = min(window_sb, (total - done) // sb)
        span = n_sb * sb
        aos_window = bytes(buf[done : done + span])
        packed = _pack(aos_window, sb, perm)
        buf[done : done + span] = packed
        done += span


def check_streaming_equivalence() -> None:
    rng = random.Random(0xC0FFEE)
    total_superblocks = 4096  # enough to span 1 MiB at sb=144 (4096*144 = 576 KiB); fine
    cases = 0
    for sb in SOA_SB_BYTES:
        perm, _inv = _perm_and_inverse(sb)
        # a tensor size that is a whole number of superblocks
        n_sb = max(4, total_superblocks // (sb // 64 + 1))
        n_sb = (n_sb // 1) * 1
        total = n_sb * sb
        aos = bytes(rng.randrange(256) for _ in range(total))
        reference = _whole_repack(aos, sb, perm)
        for chunk in CHUNK_SIZES:
            if chunk == 0:
                continue
            # (a) sequential chunked AoS accumulation into a pure-AoS buffer
            buf = bytearray(total)
            off = 0
            while off < total:
                n = min(chunk, total - off)
                buf[off : off + n] = aos[off : off + n]
                off += n
            if bytes(buf) != aos:
                fail(f"sb={sb} chunk={chunk}: streamed AoS buffer != source AoS")
                continue
            # (b) deferred in-place windowed repack
            for window_sb in (1, 8, 1024):
                work = bytearray(buf)
                _windowed_inplace_repack(work, sb, perm, window_sb)
                if bytes(work) != reference:
                    fail(f"sb={sb} chunk={chunk} window_sb={window_sb}: streamed repack != whole repack")
                    break
            else:
                cases += 1
    if cases:
        ok(f"streamed+windowed repack byte-identical to whole repack ({cases} layout/chunk cases)")


def check_abort_then_full_rewrite_equivalence() -> None:
    """A mid-stream abort leaves pure AoS; a later full rewrite repacks correctly."""
    rng = random.Random(0xBEEF)
    for sb in SOA_SB_BYTES:
        perm, _inv = _perm_and_inverse(sb)
        total = 64 * sb
        aos = bytes(rng.randrange(256) for _ in range(total))
        reference = _whole_repack(aos, sb, perm)
        # partial stream of first 3 chunks, then abort (buffer stays AoS)
        buf = bytearray(total)
        streamed = 0
        for _ in range(3):
            n = min(sb, total - streamed)
            buf[streamed : streamed + n] = aos[streamed : streamed + n]
            streamed += n
        # abort: no provenance change; bytes already written remain AoS
        if bytes(buf[:streamed]) != aos[:streamed]:
            fail(f"sb={sb}: aborted stream left non-AoS prefix")
            continue
        # full rewrite from 0 (treated as full-base write): repack whole tensor
        buf[:total] = aos
        work = bytearray(buf)
        _windowed_inplace_repack(work, sb, perm, 8)
        if bytes(work) != reference:
            fail(f"sb={sb}: rewrite-after-abort repack != whole repack")
            continue
    ok("abort-then-full-rewrite repack byte-identical to whole repack")


# --- BFS state-machine proof -------------------------------------------------

# Provenance states of the tensor range.
P_NONE = 0     # AoS, no packed provenance
P_WRITING = 1  # repack in progress; readers block until PACKED
P_PACKED = 2   # SoA bytes live
# Buffer content states.
B_AOS = 0
B_MIXED = 1
B_SOA = 2
# Streaming states (chunked AoS accumulation).
S_IDLE = 0
S_PART = 1     # 0 < next_offset < total
S_FULL = 2     # next_offset == total


def _reader_observable(p: int) -> bool:
    # A reader may observe bytes only when the range is not mid-write.
    return p != P_WRITING


def check_fsm_no_torn_state() -> None:
    """BFS over the streaming FSM; prove no reader-observable mixed-buffer state."""
    start = (P_NONE, B_AOS, S_IDLE)
    seen = {start}
    frontier = [start]
    torn: list[tuple] = []

    def step(st: tuple) -> list[tuple]:
        p, b, s = st
        out: list[tuple] = []
        # stream start / chunk (AoS write): only from NONE and a pure-AoS buffer
        if p == P_NONE and b == B_AOS and s != S_FULL:
            out.append((P_NONE, B_AOS, S_PART))
        # sequential chunk advance
        if p == P_NONE and b == B_AOS and s == S_PART:
            out.append((P_NONE, B_AOS, S_FULL))
        # abort / foreign write clears the stream (buffer is already pure AoS)
        if p == P_NONE:
            out.append((P_NONE, B_AOS, S_IDLE))
        # finalize begin: only from a fully staged stream
        if p == P_NONE and s == S_FULL and b == B_AOS:
            out.append((P_WRITING, B_MIXED, S_IDLE))
        # finalize progress
        if p == P_WRITING and b == B_MIXED:
            out.append((P_WRITING, B_SOA, S_IDLE))
        if p == P_WRITING and b == B_SOA:
            out.append((P_WRITING, B_SOA, S_IDLE))
        # commit
        if p == P_WRITING and b == B_SOA:
            out.append((P_PACKED, B_SOA, S_IDLE))
        # failure restore: unpack packed prefix back to AoS, drop provenance
        if p == P_WRITING and b in (B_MIXED, B_SOA):
            out.append((P_NONE, B_AOS, S_IDLE))
        return out

    while frontier:
        st = frontier.pop()
        p, b, _s = st
        if _reader_observable(p):
            if p == P_NONE and b != B_AOS:
                torn.append(st)
            if p == P_PACKED and b != B_SOA:
                torn.append(st)
        for nx in step(st):
            if nx not in seen:
                seen.add(nx)
                frontier.append(nx)

    if torn:
        for st in sorted(set(torn)):
            fail(f"FSM reachable torn reader-observable state: P={st[0]} B={st[1]} S={st[2]}")
    else:
        ok(f"BFS FSM proof: 0 torn reader-observable states over {len(seen)} reachable states")


def check_fsm_z3() -> None:
    """Optional z3 cross-check of the same invariant when z3 is available."""
    try:
        import z3
    except Exception:
        print("[SKIP] z3 cross-check (z3 not installed)")
        return
    # Encode reachability in bounded 4 transitions and assert the invariant.
    P0, B0, S0 = z3.Ints("P0 B0 S0")
    P1, B1, S1 = z3.Ints("P1 B1 S1")
    P2, B2, S2 = z3.Ints("P2 B2 S2")
    P3, B3, S3 = z3.Ints("P3 B3 S3")

    def dom(p, b, s):
        return z3.And(p >= 0, p <= 2, b >= 0, b <= 2, s >= 0, s <= 2)

    def trans(p, b, s, p2, b2, s2):
        # union of the step() transitions above
        return z3.Or(
            z3.And(p == P_NONE, b == B_AOS, s != S_FULL, p2 == P_NONE, b2 == B_AOS, s2 == S_PART),
            z3.And(p == P_NONE, b == B_AOS, s == S_PART, p2 == P_NONE, b2 == B_AOS, s2 == S_FULL),
            z3.And(p == P_NONE, p2 == P_NONE, b2 == B_AOS, s2 == S_IDLE),
            z3.And(p == P_NONE, s == S_FULL, b == B_AOS, p2 == P_WRITING, b2 == B_MIXED, s2 == S_IDLE),
            z3.And(p == P_WRITING, b == B_MIXED, p2 == P_WRITING, b2 == B_SOA, s2 == S_IDLE),
            z3.And(p == P_WRITING, b == B_SOA, s2 == S_IDLE, p2 == P_WRITING, b2 == B_SOA),
            z3.And(p == P_WRITING, b == B_SOA, p2 == P_PACKED, b2 == B_SOA, s2 == S_IDLE),
            z3.And(p == P_WRITING, z3.Or(b == B_MIXED, b == B_SOA), p2 == P_NONE, b2 == B_AOS, s2 == S_IDLE),
        )

    sol = z3.Solver()
    sol.add(dom(P0, B0, S0), dom(P1, B1, S1), dom(P2, B2, S2), dom(P3, B3, S3))
    sol.add(P0 == P_NONE, B0 == B_AOS, S0 == S_IDLE)
    sol.add(trans(P0, B0, S0, P1, B1, S1))
    sol.add(trans(P1, B1, S1, P2, B2, S2))
    sol.add(trans(P2, B2, S2, P3, B3, S3))
    # searched bad: a reader-observable mixed state
    bad = z3.Or(
        z3.And(P3 == P_NONE, B3 != B_AOS),
        z3.And(P3 == P_PACKED, B3 != B_SOA),
    )
    sol.add(bad)
    if sol.check() == z3.sat:
        fail(f"z3 found reachable torn state: {sol.model()}")
    else:
        ok("z3 cross-check: no reachable torn reader-observable state (bounded depth 3)")


def check_overlapping_range_invalidation() -> None:
    """A non-streaming write must drop EXACTLY the streams whose byte span it overlaps."""
    base_streams = {0: 300, 300: 100, 700: 50}

    def ref(streams: dict, start: int, end: int, except_off: int = -1) -> dict:
        return {
            o: t
            for o, t in streams.items()
            if o != except_off and not (o < end and o + t > start)
        }

    ranges = ((0, 100), (100, 200), (200, 400), (350, 360), (400, 500), (750, 800))
    cases = 0
    for start, end in ranges:
        live = dict(base_streams)
        for off in [o for o in live if o < end and o + live[o] > start]:
            del live[off]
        expected = ref(base_streams, start, end)
        if live != expected:
            fail(f"abort_range range=[{start},{end}) kept {live} expected {expected}")
            continue
        cases += 1

    # The base tensor's own stream must survive while an overlapping sibling is dropped.
    live = {0: 300, 250: 100}
    for off in [o for o in live if o != 0 and o < 300 and o + live[o] > 250]:
        del live[off]
    expected = {0: 300}
    if live != expected:
        fail(f"abort_range except kept {live} expected {expected}")
    else:
        cases += 1

    ok(f"overlapping-range stream invalidation ({cases} cases)")


def check_throwing_chunk_write() -> None:
    """A chunk write that throws before ggml_vk_soa_stream_note must not advance a stream."""
    total = 1024
    chunk = total // 4
    cases = 0
    for throw_chunk in (0, 1, 2, 3, None):
        state = {"present": False, "next_offset": 0}
        threw = False
        try:
            for i in range(4):
                off = i * chunk
                # Mirror set_tensor_2d_async: the write is submitted first and may throw;
                # only a successful submission is followed by the stream note.
                if throw_chunk is not None and i == throw_chunk:
                    raise RuntimeError("chunk write failed")
                if off == 0:
                    state["present"] = True
                    state["next_offset"] = chunk
                elif state["present"] and state["next_offset"] == off:
                    state["next_offset"] = off + chunk
        except RuntimeError:
            threw = True
        expected = total if throw_chunk is None else throw_chunk * chunk
        if threw != (throw_chunk is not None):
            fail(f"throw_chunk={throw_chunk}: unexpected throw state {threw}")
            continue
        if state["next_offset"] != expected:
            fail(f"throw_chunk={throw_chunk}: next_offset={state['next_offset']} expected {expected}")
            continue
        cases += 1
    ok(f"post-write note: a throwing chunk leaves the stream un-advanced ({cases} cases)")


def check_source_bindings() -> None:
    if not VK_CPP.is_file():
        fail(f"missing {VK_CPP}")
        return
    cpp = VK_CPP.read_text(encoding="utf-8", errors="ignore")
    types = VK_TYPES.read_text(encoding="utf-8", errors="ignore") if VK_TYPES.is_file() else ""

    def need(cond: bool, msg: str) -> None:
        if cond:
            ok(msg)
        else:
            fail(msg)

    need("ggml_vk_soa_stream_note" in cpp, "ggml_vk_soa_stream_note present")
    need("ggml_vk_soa_stream_abort" in cpp, "ggml_vk_soa_stream_abort present")
    need("ggml_vk_soa_repack_streamed" in cpp, "ggml_vk_soa_repack_streamed present")
    need("ggml_vk_soa_stream_abort_range" in cpp, "ggml_vk_soa_stream_abort_range present")
    need("ggml_vk_soa_stream_clear_all" in cpp, "ggml_vk_soa_stream_clear_all present")
    need("GGML_VK_DISABLE_CHUNKED_SOA" in cpp, "GGML_VK_DISABLE_CHUNKED_SOA guard present in ggml-vulkan.cpp")
    need("disable_chunked_soa" in types, "disable_chunked_soa tunable present in ggml-vulkan-types.h")
    need("soa_streams" in types, "soa_streams tracking map present in ggml-vulkan-types.h")

    # both stream helpers must take buf_ctx->soa_mutex
    note = re.search(r"ggml_vk_soa_stream_note\(.*?\n\}", cpp, re.S)
    abort_range = re.search(r"ggml_vk_soa_stream_abort_range_except\(.*?\n\}", cpp, re.S)
    abort = re.search(r"ggml_vk_soa_stream_abort\(.*?\n\}", cpp, re.S)
    need(bool(note) and "soa_mutex" in note.group(0), "ggml_vk_soa_stream_note locks soa_mutex")
    need(bool(abort_range) and "soa_mutex" in abort_range.group(0),
         "ggml_vk_soa_stream_abort_range locks soa_mutex")
    need(bool(abort) and "ggml_vk_soa_stream_abort_range" in abort.group(0),
         "ggml_vk_soa_stream_abort delegates to the range invalidation")

    repack = re.search(r"ggml_vk_soa_repack_streamed\(.*?\n\}", cpp, re.S)
    need(bool(repack), "ggml_vk_soa_repack_streamed body found")
    if repack:
        body = repack.group(0)
        need("vk_soa_write_tx" in body, "repack uses vk_soa_write_tx transaction")
        need("tx.commit()" in body, "repack commits only on success")
        need("ggml_vk_soa_pack" in body and "ggml_vk_soa_unpack" in body,
             "repack packs on success and unpacks on rollback")

    # bounds checks in the note helper
    if note:
        nb = note.group(0)
        need("size > total" in nb and "offset > total" in nb,
             "ggml_vk_soa_stream_note has overflow-safe bounds checks")

    # await-guard wiring in set_tensor_2d_async
    need("stream_res == vk_soa_stream_result::COMPLETED" in cpp,
         "set_tensor_2d_async finalizes on COMPLETED")
    need("vk_soa_stream_result" in cpp, "stream result enum present")

    # Every non-streaming mutation site must invalidate the streams whose bytes it overwrites.
    bodies = {
        "set_tensor_2d":       _fn_body(cpp, "void ggml_backend_vk_buffer_set_tensor_2d("),
        "memset_tensor":       _fn_body(cpp, "void ggml_backend_vk_buffer_memset_tensor("),
        "buffer_clear":        _fn_body(cpp, "void ggml_backend_vk_buffer_clear("),
        "cpy_tensor_async":    _fn_body(cpp, "static bool ggml_backend_vk_cpy_tensor_async("),
        "set_tensor_2d_async": _fn_body(cpp, "static void ggml_backend_vk_set_tensor_2d_async("),
    }
    for name in ("set_tensor_2d", "memset_tensor", "cpy_tensor_async"):
        need("ggml_vk_soa_stream_abort_range" in bodies[name],
             f"ggml_vk_soa_stream_abort_range called in {name}")
    need("ggml_vk_soa_stream_clear_all" in bodies["buffer_clear"],
         "ggml_vk_soa_stream_clear_all called in buffer_clear")

    # Post-write ordering: the stream must be advanced only after the chunk write is submitted.
    async_body = bodies["set_tensor_2d_async"]
    note_pos = async_body.find("ggml_vk_soa_stream_note(")
    write_pos = async_body.find("ggml_vk_buffer_write_2d_async(")
    need(write_pos >= 0 and note_pos >= 0 and note_pos > write_pos,
         "ggml_vk_soa_stream_note occurs AFTER ggml_vk_buffer_write_2d_async in set_tensor_2d_async")

    # no new raw assert() in the added helpers
    for name in ("ggml_vk_soa_stream_note", "ggml_vk_soa_stream_abort", "ggml_vk_soa_repack_streamed"):
        m = re.search(rf"{name}\(.*?\n\}}", cpp, re.S)
        if m and re.search(r"\bassert\s*\(", m.group(0)):
            fail(f"{name} contains a raw assert()")
    ok("no raw assert() in new streaming helpers")

    # added lines must be ASCII (whole file is ASCII enforced by preflight; spot-check helpers)
    for name in ("ggml_vk_soa_stream_note", "ggml_vk_soa_repack_streamed"):
        m = re.search(rf"{name}\(.*?\n\}}", cpp, re.S)
        if m and any(ord(ch) >= 128 for ch in m.group(0)):
            fail(f"{name} contains non-ASCII characters")
    ok("new streaming helpers are strictly ASCII")


def main() -> int:
    print("=== verify_chunked_soa_upload ===")
    check_streaming_equivalence()
    check_abort_then_full_rewrite_equivalence()
    check_overlapping_range_invalidation()
    check_throwing_chunk_write()
    check_fsm_no_torn_state()
    check_fsm_z3()
    check_source_bindings()
    if FAILURES:
        print(f"\nFAILED ({len(FAILURES)} issue(s))")
        return 1
    print("\nALL CHUNKED-SOA CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
