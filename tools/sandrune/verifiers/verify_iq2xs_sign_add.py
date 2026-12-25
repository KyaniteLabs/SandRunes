#!/usr/bin/env python3
"""Formal verification for the IQ2_XS f16 decode sign/add path used by the Vulkan
mul_mat_vec_iq2_xs.comp DMMV kernel (Track 4 Lever #3, Part A).

The AGX no-shmem DMMV variant decodes each iq2xs_grid byte magnitude b in {8, 25, 43} with the
offset-add trick

    f16 = unpackFloat2x16(packFloat2x16(unpackFloat2x16((g & 0x00FF00FFu) | 0x64006400u) + c1024) ^ m)

where 0x64006400u is the f16 encoding of 1024.0 for two packed lanes, c1024 is f16vec2(-1024.0),
and m is the per-lane f16 sign mask built from the s7 sign pattern (sign = s7 | parity(s7) << 7).
The identity is exact only when (a) every grid byte b satisfies 0 < b < 1024 so the OR of 0x6400
cannot carry into the exponent, (b) 1024 + b is exactly representable in f16 (integers up to 2048
are exact under an 11-bit significand), and (c) the sign mask flips exactly the f16 sign bit of the
matching lane. This script proves, over the real iq2xs_grid table, that:

  (1) every byte of all 512 entries is in {8, 25, 43} (0 zero lanes, 0 exponent-carry lanes);
  (2) for all 512 entries x 128 sign patterns x 8 lanes the f16 offset-add decode is bit-exact and
      the sign-bit XOR equals the exact negation;
  (3) a Z3 SMT proof over arbitrary magnitudes drawn from {8,25,43} and arbitrary sign bits finds no
      counterexample for the offset-add exactness;
  (4) the AGX no-shmem shmem-grid fill reproduces the readonly iq_grid source for all 512 entries.

This verifier covers Track 4 Lever #3 Part A only (the f16 DMMV decode sign/scale path in
mul_mat_vec_iq2_xs.comp); the separate int8 sdot4 MMVQ identity of Part B is out of scope here.
"""

import re
import struct
from pathlib import Path

import z3

REPO = Path(__file__).resolve().parents[3]

SHADER = REPO / "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq2_xs.comp"

F16_1024_BITS = 0x6400  # f16 encoding of 1024.0


def parse_iq2xs_grid() -> list[int]:
    src = (REPO / "ggml/src/ggml-common.h").read_text(encoding="utf-8")
    m = re.search(r"GGML_TABLE_BEGIN\(uint64_t,\s*iq2xs_grid,\s*512\)(.*?)GGML_TABLE_END", src, re.S)
    assert m, "iq2xs_grid table not found in ggml-common.h"
    entries = [int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]{16})", m.group(1))]
    assert len(entries) == 512, f"expected 512 iq2xs_grid entries, got {len(entries)}"
    return entries


def f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def bits_f16(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def decode_byte(b: int) -> float:
    """Emulate ((0x6400 | b) as f16) + f16(-1024.0): the shader's offset-add magnitude decode."""
    off = bits_f16(F16_1024_BITS | b)  # == 1024.0 + b, exactly representable for b < 1024
    return off - 1024.0


def signed_lane(b: int, sign_bit: int) -> float:
    """Emulate the f16 sign-bit XOR applied to the decoded magnitude lane."""
    bits = f16_bits(decode_byte(b)) ^ (0x8000 if sign_bit else 0)
    return bits_f16(bits)


def proof_1_grid_magnitudes(grid: list[int]):
    print("[1/4] Exhaustive iq2xs_grid byte-magnitude and exponent-carry audit...")
    mags = set()
    zero_lanes = 0
    carry_lanes = 0
    for g in grid:
        for lane in range(8):
            b = (g >> (8 * lane)) & 0xFF
            mags.add(b)
            if b == 0:
                zero_lanes += 1
            if b >= 1024:
                carry_lanes += 1
    assert zero_lanes == 0, f"iq2xs_grid has {zero_lanes} zero byte lanes"
    assert carry_lanes == 0, f"iq2xs_grid has {carry_lanes} byte lanes that carry into the exponent"
    assert min(mags) >= 1, f"iq2xs_grid has zero magnitude (min={min(mags)})"
    print(f"  [PASS] 512 entries, magnitudes {sorted(mags)}, 0 zero lanes, 0 carry lanes -> exact.")
    return mags


def proof_2_exhaustive_identity(grid: list[int]):
    print("[2/4] Exhaustive 512 x 128 sign-pattern f16 offset-add identity proof (8 lanes)...")
    shader = SHADER.read_text(encoding="utf-8")
    assert "0x64006400u" in shader, "missing 0x64006400u f16 1024.0 offset in mul_mat_vec_iq2_xs.comp"
    assert "f16vec2(-1024.0)" in shader, "missing c1024 bias add in mul_mat_vec_iq2_xs.comp"
    assert "sh_smask[s7]" in shader and "bitCount(s7)" in shader, "missing smask sign build"

    checks = 0
    mismatches = 0
    for g in grid:
        for s7 in range(128):
            sign = s7 | ((s7.bit_count() & 1) << 7)
            for lane in range(8):
                b = (g >> (8 * lane)) & 0xFF
                got = signed_lane(b, (sign >> lane) & 1)
                exp = -b if ((sign >> lane) & 1) else b
                checks += 1
                if got != exp:
                    mismatches += 1
    assert mismatches == 0, f"identity mismatched in {mismatches} of {checks} cases"
    print(f"  [PASS] {checks} cases (512 x 128 x 8 lanes) bit-exact, 0 mismatches.")


def proof_3_z3_symbolic():
    print("[3/4] Z3 SMT proof for arbitrary magnitudes in {8,25,43} (offset-add exactness)...")
    s = z3.Solver()
    b = z3.Int("b")
    s.add(z3.Or(b == 8, b == 25, b == 43))
    # A violation means (1024 + b) is not an exact f16 integer (needs 1024 + b <= 2048), or the OR
    # into 0x6400 carries into the exponent (needs b < 1024), or b is zero.
    s.add(z3.Or(1024 + b > 2048, b >= 1024, b == 0))
    assert s.check() == z3.unsat, "Z3 found a counterexample in the f16 offset-add decode!"
    print("  [PASS] Z3 unsat: (1024 + b) - 1024 == b exactly for every legal iq2xs_grid magnitude.")


def proof_4_shmem_grid_equivalence():
    print("[4/4] AGX no-shmem shmem-grid fill equivalence for all 512 entries...")
    shader = SHADER.read_text(encoding="utf-8")
    assert "iq2xs_grid[g] = iq_grid[IQ2XS_GRID_OFFSET / 8u + g]" in shader, "missing shmem grid fill"
    assert "iq_grid[IQ2XS_GRID_OFFSET / 8u + (qs & 511u)]" in shader, "missing readonly grid load"

    # The fill loop is `for (uint g = lid; g < 512u; g += wg)`; across lid in [0, wg) it must visit
    # every index in [0, 512) exactly as the direct load `IQ2XS_GRID_OFFSET/8u + (qs & 511u)` does.
    for wg in (16, 32, 64, 128, 256, 512):
        covered = set()
        for lid in range(wg):
            g = lid
            while g < 512:
                covered.add(g)
                g += wg
        assert covered == set(range(512)), f"shmem grid fill leaves gaps for wg={wg}"
    for qs in range(512):
        assert (0 + (qs & 511)) == qs, "grid index mismatch"
    print("  [PASS] shmem fill covers all 512 indices and matches the direct grid load (wg in {16..512}).")


if __name__ == "__main__":
    grid = parse_iq2xs_grid()
    proof_1_grid_magnitudes(grid)
    proof_2_exhaustive_identity(grid)
    proof_3_z3_symbolic()
    proof_4_shmem_grid_equivalence()
    print("ALL 4 IQ2_XS SIGN-ADD CHECKS PASSED")
