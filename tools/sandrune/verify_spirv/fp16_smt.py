"""IEEE-754 binary16 / binary32 SMT primitives built on Z3 floating-point sorts."""
from __future__ import annotations

import struct
import z3

rne = z3.RNE
fp16_sort = z3.Float16
fp32_sort = z3.Float32
fp16_to_bv16 = z3.fpToIEEEBV
fp32_to_bv32 = z3.fpToIEEEBV

def bv16_to_fp16(bv16: z3.BitVecRef) -> z3.FPRef:
    return z3.fpBVToFP(z3.simplify(bv16), z3.Float16())

def bv32_to_fp32(bv32: z3.BitVecRef) -> z3.FPRef:
    return z3.fpBVToFP(bv32, z3.Float32())

def fp16_to_fp32(fp16: z3.FPRef) -> z3.FPRef:
    return z3.fpFPToFP(z3.RNE(), fp16, z3.Float32())

def fp32_to_fp16(fp32: z3.FPRef) -> z3.FPRef:
    return z3.fpFPToFP(z3.RNE(), fp32, z3.Float16())

def bv16_from_float(val: float) -> z3.BitVecNumRef:
    return z3.BitVecVal(struct.unpack("<H", struct.pack("<e", val))[0], 16)

def fp16_from_float(val: float) -> z3.FPRef:
    return bv16_to_fp16(bv16_from_float(val))

def fp32_from_float(val: float) -> z3.FPRef:
    return bv32_to_fp32(z3.BitVecVal(struct.unpack("<I", struct.pack("<f", val))[0], 32))

def unpack_float2x16(bv32: z3.BitVecRef) -> tuple[z3.FPRef, z3.FPRef]:
    return bv16_to_fp16(z3.Extract(15, 0, bv32)), bv16_to_fp16(z3.Extract(31, 16, bv32))

def unpack_half2x16(bv32: z3.BitVecRef) -> tuple[z3.FPRef, z3.FPRef]:
    lo, hi = unpack_float2x16(bv32)
    return fp16_to_fp32(lo), fp16_to_fp32(hi)

def pack_half2x16_bv(lo: z3.FPRef, hi: z3.FPRef) -> z3.BitVecRef:
    return z3.Concat(fp16_to_bv16(hi), fp16_to_bv16(lo))

def bv16_is_nan_or_inf(bv16: z3.BitVecRef) -> z3.BoolRef:
    return z3.Extract(14, 10, bv16) == z3.BitVecVal(0x1F, 5)

def fp16_is_finite(fp16: z3.FPRef) -> z3.BoolRef:
    return z3.And(z3.Not(z3.fpIsNaN(fp16)), z3.Not(z3.fpIsInf(fp16)))

fp32_is_finite = fp16_is_finite

def fp16_fma(a: z3.FPRef, b: z3.FPRef, c: z3.FPRef) -> z3.FPRef:
    return z3.fpFMA(z3.RNE(), a, b, c)

fp32_fma = fp16_fma

def bv32_popcount(bv32: z3.BitVecRef) -> z3.BitVecRef:
    terms = [z3.ZeroExt(31, z3.Extract(i, i, bv32)) for i in range(32)]
    while len(terms) > 1:
        terms = [terms[i] + terms[i + 1] if i + 1 < len(terms) else terms[i] for i in range(0, len(terms), 2)]
    return terms[0]

def signed_int_bv(bv: z3.BitVecRef, out_bits: int = 32) -> z3.BitVecRef:
    return bv if bv.size() == out_bits else z3.SignExt(out_bits - bv.size(), bv)
