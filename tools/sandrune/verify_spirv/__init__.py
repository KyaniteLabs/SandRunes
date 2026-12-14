"""
Sandrune Compiled-SPIR-V Formal Verifier & CEGIS Bit-Hack Synthesizer.

Pure-CPU toolchain that compiles real Sandrune GLSL compute shaders via glslc,
validates via spirv-val, parses the SPIR-V binary IR, lifts SSA + memory
operations into Z3 bitvector / IEEE-754 FP16 SMT models, verifies decode
equivalence, bounds safety, subgroup portability, and numeric hazards, and
synthesizes verified ALU bit-hacks via CEGIS.
"""

from __future__ import annotations

__all__ = [
    "spv_constants",
    "spv_parser",
    "compiler",
    "fp16_smt",
    "lifter",
    "verifiers",
    "cegis",
    "remote",
    "cert_checker",
    "event_verifier",
    "cross_stage",
    "dag_cache",
]
