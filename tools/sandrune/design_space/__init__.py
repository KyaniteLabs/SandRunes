"""
SandRunes Design-Space Wave 1 Math Prototypes & Live MECE Matrix (Track B.2 / PR #17 Prep).

Pure Python stdlib, CPU-only, deterministic mathematical prototypes and falsification harnesses:
  - dependent_rounding (#125 Paired Pipage Dependent Rounding)
  - stability_cert (#325 GDN/KDA Schur Contraction + Crouzeix W(A) .kloop T-pass diagnostic)
  - discrepancy_quant (deterministic discrepancy-minimization heuristic inspired by #097 / DiscQuant)
  - routing_topk_lab (DeepSelect + #131 Expander + #113 Sinkhorn 2-Edge Switch MoE Routing)
  - matrix (MECE 8-axis + PURE_MATH_NON_TRANSFERABLE ledger & Wave 1 receipt builder)
"""

from __future__ import annotations

from ._common import (
    SCHEMA_VERSION,
    VALID_COMPOSITION_TAGS,
    VALID_VERDICTS,
    serialize_json_strict,
)
from . import dependent_rounding, discrepancy_quant, matrix, routing_topk_lab, stability_cert

__all__ = [
    "SCHEMA_VERSION",
    "VALID_COMPOSITION_TAGS",
    "VALID_VERDICTS",
    "dependent_rounding",
    "discrepancy_quant",
    "matrix",
    "routing_topk_lab",
    "serialize_json_strict",
    "stability_cert",
]
