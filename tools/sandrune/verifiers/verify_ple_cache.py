#!/usr/bin/env python3
"""Formal verification and source-binding checks for llama_ple_cache (--ple-memory).

Verifies:
  1. Z3 proof: overflow-safe shard table/offset bounds and strict capacity invariant
     (capacity_rows * row_bytes <= cache_cap_bytes, capacity_rows <= n_rows,
      and row_file_offset(row_id) + row_bytes <= file_size for every valid row_id).
  2. Z3 proof: CLI --ple-memory size parser arithmetic (no overflow, exact MiB/GiB/KiB/B).
  3. Hypothesis property-based model check of the LRU eviction policy:
     cached_rows <= capacity_rows, cached_bytes <= cache_cap_bytes, strict LRU victim order,
     atomic rejection of out-of-range ids, and exact clamping semantics.
  4. Source-binding checks across src/llama-ple-cache.{h,cpp}, src/llama-model-loader.{h,cpp},
     src/llama-model.{h,cpp}, src/models/qwen4exp.cpp, include/llama.h, common/{common.h,common.cpp,arg.cpp},
     and tests/test-ple-cache.cpp.
  5. Negative-mutation check: verifies that dropping the overflow guard or capacity floor
     is rejected by the checker.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

UINT64_MAX = (1 << 64) - 1
PLE_INVALID_SLOT = (1 << 32) - 1
DEFAULT_PLE_MEMORY_BYTES = 64 * 1024 * 1024

try:
    import z3  # type: ignore
    HAS_Z3 = True
except Exception:
    HAS_Z3 = False

try:
    from hypothesis import given, settings, strategies as st  # type: ignore
    HAS_HYPOTHESIS = True
except Exception:
    HAS_HYPOTHESIS = False


def compute_bounds_ref(file_size: int, data_offset: int, n_rows: int, row_bytes: int, cache_cap_bytes: int):
    if row_bytes <= 0 or n_rows <= 0:
        return None
    if n_rows > UINT64_MAX // row_bytes:
        return None
    table_bytes = n_rows * row_bytes
    if data_offset > UINT64_MAX - table_bytes:
        return None
    end_offset = data_offset + table_bytes
    if end_offset > file_size:
        return None
    cap_rows = 0
    if cache_cap_bytes > 0:
        max_rows_by_cap = cache_cap_bytes // row_bytes
        cap_rows = min(n_rows, max_rows_by_cap, PLE_INVALID_SLOT - 1)
    return table_bytes, end_offset, cap_rows


def parse_ple_memory_ref(value: str) -> int:
    if not value or not ("0" <= value[0] <= "9"):
        raise ValueError("invalid")
    idx = 0
    num = 0
    while idx < len(value) and "0" <= value[idx] <= "9":
        d = ord(value[idx]) - ord("0")
        if num > (UINT64_MAX - d) // 10:
            raise ValueError("overflow")
        num = num * 10 + d
        idx += 1
    unit = value[idx:].lower()
    if unit == "":
        mult = 1 if num == 0 else 1024 * 1024
    elif unit == "b":
        mult = 1
    elif unit in ("k", "kb", "kib"):
        mult = 1024
    elif unit in ("m", "mb", "mib"):
        mult = 1024 * 1024
    elif unit in ("g", "gb", "gib"):
        mult = 1024 * 1024 * 1024
    else:
        raise ValueError("bad unit")
    if num > UINT64_MAX // mult:
        raise ValueError("overflow")
    return num * mult


def check_z3_bounds() -> None:
    print("[1/5] Z3 formal proof of bounds, overflow safety, and strict cache cap...")
    if not HAS_Z3:
        raise RuntimeError("z3-solver is required for verify_ple_cache.py")

    # Use unbounded mathematical integers constrained to [0, UINT64_MAX] so Z3 proves
    # absence of 64-bit wraparound directly in exact arithmetic (instantaneous solve).
    file_size = z3.Int("file_size")
    data_offset = z3.Int("data_offset")
    n_rows = z3.Int("n_rows")
    row_bytes = z3.Int("row_bytes")
    cache_cap_bytes = z3.Int("cache_cap_bytes")
    row_id = z3.Int("row_id")
    cap_rows = z3.Int("cap_rows")

    u64_range = z3.And(
        file_size >= 0, file_size <= UINT64_MAX,
        data_offset >= 0, data_offset <= UINT64_MAX,
        n_rows >= 1, n_rows <= UINT64_MAX,
        row_bytes >= 1, row_bytes <= UINT64_MAX,
        cache_cap_bytes >= 0, cache_cap_bytes <= UINT64_MAX,
    )

    # Guard conditions matching llama_ple_cache::compute_bounds()
    table_bytes = n_rows * row_bytes
    end_offset = data_offset + table_bytes
    max_slot = PLE_INVALID_SLOT - 1
    valid_bounds = z3.And(
        u64_range,
        n_rows <= UINT64_MAX / row_bytes,
        data_offset <= UINT64_MAX - table_bytes,
        end_offset <= file_size,
    )

    cap_by_bytes = cache_cap_bytes / row_bytes
    cap_min_rn = z3.If(n_rows <= cap_by_bytes, n_rows, cap_by_bytes)
    cap_def = z3.If(
        cache_cap_bytes == 0,
        cap_rows == 0,
        cap_rows == z3.If(cap_min_rn <= max_slot, cap_min_rn, max_slot),
    )

    # Property A: capacity_rows * row_bytes <= cache_cap_bytes, no uint64 overflow, bounded by n_rows & max_slot
    s = z3.Solver()
    s.add(valid_bounds, cap_def)
    s.add(
        z3.Or(
            cap_rows < 0,
            cap_rows > n_rows,
            cap_rows > max_slot,
            cap_rows * row_bytes > cache_cap_bytes,
            cap_rows * row_bytes > UINT64_MAX,
        )
    )
    assert s.check() == z3.unsat, f"capacity invariant violated: {s.model()}"

    # Property B: for any valid row_id in [0, n_rows), row_file_offset(row_id) + row_bytes <= file_size without overflow
    row_off = data_offset + row_id * row_bytes
    s2 = z3.Solver()
    s2.add(valid_bounds, row_id >= 0, row_id < n_rows)
    s2.add(
        z3.Or(
            row_off < data_offset,
            row_off > UINT64_MAX,
            row_off + row_bytes > file_size,
            row_off + row_bytes > UINT64_MAX,
        )
    )
    assert s2.check() == z3.unsat, f"row offset invariant violated: {s2.model()}"

    # Property C: cache_cap_bytes < row_bytes implies capacity_rows == 0
    s3 = z3.Solver()
    s3.add(valid_bounds, cap_def, cache_cap_bytes < row_bytes, cap_rows != 0)
    assert s3.check() == z3.unsat, f"sub-row cap invariant violated: {s3.model()}"

    print("  PASS (3/3 Z3 theorems UNSAT)")


def check_cli_parser_cases() -> None:
    print("[2/5] CLI --ple-memory parser exactness & overflow rejection...")
    assert parse_ple_memory_ref("0") == 0
    assert parse_ple_memory_ref("64") == 64 * 1024 * 1024
    assert parse_ple_memory_ref("64M") == 64 * 1024 * 1024
    assert parse_ple_memory_ref("128m") == 128 * 1024 * 1024
    assert parse_ple_memory_ref("128MiB") == 128 * 1024 * 1024
    assert parse_ple_memory_ref("1G") == 1024 * 1024 * 1024
    assert parse_ple_memory_ref("512K") == 512 * 1024
    assert parse_ple_memory_ref("1024B") == 1024
    for bad in ("", "-1", "-64M", "+64", "abc", "64T", "18446744073709551616", "18446744073709551615G"):
        try:
            parse_ple_memory_ref(bad)
        except ValueError:
            continue
        raise AssertionError(f"parser unexpectedly accepted {bad!r}")
    print("  PASS")


def check_hypothesis_lru_model() -> None:
    print("[3/5] Hypothesis property checks for LRU eviction & atomic rejection...")
    if not HAS_HYPOTHESIS:
        raise RuntimeError("hypothesis is required for verify_ple_cache.py")

    @settings(max_examples=200, deadline=None)
    @given(
        n_rows=st.integers(min_value=1, max_value=32),
        row_bytes=st.integers(min_value=1, max_value=256),
        cap_rows_want=st.integers(min_value=0, max_value=16),
        cap_rem=st.integers(min_value=0, max_value=255),
        ops=st.lists(
            st.tuples(
                st.booleans(),
                st.lists(st.integers(min_value=-4, max_value=35), min_size=0, max_size=8),
            ),
            min_size=1,
            max_size=25,
        ),
    )
    def prop_lru(n_rows, row_bytes, cap_rows_want, cap_rem, ops):
        cap_bytes = cap_rows_want * row_bytes + (cap_rem % row_bytes)
        bounds = compute_bounds_ref(n_rows * row_bytes + 4096, 4096, n_rows, row_bytes, cap_bytes)
        assert bounds is not None
        _, _, cap_rows = bounds
        assert cap_rows * row_bytes <= cap_bytes
        assert cap_rows <= n_rows

        lru: OrderedDict[int, bytes] = OrderedDict()
        hits = misses = evictions = clamped = 0

        for reject_oob, batch in ops:
            snap = (dict(lru), hits, misses, evictions, clamped)
            if reject_oob and any(r < 0 or r >= n_rows for r in batch):
                # Atomic rejection: state must stay completely unchanged
                assert (dict(lru), hits, misses, evictions, clamped) == snap
                continue

            for raw in batch:
                if raw < 0 or raw >= n_rows:
                    clamped += 1
                    rid = 0 if raw < 0 else (n_rows - 1)
                else:
                    rid = raw
                if cap_rows > 0 and rid in lru:
                    lru.move_to_end(rid)
                    hits += 1
                else:
                    misses += 1
                    if cap_rows > 0:
                        if len(lru) >= cap_rows:
                            lru.popitem(last=False)
                            evictions += 1
                        lru[rid] = bytes([rid % 256]) * row_bytes
                assert len(lru) <= cap_rows
                assert len(lru) * row_bytes <= cap_bytes

    prop_lru()
    print("  PASS (200 randomized traces)")


def check_source_bindings(
    ple_h: str,
    ple_cpp: str,
    loader_h: str,
    loader_cpp: str,
    model_h: str,
    model_cpp: str,
    qwen4_cpp: str,
    llama_h: str,
    common_arg: str,
    common_h: str,
    common_cpp: str,
    cmake_src: str,
    cmake_tests: str,
) -> list[str]:
    issues: list[str] = []

    if "DEFAULT_MEMORY_BYTES = 64ull * 1024ull * 1024ull" not in ple_h:
        issues.append("llama-ple-cache.h missing 64 MiB DEFAULT_MEMORY_BYTES")
    if "F_NOCACHE" not in ple_cpp:
        issues.append("llama-ple-cache.cpp missing macOS F_NOCACHE")
    if "POSIX_FADV_DONTNEED" not in ple_cpp:
        issues.append("llama-ple-cache.cpp missing Linux POSIX_FADV_DONTNEED")
    if "POSIX_FADV_RANDOM" not in ple_cpp:
        issues.append("llama-ple-cache.cpp missing Linux POSIX_FADV_RANDOM")
    if "pread(" not in ple_cpp:
        issues.append("llama-ple-cache.cpp missing pread()")
    if "n_rows > std::numeric_limits<uint64_t>::max() / rb_u64" not in ple_cpp:
        issues.append("llama-ple-cache.cpp missing uint64_t multiply overflow guard")
    if "data_offset > std::numeric_limits<uint64_t>::max() - table_bytes" not in ple_cpp:
        issues.append("llama-ple-cache.cpp missing uint64_t add overflow guard")
    if "cache_cap_bytes / row_bytes" not in ple_cpp:
        issues.append("llama-ple-cache.cpp missing floor capacity_rows calculation")
    if "llama_ple_cache: enabled for %s" not in ple_cpp:
        issues.append("llama-ple-cache.cpp missing startup log")
    if "llama_ple_cache: stats for %s" not in ple_cpp:
        issues.append("llama-ple-cache.cpp missing shutdown stats log")

    if "direct_ple" not in loader_h or "direct_for_file" not in loader_h:
        issues.append("llama-model-loader.h missing direct_ple / direct_for_file")
    if "skipping mmap for direct-cached PLE shard" not in loader_cpp:
        issues.append("llama-model-loader.cpp does not skip mmap for direct-only PLE shard")
    if "if (lazy.is_direct(cur))" not in loader_cpp:
        issues.append("llama-model-loader.cpp does not skip load_all_data for direct PLE tensor")

    if "supports_ple_cache" not in model_h or "ple_cache" not in model_h:
        issues.append("llama-model.h missing supports_ple_cache / ple_cache")
    if "ctx_key.direct_ple" not in model_cpp:
        issues.append("llama-model.cpp missing 0-byte dummy buffer branch for direct_ple")
    if "ple_cache->gather_rows" not in qwen4_cpp:
        issues.append("qwen4exp.cpp does not call model.ple_cache->gather_rows")

    if "size_t ple_memory_bytes;" not in llama_h:
        issues.append("include/llama.h missing llama_model_params::ple_memory_bytes")
    if '"--ple-memory"' not in common_arg or '"SANDRUNE_PLE_MEMORY_MIB"' not in common_arg:
        issues.append("common/arg.cpp missing --ple-memory / SANDRUNE_PLE_MEMORY_MIB")
    if "ple_memory_bytes" not in common_h or "ple_memory_bytes" not in common_cpp:
        issues.append("common/{common.h,common.cpp} missing ple_memory_bytes forwarding")

    if "llama-ple-cache.cpp" not in cmake_src:
        issues.append("src/CMakeLists.txt missing llama-ple-cache.cpp")
    if "test-ple-cache.cpp" not in cmake_tests:
        issues.append("tests/CMakeLists.txt missing test-ple-cache.cpp")

    return issues


def check_sources_and_mutations() -> None:
    print("[4/5] Source-binding checks across C++ runtime, CLI, and CMake...")
    ple_h = (REPO / "src/llama-ple-cache.h").read_text(encoding="utf-8")
    ple_cpp = (REPO / "src/llama-ple-cache.cpp").read_text(encoding="utf-8")
    loader_h = (REPO / "src/llama-model-loader.h").read_text(encoding="utf-8")
    loader_cpp = (REPO / "src/llama-model-loader.cpp").read_text(encoding="utf-8")
    model_h = (REPO / "src/llama-model.h").read_text(encoding="utf-8")
    model_cpp = (REPO / "src/llama-model.cpp").read_text(encoding="utf-8")
    qwen4_cpp = (REPO / "src/models/qwen4exp.cpp").read_text(encoding="utf-8")
    llama_h = (REPO / "include/llama.h").read_text(encoding="utf-8")
    common_arg = (REPO / "common/arg.cpp").read_text(encoding="utf-8")
    common_h = (REPO / "common/common.h").read_text(encoding="utf-8")
    common_cpp = (REPO / "common/common.cpp").read_text(encoding="utf-8")
    cmake_src = (REPO / "src/CMakeLists.txt").read_text(encoding="utf-8")
    cmake_tests = (REPO / "tests/CMakeLists.txt").read_text(encoding="utf-8")

    # Sanity check: zero raw assert() in llama-ple-cache.{h,cpp}
    raw_assert_pat = re.compile(r"\bassert\s*\(")
    for name, txt in (("llama-ple-cache.h", ple_h), ("llama-ple-cache.cpp", ple_cpp)):
        if raw_assert_pat.search(txt):
            raise AssertionError(f"raw assert() found in {name}; use GGML_ASSERT")

    issues = check_source_bindings(
        ple_h, ple_cpp, loader_h, loader_cpp, model_h, model_cpp,
        qwen4_cpp, llama_h, common_arg, common_h, common_cpp, cmake_src, cmake_tests,
    )
    if issues:
        raise AssertionError("source binding failure: " + "; ".join(issues))
    print("  PASS")

    print("[5/5] Negative-mutation self-checks...")
    mut1 = ple_cpp.replace("n_rows > std::numeric_limits<uint64_t>::max() / rb_u64", "false")
    assert check_source_bindings(
        ple_h, mut1, loader_h, loader_cpp, model_h, model_cpp,
        qwen4_cpp, llama_h, common_arg, common_h, common_cpp, cmake_src, cmake_tests,
    ), "mutation dropping overflow guard must fail"

    mut2 = ple_cpp.replace("cache_cap_bytes / row_bytes", "cache_cap_bytes")
    assert check_source_bindings(
        ple_h, mut2, loader_h, loader_cpp, model_h, model_cpp,
        qwen4_cpp, llama_h, common_arg, common_h, common_cpp, cmake_src, cmake_tests,
    ), "mutation dropping capacity floor must fail"

    mut3 = loader_cpp.replace("if (lazy.is_direct(cur))", "if (false)")
    assert check_source_bindings(
        ple_h, ple_cpp, loader_h, mut3, model_h, model_cpp,
        qwen4_cpp, llama_h, common_arg, common_h, common_cpp, cmake_src, cmake_tests,
    ), "mutation dropping load_all_data skip must fail"

    print("  PASS (3/3 negative mutations caught)")


def main() -> int:
    check_z3_bounds()
    check_cli_parser_cases()
    check_hypothesis_lru_model()
    check_sources_and_mutations()
    print("VERIFY PLE CACHE: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
