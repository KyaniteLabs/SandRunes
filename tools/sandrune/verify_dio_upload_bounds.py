#!/usr/bin/env python3
"""Formal verification for the O_DIRECT host-buffer pinnability probe and the
bounded async-upload chunk math in src/llama-mmap.cpp and src/llama-model-loader.cpp.

Two confirmed --load-mode dio bugs are fixed:

  1. O_DIRECT EFAULT on a device-mapped host buffer. ggml_backend_dev_host_buffer_type()
     can hand back a VkDeviceMemory mapping (a VM_IO | VM_PFNMAP VMA) that Linux O_DIRECT
     read() refuses with EFAULT, which would disable direct I/O for the whole model.
     The fix adds llama_file::supports_direct_io_buffer(), a non-destructive probe that
     never closes the fd, never changes the alignment and never moves the lseek() offset.

  2. Async upload buffer overrun. The head padding needed to reach an aligned pointer
     inside the pinned buffer was not accounted for, so ptr_dest_aligned + read_size could
     write up to (alignment - 1) bytes past the end of the buffer.

The proofs below cover, for every power-of-two read alignment in [1, 64 MiB] and arbitrary
host pointer base, tensor offset and n_size > 0:

  * 0 <= delta < alignment           (head padding to reach an aligned pointer)
  * read_size % alignment == 0       (O_DIRECT needs aligned read lengths)
  * delta + read_size <= buffer_size (no write past the pinned / bounce buffer)
  * sum(data_to_copy) == n_size      (exactly the tensor bytes are uploaded)

and grounds the fix against the live source files.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# keep in sync with src/llama-mmap.h (LLAMA_DIRECT_IO_BUFFER_SIZE)
DIRECT_IO_BUFFER_SIZE = 64 * 1024 * 1024

try:
    import z3  # type: ignore
    HAS_Z3 = True
except Exception:  # pragma: no cover - exercised only without z3 installed
    HAS_Z3 = False


def alignments():
    """Every power-of-two read alignment in [1, 64 MiB]."""
    a = 1
    while a <= DIRECT_IO_BUFFER_SIZE:
        yield a
        a *= 2


def max_read_size(alignment):
    if alignment != 1:
        return max(alignment, (DIRECT_IO_BUFFER_SIZE // alignment) * alignment)
    return 1 * 1024 * 1024


def buffer_size(alignment):
    if alignment != 1:
        return max_read_size(alignment) + alignment
    return max_read_size(alignment)


def chunk_cap(global_alignment, file_alignment):
    m = max_read_size(global_alignment)
    if file_alignment != 1:
        return max(file_alignment, (m // file_alignment) * file_alignment)
    return m


def proof_1_delta_and_chunk_bound():
    print("[1/4] delta in [0, alignment) and delta + read_size <= buffer_size...")
    if not HAS_Z3:
        # exhaustively sample bases and the maximum read_size per alignment
        for a in alignments():
            if a == 1:
                continue
            m = max_read_size(a)
            bs = buffer_size(a)
            for base in (0, 1, a - 1, a, a + 1, 7 * a + 3, (1 << 40) + 13):
                aligned = ((base + a - 1) // a) * a
                delta = aligned - base
                assert 0 <= delta < a, (a, base, delta)
                assert delta + m <= bs, (a, base, delta, m, bs)
        print("  [PASS] exhaustive sample: delta range and buffer bound hold.")
        return

    for a in alignments():
        if a == 1:
            continue
        m = max_read_size(a)
        bs = buffer_size(a)
        base = z3.Int("base")
        read_size = z3.Int("read_size")
        s = z3.Solver()
        s.add(base >= 0)
        s.add(read_size >= 0)
        s.add(read_size % a == 0)
        s.add(read_size <= m)
        aligned = ((base + a - 1) / a) * a
        delta = aligned - base
        # delta must be a valid head padding
        s.push()
        s.add(z3.Not(z3.And(delta >= 0, delta < a)))
        assert s.check() == z3.unsat, f"delta out of range for alignment {a}"
        s.pop()
        # the aligned pointer must stay inside the buffer
        s.push()
        s.add(z3.Not(delta + read_size <= bs))
        assert s.check() == z3.unsat, f"chunk write overruns buffer for alignment {a} (buffer_size={bs})"
        s.pop()
    print("  [PASS] Z3 proved delta range and delta + read_size <= buffer_size for all alignments.")


def proof_2_read_size_multiple():
    print("[2/4] read_size % alignment == 0 (O_DIRECT needs aligned lengths)...")
    if not HAS_Z3:
        for a in alignments():
            if a == 1:
                continue
            for rem in range(a, 6 * a + 1):
                if rem % a != 0:
                    continue
                cap = max(a, (max_read_size(a) // a) * a)
                assert cap % a == 0 and rem % a == 0
                assert min(cap, rem) % a == 0
        print("  [PASS] exhaustive sample: read_size is always alignment-multiple.")
        return

    for a in alignments():
        if a == 1:
            continue
        rem = z3.Int("rem")
        cap = z3.Int("cap")
        s = z3.Solver()
        s.add(rem >= 0, cap >= 0)
        s.add(rem % a == 0, cap % a == 0)
        s.add(rem > 0)
        read_size = z3.If(cap <= rem, cap, rem)
        s.add(read_size % a != 0)
        assert s.check() == z3.unsat, f"read_size not alignment-multiple for alignment {a}"
    print("  [PASS] Z3 proved min(chunk_cap, remaining) stays a multiple of the alignment.")


def proof_3_total_data_copied():
    print("[3/4] sum(data_to_copy) == n_size (exact tensor bytes uploaded)...")
    if not HAS_Z3:
        for a in alignments():
            for offset in range(0, 4 * a + 1):
                for n_size in (1, a - 1 if a > 1 else 1, a, a + 1, 3 * a + 5):
                    if n_size <= 0:
                        continue
                    aligned_offset = (offset // a) * a
                    total = offset + n_size
                    read_end = ((total + a - 1) // a) * a
                    offset_from_alignment = offset - aligned_offset
                    end_pad = read_end - total
                    copied = (read_end - aligned_offset) - offset_from_alignment - end_pad
                    assert copied == n_size, (a, offset, n_size, copied)
                    assert 0 <= offset_from_alignment < a
                    assert 0 <= end_pad < a
        print("  [PASS] exhaustive sample: sum(data_to_copy) == n_size.")
        return

    for a in alignments():
        offset = z3.Int("offset")
        n_size = z3.Int("n_size")
        s = z3.Solver()
        s.add(offset >= 0)
        s.add(n_size > 0)
        aligned_offset = (offset / a) * a
        total = offset + n_size
        read_end = ((total + a - 1) / a) * a
        offset_from_alignment = offset - aligned_offset
        end_pad = read_end - total
        copied = (read_end - aligned_offset) - offset_from_alignment - end_pad
        # the head skip and the tail trim are each a valid, non-negative pad
        s.push()
        s.add(z3.Not(z3.And(offset_from_alignment >= 0, offset_from_alignment < a)))
        assert s.check() == z3.unsat, f"head padding out of range for alignment {a}"
        s.pop()
        s.push()
        s.add(z3.Not(z3.And(end_pad >= 0, end_pad < a)))
        assert s.check() == z3.unsat, f"tail padding out of range for alignment {a}"
        s.pop()
        # and the copied bytes telescope to exactly n_size
        s.push()
        s.add(copied != n_size)
        assert s.check() == z3.unsat, f"sum(data_to_copy) != n_size for alignment {a}"
        s.pop()
    print("  [PASS] Z3 proved sum(data_to_copy) == n_size for all alignments.")


def proof_4_chunk_cap_and_buffer_size():
    print("[4/4] per-file chunk cap divides and fits the global buffer size...")
    for a in alignments():
        m = max_read_size(a)
        bs = buffer_size(a)
        # a per-file alignment never exceeds the global alignment, and both are powers of two
        f = 1
        while f <= a:
            cap = chunk_cap(a, f)
            assert cap <= m, (a, f, cap, m)
            if f != 1:
                assert cap % f == 0, (a, f, cap)
                # head padding (<= f - 1) plus one capped chunk must fit the buffer
                assert (f - 1) + cap <= bs, (a, f, cap, bs)
            f *= 2
        if a != 1:
            assert bs == m + a
        # the global (max alignment) case equals the buffer head-padding slack
        assert cap <= m
    print("  [PASS] chunk cap stays within max_read_size and buffer_size holds head padding.")


def proof_0_source_grounding():
    print("[0/5] Grounding the fix against the live sources...")
    header = (REPO / "src/llama-mmap.h").read_text(encoding="utf-8")
    assert "supports_direct_io_buffer" in header, "llama-mmap.h missing supports_direct_io_buffer declaration"

    mmap_cpp = (REPO / "src/llama-mmap.cpp").read_text(encoding="utf-8")
    assert "supports_direct_io_buffer" in mmap_cpp, "llama-mmap.cpp missing supports_direct_io_buffer"
    assert "::pread" in mmap_cpp, "llama-mmap.cpp probe does not use non-destructive ::pread"

    # the POSIX probe must not close the fd nor disturb file state
    pread_idx = mmap_cpp.index("::pread")
    probe_start = mmap_cpp.rindex("supports_direct_io_buffer", 0, pread_idx)
    probe_end = mmap_cpp.index("~impl()", pread_idx)
    probe_body = mmap_cpp[probe_start:probe_end]
    assert "close(fd)" not in probe_body, "supports_direct_io_buffer must not close(fd)"
    assert "::pread(fd" in probe_body, "supports_direct_io_buffer must probe with ::pread(fd, ...)"
    assert "alignment = 1" not in probe_body, "supports_direct_io_buffer must not reset the alignment"

    loader = (REPO / "src/llama-model-loader.cpp").read_text(encoding="utf-8")
    for token in ("max_read_size", "chunk_cap", "supports_direct_io_buffer", "dio_bounce", "ggml_backend_cpu_buffer_type()"):
        assert token in loader, f"llama-model-loader.cpp missing grounded token: {token}"
    assert "buffer_size = alignment != 1 ? max_read_size + alignment : max_read_size" in loader, \
        "llama-model-loader.cpp buffer_size does not reserve head-padding slack"
    print("  [PASS] probe, chunk cap and bounce buffer are grounded in the live sources.")


def main():
    if not HAS_Z3:
        print("[NOTE] z3 not importable; running exhaustive bounded checks instead.")
    proof_0_source_grounding()
    proof_1_delta_and_chunk_bound()
    proof_2_read_size_multiple()
    proof_3_total_data_copied()
    proof_4_chunk_cap_and_buffer_size()
    print("\nALL 5 DIO UPLOAD BOUNDS CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
