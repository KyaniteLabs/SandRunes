"""Native CUDA MAP-Elites and equal-budget random search with paired receipts."""

from dataclasses import asdict, replace
import hashlib
from itertools import product
from pathlib import Path
import random
import re
import statistics
import struct
import tempfile
import uuid

from .. import bench_cuda_roof as cuda
from ..bench_memory_roof import canonical_json_dumps, require
from .bootstrap import bootstrap_cuda_device
from .cuda_emitter import BLOCK_FORMATS, VECTOR_OPS, emit_cuda, geometry
from .gf2_layout import CuTeSwizzle
from .hardware_eval import beats_random_control, parse_abba_result_json
from .kernel_space import KernelGenome
from .map_elites import ArchiveEntry, ConstrainedMapElitesArchive, regime_key

MAX_POOL_SLOTS = 4096
MAX_TOTAL_LAUNCHES = 200_000

RUNNER = Path(__file__).with_name("cuda_runner.cu")


class ResourceRejection(ValueError):
    """A compiled candidate exceeds the no-spill resource contract."""


def parse_ptxas(log, name, arch):
    chunks = re.split(r"(?m)^ptxas info\s*:\s*Compiling entry function ", log)
    matches = [chunk for chunk in chunks[1:] if chunk.startswith(f"'{name}' ")]
    require(len(matches) == 1, f"missing or ambiguous ptxas entry for {name}")
    chunk = matches[0]
    require(chunk.splitlines()[0] == f"'{name}' for '{arch}'",
            f"ptxas architecture mismatch for {name}")
    properties = re.findall(r"(?m)^ptxas info\s*:\s*Function properties for ([^\n]+)", chunk)
    require(properties == [name], f"missing or ambiguous ptxas function properties for {name}")
    stack = re.findall(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", chunk)
    resources = re.findall(r"Used (\d+) registers\b([^\n]*)", chunk)
    require(len(stack) == len(resources) == 1, f"incomplete ptxas counters for {name}")
    frame, stores, loads = map(int, stack[0])
    regs, tail = resources[0]
    banks = re.findall(r"(\d+) bytes cmem\[(\d+)\]", tail)
    cmem = {str(int(bank)): int(count) for count, bank in banks}
    require(len(cmem) == len(banks), f"ambiguous ptxas constant memory counters for {name}")
    require(int(regs) > 0 and cmem, f"incomplete register or constant memory counters for {name}")
    local = [int(x) for x in re.findall(r"(\d+) bytes lmem\b", tail)]
    shared = [int(x) for x in re.findall(r"(\d+) bytes smem\b", tail)]
    require(len(local) <= 1 and len(shared) <= 1, f"ambiguous ptxas memory counters for {name}")
    if frame or stores or loads or any(local):
        raise ResourceRejection(f"CUDA ptxas reports stack, local memory or spills for {name}")
    return dict(reg_count=int(regs), stack_bytes=frame, spill_load_bytes=loads, spill_store_bytes=stores,
                spill_count=stores + loads, lmem_bytes=local[0] if local else frame,
                cmem_bytes=cmem, shmem_bytes=shared[0] if shared else 0)


def _digest(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def f16_k33_reference_checksum(m, seed):
    """Rebuild the first candidate output column from the CUDA runner seed."""
    state = [seed]
    for i in range(1, 624):
        word = state[-1]
        state.append((1812433253 * (word ^ (word >> 30)) + i) & 0xffffffff)
    generator = random.Random()
    generator.setstate((3, (*state, 624), None))
    count = min(m, 16)
    weights = [generator.getrandbits(32) % 127 - 63 for _ in range(count * 33)]
    for _ in range((m - count) * 33):
        generator.getrandbits(32)
    activation = [generator.getrandbits(32) % 127 - 63 for _ in range(33)]
    output = [sum(a * b for a, b in zip(weights[row * 33:(row + 1) * 33], activation))
              / 4096 for row in range(count)]
    return cuda.fnv_bytes(struct.pack(f"<{count}f", *output))


class InsufficientBudget(RuntimeError):
    """One CUDA evaluation slot cannot fit the live memory budget."""


def _allocation(device, quant, m, n, k, cap_mib, cold_pool_mib=0):
    elements, weight_bytes = BLOCK_FORMATS[quant]
    a_bytes = m * k // elements * weight_bytes
    io_bytes = 2 * n * k + 4 * n * m
    slots = max(1, (cold_pool_mib * cuda.MIB + a_bytes - 1) // a_bytes)
    host_staging = a_bytes + 4 * m * k + 3 * io_bytes
    available = min(cap_mib * cuda.MIB - device["context_bytes"],
                    device.get("available_budget_bytes", device["device_local_available_bytes"] // 2))
    staged = host_staging if device["integrated"] else 0
    if slots * a_bytes + io_bytes + staged > available:
        slots = 1
    working = slots * a_bytes + io_bytes
    if host_staging > 128 * cuda.MIB or working + staged > available:
        raise InsufficientBudget(
            f"CUDA ABBA cannot fit one slot: {working + staged} bytes needed, "
            f"{max(0, available)} bytes available, {host_staging} bytes host staging (128 MiB limit)"
        )
    return a_bytes, slots, working, staged


def _campaign_shape(device, args):
    elements, _ = BLOCK_FORMATS[args.quant]
    vector = args.op in VECTOR_OPS
    requested = (args.m, args.n, args.k)
    minimums = (1, 1, elements)
    shape = [value if value is not None else default for value, default in
             zip(requested, (4096, 1 if vector else 32, 4096 if vector else 1024))]
    require(all(type(x) is int and 1 <= x <= (1 << 24) for x in shape) and shape[2] % elements == 0,
            "invalid CUDA shape or quant block alignment")
    require(shape[1] == 1 or not vector, "CUDA matvec requires n=1")
    while True:
        try:
            _allocation(device, args.quant, *shape, args.max_vram_mib)
            return tuple(shape)
        except InsufficientBudget:
            shrinkable = [i for i in range(3) if requested[i] is None and shape[i] > minimums[i]]
            if not shrinkable:
                raise
            axis = max(shrinkable, key=shape.__getitem__)
            unit = minimums[axis]
            shape[axis] = max(unit, (shape[axis] // (2 * unit)) * unit)


def _evaluate_in(work, device, base, candidate, *, m, n, k, rounds, iters, seed,
                 cold_pool_mib, max_vram_mib):
    elements, weight_bytes = BLOCK_FORMATS[candidate.quant_type]
    require(all(type(x) is int and 1 <= x <= (1 << 24) for x in (m, n, k)) and k % elements == 0,
            "invalid CUDA shape or quant block alignment")
    require(n == 1 or candidate.op not in VECTOR_OPS, "CUDA matvec requires n=1")
    require(2 <= rounds <= 1000 and 1 <= iters <= 1000 and 0 <= seed <= 0xffffffff,
            "invalid CUDA ABBA rounds, iterations or seed")
    require(0 <= cold_pool_mib <= max_vram_mib <= cuda.MAX_VRAM_MIB and max_vram_mib > 0, "invalid CUDA memory cap")
    a_bytes, slots, working, staged = _allocation(
        device, candidate.quant_type, m, n, k, max_vram_mib, cold_pool_mib,
    )
    cap = max_vram_mib * cuda.MIB
    effective_iters = ((iters + slots - 1) // slots) * slots
    require(slots <= MAX_POOL_SLOTS and (4 * rounds + 4) * effective_iters <= MAX_TOTAL_LAUNCHES,
            "CUDA cold pool exceeds slot or launch limit")
    invocation = uuid.uuid4().hex
    fields = dict(M=m, N=n, K=k, SEED=seed, ROUNDS=rounds, EFFECTIVE_ITERS=effective_iters,
                  SLOTS=slots, CAP_BYTES=cap, WEIGHT_ELEMENTS=elements, WEIGHT_BYTES=weight_bytes,
                  QUANT=tuple(BLOCK_FORMATS).index(candidate.quant_type))
    strings = dict(EXPECTED_UUID=device["device_uuid"], INVOCATION_ID=invocation)
    dispatch = {}
    for label, g in (("a", base), ("b", candidate)):
        require((g.op, g.quant_type, g.device_profile) == (candidate.op, candidate.quant_type,
                                                          candidate.device_profile), "CUDA baseline mismatch")
        source = emit_cuda(g, f"candidate_{label}")
        (work / f"candidate_{label}.cuh").write_text(source, encoding="ascii")
        strings[f"SOURCE_{label.upper()}_SHA256"] = _digest(source)
        bm, bn, bk, unroll = geometry(g)
        dispatch[label] = dict(block_size=g.block_size, bm=bm, bn=bn, bk=bk, unroll=unroll)
        fields.update({f"BM_{label.upper()}": bm, f"BN_{label.upper()}": bn,
                       f"BLOCK_{label.upper()}": g.block_size})
    config = [f"constexpr size_t {key} = {value}ull;" for key, value in fields.items()]
    config.extend(f'constexpr char {key}[] = "{value}";' for key, value in strings.items())
    (work / "invocation.cuh").write_text("\n".join(config) + "\n", encoding="ascii")
    binary = work / "cuda_runner"
    log = cuda.compile_cuda(RUNNER, binary, arch=device["arch"], includes=(work,))
    resources = {label: parse_ptxas(log, f"candidate_{label}", device["arch"]) for label in ("a", "b")}
    for label, data in resources.items():
        if (data["stack_bytes"] or data["lmem_bytes"] or data["spill_count"]
                or data["reg_count"] * dispatch[label]["block_size"] > device["regs_per_block"]
                or data["shmem_bytes"] > device["shared_mem_per_block"]):
            raise ResourceRejection(f"CUDA kernel {label} failed the ptxas resource gate: {data}")
    data = cuda.invoke(binary, device["index"], resources["a"]["reg_count"], resources["b"]["reg_count"])
    require(cuda.device_identity(data["device"]) == cuda.device_identity(device), "CUDA ABBA device mismatch")
    cuda.validate_timestamp(data.get("generated_at"))
    expected = dict(invocation_id=invocation, source_a_sha256=strings["SOURCE_A_SHA256"],
                    source_b_sha256=strings["SOURCE_B_SHA256"], baab_alternation=True,
                    timing_source="gpu_timestamp", a_parity_ok=True, b_parity_ok=True, ab_parity_ok=True,
                    requested_device_bytes=working, cold_pool_bytes=a_bytes * slots, cold_pool_slots=slots,
                    cold_pool_visited_slots=slots, cold_pool_visited_bytes=a_bytes * slots,
                    effective_iters=effective_iters)
    for key, value in expected.items():
        actual = data.get(key)
        require(type(actual) is type(value) and actual == value, f"CUDA ABBA invocation mismatch: {key}")
    if candidate.quant_type == "f16" and k == 33:
        require(data.get("exact_f16_k33_parity") is True, "missing CUDA exact F16 K=33 parity")
        expected_checksum = f16_k33_reference_checksum(m, seed)
        require(all(data.get(f"{label}_output_checksum") == expected_checksum for label in ("a", "b")),
                "CUDA F16 K=33 Python FNV checksum mismatch")
    peak = data.get("vram_peak_bytes")
    require(type(peak) is int and working + staged + data["device"]["context_bytes"] <= peak <= cap, "CUDA ABBA live memory limit")
    for label in ("a", "b"):
        times = data.get(f"samples_{label}_us")
        require(isinstance(times, list) and len(times) == rounds, "incomplete CUDA ABBA timings")
        med = statistics.median(times)
        data[label] = dict(resources[label], parity_ok=True, nmse=data[f"{label}_nmse"],
                           median_us=med, gflops=2 * m * n * k / med / 1000,
                           dispatch_width=dispatch[label]["block_size"])
    data["execution_mode"] = "scalar_fallback" if candidate.op in ("mul_mm_cm1", "mul_mmq") else "scalar"
    data["speedup_pct"] = (data["a"]["median_us"] / data["b"]["median_us"] - 1) * 100
    data["cold_pool_mib"] = cold_pool_mib
    data["cache_assisted"] = not a_bytes * slots > 4 * device["l2_cache_size"] > 0
    if data["cache_assisted"]:
        data["residency_status"] = "insufficient_budget"
    data["vram_peak_mib"] = peak / cuda.MIB
    parsed = parse_abba_result_json(data, working / cuda.MIB)
    return {**data, **asdict(parsed), "dispatch_geometry": dispatch,
            "device_uuid": device["device_uuid"], "device_name": device["name"],
            "op": candidate.op, "quant": candidate.quant_type, "shape": [m, n, k], "seed": seed,
            "mode": "abba", "rounds": rounds, "max_vram_mib": max_vram_mib,
            "a_weight_bytes": a_bytes}


def evaluate_candidate(device, base, candidate, **kwargs):
    with tempfile.TemporaryDirectory(prefix="sandrune-cuda-abba-") as temp:
        return _evaluate_in(Path(temp), device, base, candidate, **kwargs)


def baseline(profile, op, quant):
    return KernelGenome(op, quant, profile.name, warp_size=profile.warp_size,
                        block_size=min(4, profile.max_workgroup_size // profile.warp_size) * profile.warp_size,
                        f16acc=0, bm=16, bn=8, bk=16, num_rows=2, k_unroll=1)


def _space(profile, base):
    widths = [profile.warp_size * multiplier for multiplier in (1, 2, 4, 8, 16)
              if profile.warp_size * multiplier <= profile.max_workgroup_size]
    if base.op in VECTOR_OPS:
        return [replace(base, block_size=width, num_rows=rows, k_unroll=unroll)
                for width, rows, unroll in product(widths, (1, 2, 4, 8), (1, 2, 4, 8))]
    options = []
    for width, bm, bn, bk, unroll, mask in product(
            widths, (8, 16, 32), (4, 8, 16), (8, 16, 32), (1, 2, 4, 8), (0, 1, 2)):
        if 4 * (bm + bn) * bk > profile.max_shmem_bytes:
            continue
        swizzle = CuTeSwizzle(mask, 0, 0, bm.bit_length() - 1, bk.bit_length() - 1) if mask else None
        options.append(replace(base, block_size=width, bm=bm, bn=bn, bk=bk,
                               k_loop_unroll=unroll, swizzle_a=swizzle))
    return options


def _ceiling(pair, roof):
    if not roof["validation_ok"]:
        return dict(ceiling_proven=False, floor_met=False, goal_met=False,
                    calibration_status="insufficient_budget", roof_verdict="uncalibrated")
    m, n, k = pair["shape"]
    traffic = pair["a_weight_bytes"] + 2 * n * k + 4 * m * n
    flops = 2 * m * n * k
    streams = [roof[key] for key in ("stream_read_uvec4", "stream_copy_uvec4")]
    compute = roof["fma_sweep"]

    def ideal_us(sample):
        bandwidth = max(block["bytes"] / sample(block["samples_us"]) for block in streams)
        arithmetic = max(block["flops"] / sample(block["samples_us"]) for block in compute)
        return max(traffic / bandwidth, flops / arithmetic)

    bandwidth = max(block["bytes"] / statistics.median(block["samples_us"]) for block in streams)
    arithmetic = max(block["flops"] / statistics.median(block["samples_us"]) for block in compute)
    intensity = flops / traffic
    ridge = arithmetic / bandwidth
    limiting_roof = "compute" if intensity >= ridge else "dram"
    # Fastest roof and slowest candidate bound attainment from below.
    low = ideal_us(min) / max(pair["samples_b_us"])
    high = ideal_us(max) / min(pair["samples_b_us"])
    if roof.get("cache_assisted"):
        status = "insufficient_budget"
    elif pair["cache_assisted"]:
        status = "cache_assisted"
    elif not roof["dram_roof_certifiable"] or min(pair["rounds"], roof["config"]["reps"]) < 7:
        status = "uncalibrated_insufficient_samples"
    elif (len(pair["samples_b_us"]) < 7 or len(set(pair["samples_b_us"])) < 2
          or any(len(set(block["samples_us"])) < 2 for block in streams + compute)):
        status = "uncalibrated_insufficient_samples"
    elif pair.get("cold_pool_visited_bytes", 0) <= 4 * roof["l2_cache_size"]:
        status = "uncalibrated_cold_residency"
    elif limiting_roof == "compute":
        status = "valid_compute_bound"
    elif high > 1.005:
        status = "roof_under_calibrated"
    else:
        status = "valid_dram_bound"
    valid = status == "valid_dram_bound"
    return dict(ceiling_proven=valid and low >= 0.999, calibration_status=status,
                floor_met=valid and low >= 0.99, goal_met=valid and low >= 0.999,
                roof_verdict="goal_met" if valid and low >= 0.999 else
                "floor_met" if valid and low >= 0.99 else "below_floor" if valid else status,
                sol_ratio_low=low, sol_ratio_high=high, limiting_roof=limiting_roof,
                arithmetic_intensity=intensity, ridge_flop_per_byte=ridge)


def run_cuda_campaign(archive, device, args, *, roof=None):
    if roof is None:
        roof = cuda.run_probe(
            device=device["index"], size_mib=args.roof_size_mib,
            max_vram_mib=args.max_vram_mib, discovery=device,
        )
    require(type(args.max_vram_mib) is int and 1 <= args.max_vram_mib <= cuda.MAX_VRAM_MIB,
            "invalid CUDA memory cap")
    profile = bootstrap_cuda_device(device, roof, args.max_vram_mib)
    require(roof.get("vram_peak_bytes", 0) <= args.max_vram_mib * cuda.MIB,
            "CUDA roof exceeds campaign VRAM cap")
    base = baseline(profile, args.op, args.quant)
    geometry(base)
    try:
        m, n, k = _campaign_shape(device, args)
    except InsufficientBudget as exc:
        return dict(backend="cuda", admitted=False, status="insufficient_budget",
                    cache_assisted=roof["cache_assisted"], ceiling_proven=False,
                    floor_met=False, goal_met=False, calibration_status="insufficient_budget",
                    roof_verdict="uncalibrated", reason=str(exc), roof=roof)
    space = _space(profile, base)
    require(1 <= args.budget <= len(space), "CUDA budget exceeds search space")
    cold_pool = args.cold_pool_mib
    if cold_pool is None:
        cold_pool = 4 * device["l2_cache_size"] // cuda.MIB + 1
        if roof.get("cache_assisted") or cold_pool >= args.max_vram_mib:
            cold_pool = 0
    settings = dict(m=m, n=n, k=k, iters=args.iters, seed=args.seed,
                    cold_pool_mib=cold_pool, max_vram_mib=args.max_vram_mib)
    key = regime_key(profile.name, args.op, args.quant, m, n, k)

    def search(control, work):
        rng = random.Random(args.seed + int(control))
        remaining = {g.genome_id(): g for g in space}
        elites = ConstrainedMapElitesArchive()
        evaluated, rejected = 0, 0
        while evaluated < args.budget:
            require(bool(remaining), "CUDA search exhausted before reaching the hardware budget")
            if not evaluated and base.genome_id() in remaining:
                candidate = base
            elif not control and elites.populated_entries(key):
                parent = rng.choice(elites.populated_entries(key)).genome
                traits = ("block_size", "num_rows", "k_unroll") if base.op in VECTOR_OPS else (
                    "block_size", "bm", "bn", "bk", "k_loop_unroll", "swizzle_a")
                trait = rng.choice(traits)
                neighbors = [g for g in remaining.values() if all(
                    attr == trait or getattr(g, attr) == getattr(parent, attr) for attr in traits)]
                candidate = rng.choice(neighbors or list(remaining.values()))
            else:
                candidate = rng.choice(list(remaining.values()))
            del remaining[candidate.genome_id()]
            try:
                pair = _evaluate_in(work, device, base, candidate, rounds=args.rounds, **settings)
            except ResourceRejection:
                if candidate == base:
                    raise
                rejected += 1
                continue
            evaluated += 1
            bd = (candidate.block_size // profile.warp_size,
                  candidate.num_rows if base.op in VECTOR_OPS else candidate.bm,
                  candidate.swizzle_a.b_bits if candidate.swizzle_a else 0)
            elites.insert(key, ArchiveEntry(
                genome=candidate, feasible=True, eval_kind="hardware", fitness=pair["b_gflops"],
                median_us=pair["b_median_us"], gflops=pair["b_gflops"], reg_count=pair["b_reg_count"],
                shmem_bytes=pair["b_shmem_bytes"], stack_bytes=pair["b_stack_bytes"], nmse=pair["b_nmse"],
                occupancy=0.0, bd=bd, static_score=0.0,
            ))
        best = elites.best_entry(key)
        verified = _evaluate_in(work, device, base, best.genome, rounds=args.abba_rounds, **settings)
        return best, verified, elites.populated_entries(key), rejected

    with tempfile.TemporaryDirectory(prefix="sandrune-cuda-search-") as temp:
        work = Path(temp)
        try:
            best, pair, entries, rejected = search(False, work)
            control = None
            if not args.no_random:
                other, other_pair, _, control_rejected = search(True, work)
                control = dict(best_genome=other.genome.to_dict(), abba_vs_baseline=other_pair,
                               hw_evals_used=args.budget, resource_rejections=control_rejected)
        except (InsufficientBudget, cuda.CudaBudgetExceeded) as exc:
            return dict(backend="cuda", admitted=False, status="insufficient_budget",
                        cache_assisted=roof["cache_assisted"], ceiling_proven=False,
                        floor_met=False, goal_met=False, calibration_status="insufficient_budget",
                        roof_verdict="uncalibrated", reason=str(exc), roof=roof)
    receipt = dict(regime=key, device=profile.name, op=args.op, quant=args.quant,
                   backend="cuda", eval_kind="hardware", eval_source="native_cuda",
                   device_identity=dict(profile_name=profile.name, vendor=profile.vendor,
                                        arch=profile.arch, driver_backend=profile.driver_backend,
                                        device_uuid=device["device_uuid"]),
                   budget=args.budget, hw_evals_used=args.budget, seed=args.seed,
                   resource_rejections=rejected, map_elites_best=best.to_dict(), map_elites_abba=pair,
                   random_search_control=control, roof=roof, roof_sha256=_digest(canonical_json_dumps(roof)),
                   **_ceiling(pair, roof))
    admitted = pair["b_median_us"] <= pair["a_median_us"] and (
        control is None or beats_random_control(pair["speedup_pct"], other_pair["speedup_pct"])
    )
    receipt["admitted"] = admitted
    if not admitted:
        receipt.update(ceiling_proven=False, floor_met=False, goal_met=False,
                       roof_verdict="not_admitted")
    receipt = cuda.seal_receipt(receipt, dict(
        runner_sha256=cuda.file_sha256(RUNNER),
        probe_sha256=(roof.get("manifest") or {}).get("probe_sha256"),
        candidate_sha256=pair["source_b_sha256"], nvcc_version=cuda.compiler_version(),
        arch=device["arch"], invocation_id=pair["invocation_id"], shape=pair["shape"], rounds=pair["rounds"],
    ))
    if admitted:
        for entry in entries:
            archive.insert(key, entry)
        archive.abba_receipts[key] = receipt
    return receipt
