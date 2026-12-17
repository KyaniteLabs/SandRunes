"""Local macOS Metal search with a fresh paired verification of the winner."""

from dataclasses import asdict, replace
from pathlib import Path
import hashlib
import json
import math
import re
import statistics
import random
import subprocess
import tempfile
import uuid

from ..bench_memory_roof import validate_generated_at, _reject_json_constant
from ..bench_metal_roof import build_metal_binary
from .device_profiles import (
    matches_roof_device, metal_slc_floor, normalize_device_uuid, register_bootstrapped_profile,
)
from .hardware_eval import beats_random_control, parse_abba_result_json
from .kernel_space import KernelGenome
from .map_elites import ArchiveEntry, regime_key
from .msl_emitter import emit_msl, geometry


def invocation_fields(base, candidate, m, n, k, seed):
    fields = dict(op=candidate.op, dtype=candidate.quant_type, m=m, n=n, k=k, seed=seed,
                  dispatch_geometry={})
    for key, g in (("a", base), ("b", candidate)):
        bm, bn, _, _ = geometry(g)
        fields["dispatch_geometry"][key] = dict(tg=g.block_size, bm=bm, bn=bn)
        fields[f"source_{key}_sha256"] = hashlib.sha256(emit_msl(g).encode("ascii")).hexdigest()
    return fields


def verify_binding(raw, expected):
    for key, value in expected.items():
        if json.dumps(raw.get(key), sort_keys=True) != json.dumps(value, sort_keys=True):
            raise RuntimeError(f"Metal invocation mismatch: {key}")


def baseline_metal_genome(profile, op, quant):
    simd = profile.warp_size
    block = (min(profile.max_workgroup_size, max(simd, 128)) // simd) * simd
    return KernelGenome(op, quant, profile.name, bm=16, bn=16, f16acc=0, warp_size=simd, block_size=block)


def run_metal_campaign(archive, profile, args, expected_uuid=None):
    register_bootstrapped_profile(profile)
    if expected_uuid is not None:
        expected_uuid = normalize_device_uuid(expected_uuid)
    key = regime_key(profile.name, args.op, args.quant, args.m, args.n, args.k)
    vector = args.op == "mul_mat_vec_fp"
    base = baseline_metal_genome(profile, args.op, args.quant)
    geometry(base)
    widths = tuple(profile.warp_size * group for group in (1, 2, 4, 8, 16)
                   if profile.warp_size * group <= profile.max_workgroup_size)
    choices = dict(block_size=widths, f16acc=(0, 1) if args.quant == "f16" else (0,))
    if vector:
        choices.update(num_rows=(1, 2, 4, 8, 16), k_unroll=(1, 2, 4, 8))
    else:
        choices.update(
            bm=(8, 16, 32, 64),
            bn=(4, 8, 16, 32, 64),
            bk=(8, 16, 32, 64),
            k_loop_unroll=(1, 2, 4, 8),
        )
    if min(args.m, args.n, args.k, args.iters) < 1 or args.cold_pool_mib < 0:
        raise ValueError("invalid Metal shape, iterations or cold pool")
    if min(args.rounds, args.abba_rounds) < 2:
        raise ValueError("at least two rounds required for BAAB alternation")
    if args.budget < 1:
        raise ValueError("positive budget required")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        runner = args.metal_runner or work / "metal_runner"
        if not args.metal_runner:
            build_metal_binary(Path(__file__).with_name("metal_runner.mm"), runner)

        pending = []

        def evaluate(g, rounds):
            nonlocal expected_uuid
            expected = invocation_fields(base, g, args.m, args.n, args.k, args.seed)
            expected.update(invocation_id=uuid.uuid4().hex, device_index=args.gpu_index,
                            timing_source="gpu_timestamp", baab_alternation=True, mode="abba")
            cmd = [
                str(runner.resolve()),
                "--op", args.op, "--invocation-id", expected["invocation_id"],
                "--m",
                str(args.m),
                "--n",
                str(args.n),
                "--k",
                str(args.k),
                "--quant",
                args.quant,
                "--device",
                str(args.gpu_index),
                "--rounds",
                str(rounds),
                "--iters",
                str(args.iters),
                "--seed",
                str(args.seed),
                "--cold-pool-mib",
                str(args.cold_pool_mib),
            ]
            if profile.warp_size != 32:
                cmd.extend(["--simd-width", str(profile.warp_size)])
            for suffix, genome in (("", base), ("-b", g)):
                path = work / f"candidate{suffix}.metal"
                path.write_text(emit_msl(genome), encoding="ascii")
                bm, bn, _, _ = geometry(genome)
                cmd.extend(
                    [
                        "--source" + suffix,
                        str(path),
                        "--tg" + suffix,
                        str(genome.block_size),
                        "--bm" + suffix,
                        str(bm),
                        "--bn" + suffix,
                        str(bn),
                    ]
                )
            raw = json.loads(subprocess.check_output(cmd, text=True, timeout=1800),
                             parse_constant=_reject_json_constant)
            validate_generated_at(raw, args.max_receipt_age_hours)
            item = 2 if args.quant == "f16" else 4
            payload = args.m * args.k * item
            slots = max(1, ((args.cold_pool_mib << 20) + payload - 1) // payload)
            working = slots * payload + args.n * args.k * item + args.m * args.n * 4
            expected.update(cold_pool_mib=args.cold_pool_mib, cold_pool_slots=slots,
                            cold_pool_visited_slots=slots, cold_pool_bytes=slots * payload,
                            effective_iters=((args.iters + slots - 1) // slots) * slots,
                            working_set_bytes=working,
                            throttled=False, low_power=False)
            expected["cache_assisted"] = working <= metal_slc_floor(raw.get("device_name"))
            verify_binding(raw, expected)
            for key in ("power_before", "power_after"):
                state = raw.get(key)
                if (not isinstance(state, dict) or state.get("low_power") is not False
                        or type(state.get("thermal_state")) is not int or state["thermal_state"] not in (0, 1)):
                    raise RuntimeError("Metal thermal or low-power state unsuitable")
            result = parse_abba_result_json(raw, 0)
            if (not isinstance(result.device_uuid, str) or not re.fullmatch("[0-9a-f]{32}", result.device_uuid) or not int(result.device_uuid, 16)
                    or (expected_uuid is not None and expected_uuid != result.device_uuid)):
                raise RuntimeError("Metal device UUID mismatch")
            expected_uuid = result.device_uuid
            for key in ("a", "b"):
                samples = raw[f"samples_{key}_us"]
                if len(samples) != rounds:
                    raise RuntimeError("incomplete Metal ABBA samples")
                us = statistics.median(samples)
                rate = 2 * args.m * args.n * args.k / us / 1000
                if not (math.isclose(getattr(result, key + "_median_us"), us)
                        and math.isclose(getattr(result, key + "_gflops"), rate)):
                    raise RuntimeError("inconsistent Metal throughput")
                result = replace(result, **{key + "_median_us": us, key + "_gflops": rate})
            if not math.isclose(result.speedup_pct, (result.a_median_us / result.b_median_us - 1) * 100,
                                abs_tol=1e-8):
                raise RuntimeError("inconsistent Metal speedup")
            if not matches_roof_device(profile, {
                "vendor_id": 0x106B, "name": result.device_name, "device_uuid": result.device_uuid,
            }):
                raise RuntimeError("Metal device does not match requested profile")
            if not result.a_parity_ok:
                raise RuntimeError("Metal baseline failed parity")
            return result, {**expected, "samples_a_us": raw["samples_a_us"],
                            "power_before": raw["power_before"], "power_after": raw["power_after"]}

        def search(control):
            rng = random.Random(args.seed + int(control))
            seen = set()
            elites = {}
            for _ in range(args.budget):
                for attempt in range(100):
                    parent = (
                        rng.choice(list(elites.values())).genome if elites else base
                    )
                    fields = (
                        choices
                        if control or attempt >= 10
                        else [rng.choice(list(choices))]
                    )
                    g = (
                        replace(parent, **{f: rng.choice(choices[f]) for f in fields})
                        if seen
                        else base
                    )
                    if g.genome_id() not in seen:
                        break
                else:
                    raise ValueError("Metal search space exhausted")
                seen.add(g.genome_id())
                result, _ = evaluate(g, args.rounds)
                if not (result.a_parity_ok and result.b_parity_ok and result.ab_parity_ok
                        and result.b_median_us <= result.a_median_us):
                    continue
                bd = (g.block_size // profile.warp_size, g.num_rows if vector else g.bm, g.f16acc)
                entry = ArchiveEntry(
                    g,
                    True,
                    "hardware",
                    result.b_gflops,
                    result.b_median_us,
                    result.b_gflops,
                    None,
                    result.b_shmem_bytes,
                    None,
                    result.b_nmse,
                    0.0,
                    bd,
                    0.0,
                )
                if not control:
                    pending.append(entry)
                if bd not in elites or entry.fitness > elites[bd].fitness:
                    elites[bd] = entry
            if not elites:
                raise RuntimeError("no parity-valid Metal candidate")
            # The archive serializes cells in sorted key order. Break ties the same way.
            best = min(elites.values(), key=lambda e: (-e.fitness, archive._cell_key(e.bd)))
            verified, evidence = evaluate(best.genome, args.abba_rounds)
            if not (verified.a_parity_ok and verified.b_parity_ok and verified.ab_parity_ok):
                raise RuntimeError("Metal winner failed fresh parity verification")
            return best, {**asdict(verified), **evidence}

        best, abba = search(False)
        random_control = None
        if not args.no_random:
            other, pair = search(True)
            random_control = {"best_genome": other.genome.to_dict(), "abba_vs_baseline": pair}
        receipt = {
            "regime": key,
            "device": profile.name,
            "op": args.op,
            "quant": args.quant,
            "eval_kind": "hardware",
            "eval_source": "native_metal",
            "device_identity": {
                "profile_name": profile.name,
                "vendor": profile.vendor,
                "arch": profile.arch,
                "driver_backend": profile.driver_backend,
            },
            "seed": args.seed,
            "budget": args.budget,
            "hw_evals_used": args.budget,
            "map_elites_best": best.to_dict(),
            "map_elites_abba": abba,
            "random_search_control": random_control,
        }
        admitted = abba["b_median_us"] <= abba["a_median_us"] and (
            random_control is None or beats_random_control(abba["speedup_pct"], pair["speedup_pct"])
        )
        receipt["admitted"] = admitted
        if admitted:
            for entry in pending:
                archive.insert(key, entry)
            archive.abba_receipts[key] = receipt
        return receipt
