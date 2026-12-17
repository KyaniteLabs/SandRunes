#!/usr/bin/env python3
"""
SandRunes Standardized Fleet Benchmark Matrix Runner & Receipt Renderer.

Runs reproducible `llama-bench` measurements across heterogeneous GPU/Metal/Vulkan
fleet machines, optionally verifies live generation with official manufacturer
sampling parameters via `llama-cli --single-turn`, writes structured JSON receipts,
and renders clean Markdown benchmark tables for BENCHMARKS.md.

Zero external dependencies (Python 3.10+ stdlib only).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import model_recommender as mr  # noqa: E402

SCHEMA_VERSION = "sandrunes.bench_matrix.v1"
DEFAULT_SMOKE_PROMPT = "Write a concise 3-line Python function is_prime(n)."


def _escape_md_cell(value: Any) -> str:
    text = str(value if value is not None else "")
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("`", "'").replace("\n", " ").replace("\r", " ")


def apply_lib_dir(
    env: dict[str, str],
    lib_dir: str | None,
    *,
    platform_name: str | None = None,
) -> dict[str, str]:
    """Prepend shared-library directory using the host platform's loader variable."""
    out = dict(env)
    if not lib_dir:
        return out
    plat = (platform_name or sys.platform).lower()
    if plat.startswith("darwin"):
        var, sep = "DYLD_LIBRARY_PATH", ":"
    elif plat.startswith("win"):
        var, sep = "PATH", ";"
    else:
        var, sep = "LD_LIBRARY_PATH", ":"
    prev = out.get(var, "")
    out[var] = f"{lib_dir}{sep}{prev}" if prev else lib_dir
    return out


def resolve_load_mode(load_mode: str, *, platform_name: str | None = None) -> str | None:
    """Resolve -lm value: auto uses dio on Linux only (macOS/Windows omit it)."""
    norm = (load_mode or "auto").strip().lower()
    if norm == "none":
        return None
    if norm in ("dio", "read", "mmap"):
        return norm
    if norm == "auto":
        plat = (platform_name or sys.platform).lower()
        return "dio" if plat.startswith("linux") else None
    raise ValueError(f"Unsupported --load-mode {load_mode!r}; expected auto, dio, read, mmap, or none")


def parse_llama_bench_json(raw_stdout: str) -> dict[str, dict[str, Any]]:
    """Extract pp/tg mean and stddev tokens/s from `llama-bench -o json` output."""
    text = (raw_stdout or "").strip()
    if not text:
        raise ValueError("llama-bench output was empty")

    decoder = json.JSONDecoder()
    rows: list[Any] | None = None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            rows = parsed
    except json.JSONDecodeError:
        pass

    if rows is None:
        # Scan backwards for the last valid JSON array (skipping log brackets like [vulkan]).
        idx = len(text)
        while True:
            start = text.rfind("[", 0, idx)
            if start < 0:
                break
            try:
                candidate, _end = decoder.raw_decode(text, start)
                if isinstance(candidate, list) and all(isinstance(x, dict) for x in candidate):
                    rows = candidate
                    break
            except json.JSONDecodeError:
                pass
            idx = start

    if not isinstance(rows, list) or not rows:
        raise ValueError("llama-bench output did not contain a non-empty JSON result array")

    metrics: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("llama-bench JSON array element must be an object")
        if "avg_ts" not in row or ("n_prompt" not in row and "n_gen" not in row):
            raise ValueError("llama-bench JSON row missing required keys (avg_ts, n_prompt/n_gen)")
        n_prompt = int(row.get("n_prompt") or 0)
        n_gen = int(row.get("n_gen") or 0)
        if n_prompt <= 0 and n_gen <= 0:
            raise ValueError("llama-bench JSON row must have n_prompt > 0 or n_gen > 0")
        avg_ts = float(row["avg_ts"])
        std_ts = float(row.get("stddev_ts") or 0.0)
        if not math.isfinite(avg_ts) or not math.isfinite(std_ts) or avg_ts < 0.0 or std_ts < 0.0:
            raise ValueError(f"llama-bench JSON row has invalid speed metrics: avg_ts={avg_ts}, stddev_ts={std_ts}")
        if n_prompt > 0 and n_gen == 0:
            key = f"pp{n_prompt}"
        elif n_gen > 0 and n_prompt == 0:
            key = f"tg{n_gen}"
        else:
            key = f"pp{n_prompt}_tg{n_gen}"
        metrics[key] = {
            "avg_ts": round(avg_ts, 2),
            "stddev_ts": round(std_ts, 2),
            "n_depth": int(row.get("n_depth") or 0),
        }
    if not metrics:
        raise ValueError("llama-bench output contained no usable metric rows")
    return metrics


def build_bench_command(
    *,
    bench_bin: str,
    model_path: str,
    device: str | None,
    pp: int,
    tg: int,
    reps: int,
    depth: int = 0,
    kv_type: str = "f16",
    ngl: int = 99,
    flash_attn: int = 1,
    load_mode: str = "auto",
    platform_name: str | None = None,
) -> list[str]:
    if pp <= 0 or tg <= 0 or reps <= 0 or depth < 0:
        raise ValueError(f"Invalid benchmark dimensions: pp={pp}, tg={tg}, reps={reps}, depth={depth}")
    cmd = [bench_bin, "-m", model_path, "-ngl", str(ngl), "-fa", str(flash_attn)]
    lm = resolve_load_mode(load_mode, platform_name=platform_name)
    if lm:
        cmd.extend(["-lm", lm])
    if device and device.lower() != "auto":
        cmd.extend(["-dev", device])
    cmd.extend(["-p", str(pp), "-n", str(tg), "-d", str(depth), "-r", str(reps)])
    if kv_type and kv_type != "f16":
        cmd.extend(["-ctk", kv_type, "-ctv", kv_type])
    cmd.extend(["-o", "json"])
    return cmd


def build_sampling_smoke_command(
    *,
    cli_bin: str,
    model_path: str,
    device: str | None,
    prompt: str,
    n_predict: int,
    ctx: int,
    kv_type: str,
    mode: str = "auto",
    ngl: int = 99,
) -> tuple[list[str], dict[str, Any] | None]:
    """Build a non-interactive llama-cli smoke command using official manufacturer sampling flags."""
    if n_predict <= 0 or ctx <= 0:
        raise ValueError(f"Invalid smoke parameters: n_predict={n_predict}, ctx={ctx}")
    spec = mr.lookup_sampling_profile(Path(model_path).name, mode=mode)
    cmd = [
        cli_bin,
        "-m", model_path,
        "-ngl", str(ngl),
        "-fa", "on",
        "-c", str(ctx),
        "-n", str(n_predict),
        "--single-turn",
        "--no-display-prompt",
        "-p", prompt,
    ]
    if device and device.lower() != "auto":
        cmd.extend(["-dev", device])
    if kv_type and kv_type != "f16":
        cmd.extend(["-ctk", kv_type, "-ctv", kv_type])
    if spec is not None:
        cmd.extend(spec.to_cli_flags())
    return cmd, mr.sampling_spec_to_dict(spec)


def run_sampling_smoke(
    *,
    cli_bin: str,
    model_path: str,
    device: str | None,
    kv_type: str = "f16",
    prompt: str = DEFAULT_SMOKE_PROMPT,
    n_predict: int = 64,
    ctx: int = 2048,
    mode: str = "auto",
    env: dict[str, str] | None = None,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Execute a live non-interactive llama-cli smoke test with official manufacturer sampling."""
    cmd, sampling_dict = build_sampling_smoke_command(
        cli_bin=cli_bin,
        model_path=model_path,
        device=device,
        prompt=prompt,
        n_predict=n_predict,
        ctx=ctx,
        kv_type=kv_type,
        mode=mode,
    )
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"llama-cli binary not found at {cli_bin!r}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"llama-cli smoke timed out after {timeout_s}s for {Path(model_path).name}") from exc
    except OSError as exc:
        raise RuntimeError(f"Failed to execute llama-cli ({cli_bin!r}): {exc}") from exc

    output = (proc.stdout or "").strip()
    ok = proc.returncode == 0 and bool(output)
    return {
        "ran": True,
        "ok": ok,
        "returncode": proc.returncode,
        "n_predict": n_predict,
        "output_preview": output[:200],
        "error": "" if ok else ((proc.stderr or proc.stdout or "empty generation output").strip()[:300]),
        "sampling": sampling_dict,
    }


def run_bench_entry(
    *,
    bench_bin: str,
    model_path: str,
    device: str | None,
    pp: int,
    tg: int,
    reps: int,
    depth: int = 0,
    kv_type: str = "f16",
    load_mode: str = "auto",
    platform_name: str | None = None,
    env: dict[str, str] | None = None,
    timeout_s: int = 600,
    cli_bin: str | None = None,
    smoke_mode: str = "auto",
    smoke_prompt: str = DEFAULT_SMOKE_PROMPT,
    smoke_n_predict: int = 64,
    smoke_ctx: int = 2048,
    smoke_timeout_s: int = 180,
) -> dict[str, Any]:
    cmd = build_bench_command(
        bench_bin=bench_bin,
        model_path=model_path,
        device=device,
        pp=pp,
        tg=tg,
        reps=reps,
        depth=depth,
        kv_type=kv_type,
        load_mode=load_mode,
        platform_name=platform_name,
    )
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"llama-bench binary not found at {bench_bin!r}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"llama-bench timed out after {timeout_s}s for {Path(model_path).name}") from exc
    except OSError as exc:
        raise RuntimeError(f"Failed to execute llama-bench ({bench_bin!r}): {exc}") from exc

    if proc.returncode != 0:
        raise RuntimeError(
            f"llama-bench failed (rc={proc.returncode}) for {Path(model_path).name}: "
            f"{(proc.stderr or proc.stdout).strip()[:400]}"
        )
    metrics = parse_llama_bench_json(proc.stdout)
    pp_key = f"pp{pp}"
    tg_key = f"tg{tg}"
    if pp_key not in metrics or tg_key not in metrics:
        raise RuntimeError(
            f"llama-bench output for {Path(model_path).name} missing expected keys "
            f"{pp_key}/{tg_key} (got: {sorted(metrics.keys())})"
        )

    model_name = Path(model_path).name
    size_gib = 0.0
    try:
        size_gib = round(Path(model_path).stat().st_size / (1024.0 ** 3), 2)
    except OSError:
        pass
    spec = mr.lookup_sampling_profile(model_name, mode=smoke_mode)

    if cli_bin:
        smoke = run_sampling_smoke(
            cli_bin=cli_bin,
            model_path=model_path,
            device=device,
            kv_type=kv_type,
            prompt=smoke_prompt,
            n_predict=smoke_n_predict,
            ctx=max(smoke_ctx, depth + smoke_n_predict + 256),
            mode=smoke_mode,
            env=env,
            timeout_s=smoke_timeout_s,
        )
        if not smoke["ok"]:
            raise RuntimeError(
                f"llama-cli sampling smoke failed for {model_name} (rc={smoke['returncode']}): {smoke['error']}"
            )
    else:
        smoke = {"ran": False, "ok": None, "reason": "cli_bin_not_provided"}

    return {
        "model_file": model_name,
        "quant": mr.infer_quant_tag(model_name),
        "size_gib": size_gib,
        "device": device or "auto",
        "kv_type": kv_type,
        "depth": depth,
        "pp": pp,
        "tg": tg,
        "reps": reps,
        "metrics": metrics,
        "sampling": mr.sampling_spec_to_dict(spec),
        "smoke": smoke,
    }


def render_sampling_reference_markdown() -> str:
    """Render the official manufacturer sampling parameter table from model_recommender.py."""
    lines = [
        "| Model Family | Mode | Temp | Top-P | Top-K | Min-P | Presence Penalty | Repeat Penalty | Official Source |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for family, presets in mr.FAMILY_SAMPLING_PROFILES.items():
        for mode, spec in presets.items():
            lines.append(
                f"| **{_escape_md_cell(family)}** | `{_escape_md_cell(mode)}` | `{spec.temp:g}` | `{spec.top_p:g}` | "
                f"`{spec.top_k}` | `{spec.min_p:g}` | `{spec.presence_penalty:g}` | "
                f"`{spec.repeat_penalty:g}` | {_escape_md_cell(spec.source)} |"
            )
    return "\n".join(lines)


def _format_speed_cell(metric: Any) -> str:
    if not isinstance(metric, dict):
        return "n/a"
    avg = metric.get("avg_ts")
    std = metric.get("stddev_ts", 0.0)
    if not isinstance(avg, (int, float)) or not isinstance(std, (int, float)):
        raise ValueError(f"Non-numeric speed metric in receipt: {metric!r}")
    if not math.isfinite(avg) or not math.isfinite(std):
        raise ValueError(f"Non-finite speed metric in receipt: {metric!r}")
    return f"**{float(avg):.2f}** +/- {float(std):.2f} t/s"


def render_receipts_markdown(receipts: list[dict[str, Any]]) -> str:
    """Render validated benchmark receipt JSON dicts into readable Markdown tables."""
    if not receipts:
        raise ValueError("At least one benchmark receipt is required")
    lines: list[str] = []
    for rec in receipts:
        if not isinstance(rec, dict):
            raise ValueError("Benchmark receipt must be a JSON object")
        schema = rec.get("schema")
        if schema != SCHEMA_VERSION:
            raise ValueError(f"Unsupported receipt schema {schema!r} (expected {SCHEMA_VERSION!r})")
        results = rec.get("results")
        if not isinstance(results, list) or not results:
            raise ValueError("Benchmark receipt must contain a non-empty 'results' list")

        machine = _escape_md_cell(rec.get("machine_label") or rec.get("machine_id") or "Unknown Machine")
        driver = _escape_md_cell(rec.get("driver_label") or "")
        commit = _escape_md_cell(rec.get("commit") or "")
        recorded = _escape_md_cell(rec.get("recorded_utc") or "")
        header = f"### {machine}"
        if driver:
            header += f" ({driver})"
        lines.append(header)
        if commit:
            lines.append(f"- Commit: `{commit}` | Recorded: `{recorded}`")
        lines.append("")

        pp_vals = {int(r.get("pp", 512)) for r in results if isinstance(r, dict)}
        tg_vals = {int(r.get("tg", 64)) for r in results if isinstance(r, dict)}
        pp_hdr = f"Prompt (`pp{next(iter(pp_vals))}`)" if len(pp_vals) == 1 else "Prompt"
        tg_hdr = f"Generation (`tg{next(iter(tg_vals))}`)" if len(tg_vals) == 1 else "Generation"
        lines.append(f"| Model | Quant | KV / Depth | {pp_hdr} | {tg_hdr} | Smoke |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | :---: |")
        for r in results:
            if not isinstance(r, dict):
                raise ValueError("Receipt result entry must be an object")
            m = r.get("metrics")
            if not isinstance(m, dict):
                raise ValueError("Receipt result entry missing 'metrics' object")
            pp_n = int(r.get("pp", 512))
            tg_n = int(r.get("tg", 64))
            pp_s = _format_speed_cell(m.get(f"pp{pp_n}"))
            tg_s = _format_speed_cell(m.get(f"tg{tg_n}"))
            kv_s = f"`{_escape_md_cell(r.get('kv_type', 'f16'))}` d={int(r.get('depth', 0))}"
            smoke = r.get("smoke")
            if isinstance(smoke, dict) and smoke.get("ran"):
                smoke_s = "PASS" if smoke.get("ok") else "FAIL"
            else:
                smoke_s = "skipped"
            lines.append(
                f"| `{_escape_md_cell(r.get('model_file', ''))}` | `{_escape_md_cell(r.get('quant', ''))}` "
                f"| {kv_s} | {pp_s} | {tg_s} | {smoke_s} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]
    except ValueError as exc:
        raise SystemExit(f"ERROR: invalid --depths list: {exc}")
    kv_types = [x.strip().lower() for x in args.kv_types.split(",") if x.strip()]
    if not depths or not kv_types:
        raise SystemExit("ERROR: --depths and --kv-types must be non-empty comma-separated lists")
    if len(depths) != len(kv_types):
        raise SystemExit("ERROR: --depths and --kv-types must have the same number of comma-separated items")
    if any(d < 0 for d in depths):
        raise SystemExit("ERROR: --depths values must be >= 0")
    if args.pp <= 0 or args.tg <= 0 or args.reps <= 0:
        raise SystemExit("ERROR: --pp, --tg, and --reps must be positive integers")
    if args.timeout <= 0:
        raise SystemExit("ERROR: --timeout must be a positive integer")
    if not args.models:
        raise SystemExit("ERROR: at least one model path is required")

    env = apply_lib_dir(os.environ.copy(), args.lib_dir)
    if args.vk_icd:
        env["VK_DRIVER_FILES"] = args.vk_icd
    if args.hk_coopmat:
        env["HK_ENABLE_COOPMAT"] = "1"

    results: list[dict[str, Any]] = []
    try:
        for model_path in args.models:
            for depth, kv_type in zip(depths, kv_types):
                entry = run_bench_entry(
                    bench_bin=args.bench_bin,
                    model_path=model_path,
                    device=args.device,
                    pp=args.pp,
                    tg=args.tg,
                    reps=args.reps,
                    depth=depth,
                    kv_type=kv_type,
                    load_mode=args.load_mode,
                    env=env,
                    timeout_s=args.timeout,
                    cli_bin=args.cli_bin,
                    smoke_mode=args.sampling_mode,
                    smoke_n_predict=args.smoke_tokens,
                    smoke_timeout_s=args.timeout,
                )
                results.append(entry)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}")

    receipt = {
        "schema": SCHEMA_VERSION,
        "machine_id": args.machine_id,
        "machine_label": args.machine_label or args.machine_id,
        "driver_label": args.driver_label,
        "commit": args.commit,
        "platform": f"{platform.system()} {platform.machine()}",
        "recorded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "results": results,
    }
    payload = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    receipts: list[dict[str, Any]] = []
    try:
        for p in args.receipts:
            receipts.append(json.loads(Path(p).read_text(encoding="utf-8")))
        out = render_receipts_markdown(receipts)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"ERROR: failed to render receipts: {exc}")
    if args.include_sampling:
        out += "\n## Official Manufacturer Sampling Parameters\n\n" + render_sampling_reference_markdown() + "\n"
    print(out, end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SandRunes fleet benchmark runner & receipt renderer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="Run standardized llama-bench matrix and emit JSON receipt")
    pr.add_argument("--bench-bin", required=True, help="Path to llama-bench executable")
    pr.add_argument("--cli-bin", default=None, help="Optional path to llama-cli to run live sampling smoke checks")
    pr.add_argument("--lib-dir", default=None, help="Optional shared-library directory")
    pr.add_argument("--device", default="auto")
    pr.add_argument("--load-mode", default="auto", choices=("auto", "dio", "read", "mmap", "none"))
    pr.add_argument("--sampling-mode", default="auto", choices=("auto", "thinking", "coding", "instruct", "off"))
    pr.add_argument("--smoke-tokens", type=int, default=64)
    pr.add_argument("--timeout", type=int, default=600)
    pr.add_argument("--machine-id", required=True)
    pr.add_argument("--machine-label", default="")
    pr.add_argument("--driver-label", default="")
    pr.add_argument("--commit", default="")
    pr.add_argument("--vk-icd", default=None)
    pr.add_argument("--hk-coopmat", action="store_true")
    pr.add_argument("--pp", type=int, default=512)
    pr.add_argument("--tg", type=int, default=64)
    pr.add_argument("--reps", type=int, default=3)
    pr.add_argument("--depths", default="0", help="Comma-separated context depths (e.g. 0,4096)")
    pr.add_argument("--kv-types", default="f16", help="Comma-separated KV types matching --depths (e.g. f16,iq4_nl)")
    pr.add_argument("--out-json", default=None)
    pr.add_argument("models", nargs="+")
    pr.set_defaults(fn=_cmd_run)

    pm = sub.add_parser("render", help="Render benchmark JSON receipts into Markdown tables")
    pm.add_argument("--include-sampling", action="store_true")
    pm.add_argument("receipts", nargs="+")
    pm.set_defaults(fn=_cmd_render)

    ps = sub.add_parser("sampling-table", help="Print official manufacturer sampling Markdown table")
    ps.set_defaults(fn=lambda _a: (print(render_sampling_reference_markdown()), 0)[1])

    args = parser.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
