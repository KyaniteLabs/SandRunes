#!/usr/bin/env python3
"""Standardized fleet benchmark matrix runner and Markdown receipt renderer."""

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

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import model_recommender as mr  # noqa: E402

SCHEMA_VERSION = "sandrunes.bench_matrix.v1"
DEFAULT_SMOKE_PROMPT = "Write a concise 3-line Python function is_prime(n)."


def _escape_md_cell(value: Any) -> str:
    return str("" if value is None else value).replace("\\", "\\\\").replace("|", "\\|").replace("`", "'").replace("\n", " ").replace("\r", " ")


def apply_lib_dir(env: dict[str, str], lib_dir: str | None, *, platform_name: str | None = None) -> dict[str, str]:
    out = dict(env)
    if not lib_dir:
        return out
    plat = (platform_name or sys.platform).lower()
    var, sep = ("DYLD_LIBRARY_PATH", ":") if plat.startswith("darwin") else (("PATH", ";") if plat.startswith("win") else ("LD_LIBRARY_PATH", ":"))
    out[var] = f"{lib_dir}{sep}{out[var]}" if out.get(var) else lib_dir
    return out


def resolve_load_mode(load_mode: str, *, platform_name: str | None = None) -> str | None:
    norm = (load_mode or "auto").strip().lower()
    if norm == "none":
        return None
    if norm in ("dio", "read", "mmap"):
        return norm
    if norm == "auto":
        return "dio" if (platform_name or sys.platform).lower().startswith("linux") else None
    raise ValueError(f"Unsupported --load-mode {load_mode!r}; expected auto, dio, read, mmap, or none")


def parse_llama_bench_json(raw_stdout: str) -> dict[str, dict[str, Any]]:
    text = (raw_stdout or "").strip()
    if not text:
        raise ValueError("llama-bench output was empty")
    rows: list[Any] | None = None
    try:
        parsed = json.loads(text)
        rows = parsed if isinstance(parsed, list) else None
    except json.JSONDecodeError:
        pass
    if rows is None:
        dec, idx = json.JSONDecoder(), len(text)
        while (start := text.rfind("[", 0, idx)) >= 0:
            try:
                cand, _ = dec.raw_decode(text, start)
                if isinstance(cand, list) and all(isinstance(x, dict) for x in cand):
                    rows = cand
                    break
            except json.JSONDecodeError:
                pass
            idx = start
    if not isinstance(rows, list) or not rows:
        raise ValueError("llama-bench output did not contain a non-empty JSON result array")
    metrics: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or "avg_ts" not in row or ("n_prompt" not in row and "n_gen" not in row):
            raise ValueError("llama-bench JSON row missing required keys (avg_ts, n_prompt/n_gen)")
        np_, ng = int(row.get("n_prompt") or 0), int(row.get("n_gen") or 0)
        if np_ <= 0 and ng <= 0:
            raise ValueError("llama-bench JSON row must have n_prompt > 0 or n_gen > 0")
        avg, std = float(row["avg_ts"]), float(row.get("stddev_ts") or 0.0)
        if not (math.isfinite(avg) and math.isfinite(std)) or avg < 0.0 or std < 0.0:
            raise ValueError(f"llama-bench JSON row has invalid speed metrics: avg_ts={avg}, stddev_ts={std}")
        key = f"pp{np_}" if (np_ > 0 and ng == 0) else (f"tg{ng}" if (ng > 0 and np_ == 0) else f"pp{np_}_tg{ng}")
        metrics[key] = {"avg_ts": round(avg, 2), "stddev_ts": round(std, 2), "n_depth": int(row.get("n_depth") or 0)}
    return metrics


def _run_subprocess(cmd: list[str], label: str, model_name: str, env: dict[str, str] | None, timeout_s: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env, timeout=timeout_s, check=False)
    except FileNotFoundError as exc:
        raise RuntimeError(f"{label} binary not found at {cmd[0]!r}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{label} timed out after {timeout_s}s for {model_name}") from exc
    except OSError as exc:
        raise RuntimeError(f"Failed to execute {label} ({cmd[0]!r}): {exc}") from exc


def build_bench_command(*, bench_bin: str, model_path: str, device: str | None, pp: int, tg: int, reps: int, depth: int = 0, kv_type: str = "f16", ngl: int = 99, flash_attn: int = 1, load_mode: str = "auto", platform_name: str | None = None) -> list[str]:
    if pp <= 0 or tg <= 0 or reps <= 0 or depth < 0:
        raise ValueError(f"Invalid benchmark dimensions: pp={pp}, tg={tg}, reps={reps}, depth={depth}")
    cmd = [bench_bin, "-m", model_path, "-ngl", str(ngl), "-fa", str(flash_attn)]
    if (lm := resolve_load_mode(load_mode, platform_name=platform_name)):
        cmd.extend(["-lm", lm])
    if device and device.lower() != "auto":
        cmd.extend(["-dev", device])
    cmd.extend(["-p", str(pp), "-n", str(tg), "-d", str(depth), "-r", str(reps)])
    if kv_type and kv_type != "f16":
        cmd.extend(["-ctk", kv_type, "-ctv", kv_type])
    return [*cmd, "-o", "json"]


def build_sampling_smoke_command(*, cli_bin: str, model_path: str, device: str | None, prompt: str, n_predict: int, ctx: int, kv_type: str, mode: str = "auto", ngl: int = 99) -> tuple[list[str], dict[str, Any] | None]:
    if n_predict <= 0 or ctx <= 0:
        raise ValueError(f"Invalid smoke parameters: n_predict={n_predict}, ctx={ctx}")
    spec = mr.lookup_sampling_profile(Path(model_path).name, mode=mode)
    cmd = [cli_bin, "-m", model_path, "-ngl", str(ngl), "-fa", "on", "-c", str(ctx), "-n", str(n_predict), "--single-turn", "--no-display-prompt", "-p", prompt]
    if device and device.lower() != "auto":
        cmd.extend(["-dev", device])
    if kv_type and kv_type != "f16":
        cmd.extend(["-ctk", kv_type, "-ctv", kv_type])
    if spec is not None:
        cmd.extend(spec.to_cli_flags())
    return cmd, mr.sampling_spec_to_dict(spec)


def run_sampling_smoke(*, cli_bin: str, model_path: str, device: str | None, kv_type: str = "f16", prompt: str = DEFAULT_SMOKE_PROMPT, n_predict: int = 64, ctx: int = 2048, mode: str = "auto", env: dict[str, str] | None = None, timeout_s: int = 180) -> dict[str, Any]:
    cmd, sampling = build_sampling_smoke_command(cli_bin=cli_bin, model_path=model_path, device=device, prompt=prompt, n_predict=n_predict, ctx=ctx, kv_type=kv_type, mode=mode)
    proc = _run_subprocess(cmd, "llama-cli", Path(model_path).name, env, timeout_s)
    output = (proc.stdout or "").strip()
    ok = proc.returncode == 0 and bool(output)
    return {"ran": True, "ok": ok, "returncode": proc.returncode, "n_predict": n_predict, "output_preview": output[:200], "error": "" if ok else ((proc.stderr or proc.stdout or "empty generation output").strip()[:300]), "sampling": sampling}


def run_bench_entry(*, bench_bin: str, model_path: str, device: str | None, pp: int, tg: int, reps: int, depth: int = 0, kv_type: str = "f16", load_mode: str = "auto", platform_name: str | None = None, env: dict[str, str] | None = None, timeout_s: int = 600, cli_bin: str | None = None, smoke_mode: str = "auto", smoke_prompt: str = DEFAULT_SMOKE_PROMPT, smoke_n_predict: int = 64, smoke_ctx: int = 2048, smoke_timeout_s: int = 180) -> dict[str, Any]:
    name = Path(model_path).name
    cmd = build_bench_command(bench_bin=bench_bin, model_path=model_path, device=device, pp=pp, tg=tg, reps=reps, depth=depth, kv_type=kv_type, load_mode=load_mode, platform_name=platform_name)
    proc = _run_subprocess(cmd, "llama-bench", name, env, timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed (rc={proc.returncode}) for {name}: {(proc.stderr or proc.stdout).strip()[:400]}")
    metrics = parse_llama_bench_json(proc.stdout)
    if f"pp{pp}" not in metrics or f"tg{tg}" not in metrics:
        raise RuntimeError(f"llama-bench output for {name} missing expected keys pp{pp}/tg{tg} (got: {sorted(metrics)})")
    try:
        size_gib = round(Path(model_path).stat().st_size / (1024.0 ** 3), 2)
    except OSError:
        size_gib = 0.0
    if cli_bin:
        smoke = run_sampling_smoke(cli_bin=cli_bin, model_path=model_path, device=device, kv_type=kv_type, prompt=smoke_prompt, n_predict=smoke_n_predict, ctx=max(smoke_ctx, depth + smoke_n_predict + 256), mode=smoke_mode, env=env, timeout_s=smoke_timeout_s)
        if not smoke["ok"]:
            raise RuntimeError(f"llama-cli sampling smoke failed for {name} (rc={smoke['returncode']}): {smoke['error']}")
    else:
        smoke = {"ran": False, "ok": None, "reason": "cli_bin_not_provided"}
    return {
        "model_file": name, "quant": mr.infer_quant_tag(name), "size_gib": size_gib, "device": device or "auto",
        "kv_type": kv_type, "depth": depth, "pp": pp, "tg": tg, "reps": reps, "metrics": metrics,
        "sampling": mr.sampling_spec_to_dict(mr.lookup_sampling_profile(name, mode=smoke_mode)), "smoke": smoke,
    }


def render_sampling_reference_markdown() -> str:
    lines = ["| Model Family | Mode | Temp | Top-P | Top-K | Min-P | Presence Penalty | Repeat Penalty | Official Source |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"]
    for fam, presets in mr.FAMILY_SAMPLING_PROFILES.items():
        for mode, sp in presets.items():
            lines.append(f"| **{_escape_md_cell(fam)}** | `{_escape_md_cell(mode)}` | `{sp.temp:g}` | `{sp.top_p:g}` | `{sp.top_k}` | `{sp.min_p:g}` | `{sp.presence_penalty:g}` | `{sp.repeat_penalty:g}` | {_escape_md_cell(sp.source)} |")
    return "\n".join(lines)


def _format_speed_cell(metric: Any) -> str:
    if not isinstance(metric, dict):
        return "n/a"
    avg, std = metric.get("avg_ts"), metric.get("stddev_ts", 0.0)
    if not isinstance(avg, (int, float)) or not isinstance(std, (int, float)) or not (math.isfinite(avg) and math.isfinite(std)):
        raise ValueError(f"Invalid speed metric in receipt: {metric!r}")
    return f"**{float(avg):.2f}** +/- {float(std):.2f} t/s"


def render_receipts_markdown(receipts: list[dict[str, Any]]) -> str:
    if not receipts:
        raise ValueError("At least one benchmark receipt is required")
    lines: list[str] = []
    for rec in receipts:
        if not isinstance(rec, dict) or rec.get("schema") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported receipt schema (expected {SCHEMA_VERSION!r})")
        results = rec.get("results")
        if not isinstance(results, list) or not results:
            raise ValueError("Benchmark receipt must contain a non-empty 'results' list")
        drv = _escape_md_cell(rec.get("driver_label") or "")
        lines.append(f"### {_escape_md_cell(rec.get('machine_label') or rec.get('machine_id') or 'Unknown Machine')}" + (f" ({drv})" if drv else ""))
        if rec.get("commit"):
            lines.append(f"- Commit: `{_escape_md_cell(rec['commit'])}` | Recorded: `{_escape_md_cell(rec.get('recorded_utc') or '')}`")
        lines.append("")
        pps = {int(r.get("pp", 512)) for r in results if isinstance(r, dict)}
        tgs = {int(r.get("tg", 64)) for r in results if isinstance(r, dict)}
        lines.extend([
            f"| Model | Quant | KV / Depth | {f'Prompt (`pp{next(iter(pps))}`)' if len(pps) == 1 else 'Prompt'} | {f'Generation (`tg{next(iter(tgs))}`)' if len(tgs) == 1 else 'Generation'} | Smoke |",
            "| :--- | :--- | :--- | ---: | ---: | :---: |",
        ])
        for r in results:
            if not isinstance(r, dict) or not isinstance(r.get("metrics"), dict):
                raise ValueError("Receipt result entry must be an object with 'metrics'")
            m = r["metrics"]
            pp_n, tg_n = int(r.get("pp", 512)), int(r.get("tg", 64))
            sm = r.get("smoke")
            sm_s = ("PASS" if sm.get("ok") else "FAIL") if (isinstance(sm, dict) and sm.get("ran")) else "skipped"
            lines.append(f"| `{_escape_md_cell(r.get('model_file', ''))}` | `{_escape_md_cell(r.get('quant', ''))}` | `{_escape_md_cell(r.get('kv_type', 'f16'))}` d={int(r.get('depth', 0))} | {_format_speed_cell(m.get(f'pp{pp_n}'))} | {_format_speed_cell(m.get(f'tg{tg_n}'))} | {sm_s} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]
    except ValueError as exc:
        raise SystemExit(f"ERROR: invalid --depths list: {exc}")
    kv_types = [x.strip().lower() for x in args.kv_types.split(",") if x.strip()]
    if not depths or not kv_types or len(depths) != len(kv_types) or any(d < 0 for d in depths):
        raise SystemExit("ERROR: --depths and --kv-types must be matching non-empty lists with depths >= 0")
    if args.pp <= 0 or args.tg <= 0 or args.reps <= 0 or args.timeout <= 0 or not args.models:
        raise SystemExit("ERROR: --pp, --tg, --reps, --timeout must be positive and models non-empty")
    env = apply_lib_dir(os.environ.copy(), args.lib_dir)
    if args.vk_icd:
        env["VK_DRIVER_FILES"] = args.vk_icd
    if args.hk_coopmat:
        env["HK_ENABLE_COOPMAT"] = "1"
    try:
        results = [
            run_bench_entry(
                bench_bin=args.bench_bin, model_path=mp, device=args.device, pp=args.pp, tg=args.tg, reps=args.reps,
                depth=d, kv_type=kv, load_mode=args.load_mode, env=env, timeout_s=args.timeout, cli_bin=args.cli_bin,
                smoke_mode=args.sampling_mode, smoke_n_predict=args.smoke_tokens, smoke_timeout_s=args.timeout,
            )
            for mp in args.models for d, kv in zip(depths, kv_types)
        ]
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}")
    receipt = {
        "schema": SCHEMA_VERSION, "machine_id": args.machine_id, "machine_label": args.machine_label or args.machine_id,
        "driver_label": args.driver_label, "commit": args.commit, "platform": f"{platform.system()} {platform.machine()}",
        "recorded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "results": results,
    }
    if args.out_json:
        _pb.atomic_write_json(Path(args.out_json), receipt, sort_keys=True)
    else:
        print(_pb.dumps_strict_json(receipt))
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    try:
        out = render_receipts_markdown([json.loads(Path(p).read_text(encoding="utf-8")) for p in args.receipts])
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
    for flag, kw in (
        ("--bench-bin", {"required": True}), ("--cli-bin", {"default": None}), ("--lib-dir", {"default": None}),
        ("--device", {"default": "auto"}), ("--load-mode", {"default": "auto", "choices": ("auto", "dio", "read", "mmap", "none")}),
        ("--sampling-mode", {"default": "auto", "choices": ("auto", "thinking", "coding", "instruct", "off")}),
        ("--smoke-tokens", {"type": int, "default": 64}), ("--timeout", {"type": int, "default": 600}),
        ("--machine-id", {"required": True}), ("--machine-label", {"default": ""}), ("--driver-label", {"default": ""}),
        ("--commit", {"default": ""}), ("--vk-icd", {"default": None}), ("--hk-coopmat", {"action": "store_true"}),
        ("--pp", {"type": int, "default": 512}), ("--tg", {"type": int, "default": 64}), ("--reps", {"type": int, "default": 3}),
        ("--depths", {"default": "0"}), ("--kv-types", {"default": "f16"}), ("--out-json", {"default": None}), ("models", {"nargs": "+"}),
    ):
        pr.add_argument(flag, **kw)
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
