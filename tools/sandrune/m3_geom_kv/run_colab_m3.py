"""Lightweight coordinator for Moonshot M3 Colab GPU runs.

Enforces strictly:
  1. Single-lease lock check via colab_lease.py status AND `colab sessions` BEFORE launch.
  2. Optional UTC blackout window guard (--not-before-utc) so MiniCPM5's scheduled run
     never faces contention or preemption.
  3. Dispatches eval_m3.py via colab_lease.py run-bundle (<=30m --diagnostic OR
     org-run-gate.py --gate-receipt for --gate-stage wide).
  4. Extracts SHA-256-verified framed stdout artifacts atomically to disk BEFORE returning.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _PKG_PARENT = str(Path(__file__).resolve().parent.parent)
    if _PKG_PARENT not in sys.path:
        sys.path.insert(0, _PKG_PARENT)
    __package__ = "m3_geom_kv"

from .artifact_framing import write_verified_artifacts

COLAB_LEASE_PY = Path(os.environ.get("COLAB_LEASE_PY", str(Path.home() / "workspaces/cs/tools/colab-fleet/colab_lease.py")))
ORG_RUN_GATE_PY = Path.home() / ".agents" / "bin" / "org-run-gate.py"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"


def check_colab_free(*, not_before_utc: str | None = None) -> tuple[bool, str]:
    """Fail closed unless UTC blackout passed, lease is FREE, and 0 Colab sessions exist."""
    if not_before_utc:
        cutoff = datetime.fromisoformat(not_before_utc.replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        if now < cutoff:
            return False, f"Current UTC {now.isoformat()} is before --not-before-utc {cutoff.isoformat()}"

    st_proc = subprocess.run(
        [sys.executable, str(COLAB_LEASE_PY), "status", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if st_proc.returncode != 0:
        return False, f"colab_lease.py status failed (rc={st_proc.returncode}): {st_proc.stderr.strip()}"
    st = json.loads(st_proc.stdout)
    if st.get("held"):
        return False, f"Colab lease is HELD by {st.get('metadata')}"
    if st.get("stale"):
        return False, f"Colab lease metadata is STALE ({st.get('metadata')}); investigate before stealing"

    sess_proc = subprocess.run(["colab", "sessions"], capture_output=True, text=True, check=False)
    out = (sess_proc.stdout or "") + "\n" + (sess_proc.stderr or "")
    if sess_proc.returncode != 0:
        return False, f"`colab sessions` failed (rc={sess_proc.returncode}): {out.strip()}"
    if "no active sessions found" not in out.lower():
        return False, f"Active Colab sessions detected on server; refusing to launch:\n{out.strip()}"
    return True, "Colab lease FREE and 0 active sessions"


def run_colab_job(
    *,
    mode: str,
    models: str,
    max_runtime_min: float,
    max_wall_s: float,
    ladder: str,
    high_mem: bool,
    diagnostic: bool,
    gate_receipt: Path | None,
    gate_stage: str,
    run_id: str,
    out_dir: Path,
    not_before_utc: str | None,
    exec_timeout: float = 0.0,
) -> int:
    ok, reason = check_colab_free(not_before_utc=not_before_utc)
    if not ok:
        print(f"REFUSED: {reason}", file=sys.stderr)
        return 2

    if not diagnostic:
        if gate_receipt is None:
            print("REFUSED: non-diagnostic run requires --gate-receipt", file=sys.stderr)
            return 2
        gproc = subprocess.run(
            [
                sys.executable,
                str(ORG_RUN_GATE_PY),
                "check-run",
                str(gate_receipt),
                "--stage",
                gate_stage,
                "--max-min",
                str(int(round(max_runtime_min))),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if gproc.returncode != 0:
            print(f"org-run-gate REFUSED launch:\n{gproc.stdout}\n{gproc.stderr}", file=sys.stderr)
            return 2

    pkg_dir = Path(__file__).resolve().parent
    eval_script = pkg_dir / "eval_m3.py"
    cmd: list[str] = [
        sys.executable,
        str(COLAB_LEASE_PY),
        "run-bundle",
        "--name",
        f"sandrune-m3-{run_id}",
        "--ladder",
        ladder,
        "--max-runtime-min",
        str(max_runtime_min),
        "--bundle-path",
        str(pkg_dir),
        "--pip-package",
        "transformers>=5.12.1",
        "--pip-package",
        "datasets>=3.0.0",
        "--pip-package",
        "accelerate",
        "--pip-package",
        "pyarrow",
    ]
    if high_mem:
        cmd.append("--high-mem")
    if diagnostic:
        cmd.append("--diagnostic")
    if gate_receipt is not None:
        cmd.extend(["--gate-receipt", str(gate_receipt), "--gate-stage", gate_stage])
    if exec_timeout > 0:
        cmd.extend(["--timeout", str(exec_timeout)])
    cmd.extend(
        [
            "--",
            str(eval_script),
            "--mode",
            mode,
            "--models",
            models,
            "--max-wall-s",
            str(max_wall_s),
        ]
    )

    print(f"[m3-coord] Launching: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)

    run_out_dir = out_dir / run_id
    run_out_dir.mkdir(parents=True, exist_ok=True)
    (run_out_dir / "colab_stdout.log").write_text(proc.stdout or "", encoding="utf-8")
    if proc.stderr:
        (run_out_dir / "colab_stderr.log").write_text(proc.stderr, encoding="utf-8")

    try:
        manifest = write_verified_artifacts(proc.stdout or "", run_out_dir)
    except Exception as exc:
        print(f"[m3-coord] ERROR extracting/verifying artifacts: {exc}", file=sys.stderr)
        return 3

    manifest_path = run_out_dir / "artifact_manifest.json"
    manifest_path.write_text(json.dumps({"returncode": proc.returncode, "artifacts": manifest}, indent=2) + "\n")
    print(f"[m3-coord] Verified {len(manifest)} artifact(s) in {run_out_dir}: {sorted(manifest)}", flush=True)

    expected = (
        {"task_gate_2b_results.json"}
        if mode == "task_gate_2b"
        else ({"pilot_results.json"} if mode == "diagnostic" else {"wide_results.json"})
    )
    if not expected.issubset(manifest.keys()):
        print(f"[m3-coord] Missing expected artifact(s): {expected - set(manifest.keys())}", file=sys.stderr)
        return 4
    return int(proc.returncode)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Safe Colab dispatcher for Sandrune Moonshot M3.")
    ap.add_argument("--mode", choices=("diagnostic", "wide", "task_gate_2b"), default="diagnostic")
    ap.add_argument("--models", type=str, default="lfm3,qwen3")
    ap.add_argument("--max-runtime-min", type=float, default=25.0)
    ap.add_argument("--max-wall-s", type=float, default=1200.0)
    ap.add_argument("--ladder", type=str, default="L4,G4,A100")
    ap.add_argument("--high-mem", action="store_true")
    ap.add_argument("--diagnostic", action="store_true")
    ap.add_argument("--gate-receipt", type=Path, default=None)
    ap.add_argument("--gate-stage", choices=("pilot", "wide"), default="pilot")
    ap.add_argument("--run-id", type=str, default="pilot")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--not-before-utc", type=str, default=None)
    ap.add_argument("--exec-timeout", type=float, default=0.0)
    args = ap.parse_args(argv)
    return run_colab_job(
        mode=args.mode,
        models=args.models,
        max_runtime_min=args.max_runtime_min,
        max_wall_s=args.max_wall_s,
        ladder=args.ladder,
        high_mem=args.high_mem,
        diagnostic=args.diagnostic,
        gate_receipt=args.gate_receipt,
        gate_stage=args.gate_stage,
        run_id=args.run_id,
        out_dir=args.out_dir,
        not_before_utc=args.not_before_utc,
        exec_timeout=args.exec_timeout,
    )


if __name__ == "__main__":
    raise SystemExit(main())
