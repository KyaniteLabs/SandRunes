#!/usr/bin/env python3
"""QEMU/OVMF boot harness and monotonic timer for SandRunes Bare-Metal Mode."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

_HOST_DIR = Path(__file__).resolve().parent
if str(_HOST_DIR) not in sys.path:
    sys.path.insert(0, str(_HOST_DIR))

import compare  # noqa: E402

OVMF_CODE_CANDIDATES = (
    "/usr/share/OVMF/OVMF_CODE_4M.fd",
    "/usr/share/OVMF/OVMF_CODE.fd",
    "/usr/share/edk2/x64/OVMF_CODE.4m.fd",
)
OVMF_VARS_CANDIDATES = (
    "/usr/share/OVMF/OVMF_VARS_4M.fd",
    "/usr/share/OVMF/OVMF_VARS.fd",
    "/usr/share/edk2/x64/OVMF_VARS.4m.fd",
)


class QemuError(RuntimeError):
    """Raised when QEMU execution, exit code, or deadline fails."""


def find_ovmf_pair() -> tuple[Path, Path]:
    ovmf_dir = os.environ.get("SANDRUNE_OVMF_DIR", "").strip()
    if ovmf_dir:
        d = Path(ovmf_dir)
        code = next((d / n for n in ("OVMF_CODE_4M.fd", "OVMF_CODE.fd", "OVMF_CODE.4m.fd") if (d / n).is_file()), None)
        vars_p = next((d / n for n in ("OVMF_VARS_4M.fd", "OVMF_VARS.fd", "OVMF_VARS.4m.fd") if (d / n).is_file()), None)
        if code is not None and vars_p is not None:
            return code, vars_p
    code = next((Path(p) for p in OVMF_CODE_CANDIDATES if Path(p).is_file()), None)
    vars_p = next((Path(p) for p in OVMF_VARS_CANDIDATES if Path(p).is_file()), None)
    if code is None or vars_p is None:
        raise QemuError("OVMF firmware files (OVMF_CODE_4M.fd / OVMF_VARS_4M.fd) not found")
    return code, vars_p


def run_qemu_and_verify(
    img_path: Path,
    ref_path: Path | None,
    serial_log: Path,
    *,
    cpu: str = "max",
    mem_mb: int = 512,
    timeout_s: float = 15.0,
    expect_rc: int = 33,
    expect_cpu_path: str | None = None,
) -> dict[str, object]:
    if not img_path.is_file():
        raise QemuError(f"Disk image not found: {img_path}")
    if ref_path is not None and not ref_path.is_file():
        raise QemuError(f"Reference file not found: {ref_path}")
    if shutil.which("qemu-system-x86_64") is None:
        raise QemuError("qemu-system-x86_64 not found on PATH")

    ovmf_code, ovmf_vars = find_ovmf_pair()
    if serial_log.exists():
        serial_log.unlink()

    with tempfile.TemporaryDirectory(prefix="sandrune-ovmf-") as tmpdir:
        vars_copy = Path(tmpdir) / "OVMF_VARS.fd"
        shutil.copyfile(ovmf_vars, vars_copy)

        cmd = [
            "qemu-system-x86_64",
        ]
        bios_dirs = os.environ.get("SANDRUNE_QEMU_BIOS_DIRS", "").strip()
        if bios_dirs:
            for bd in bios_dirs.split(os.pathsep):
                if bd:
                    cmd.extend(["-L", bd])
        cmd.extend([
            "-machine", "q35,accel=tcg",
            "-cpu", cpu,
            "-m", f"{mem_mb}M",
            "-smp", "1",
            "-drive", f"if=pflash,format=raw,unit=0,readonly=on,file={ovmf_code}",
            "-drive", f"if=pflash,format=raw,unit=1,file={vars_copy}",
            "-drive", f"if=none,id=esp,format=raw,readonly=on,file={img_path}",
            "-device", "virtio-blk-pci,drive=esp,bootindex=1",
            "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
            "-vga", "std",
            "-display", "none",
            "-serial", f"file:{serial_log}",
            "-monitor", "none",
            "-nic", "none",
            "-no-reboot",
        ])

        milestones: dict[str, float] = {}
        stop_watch = threading.Event()
        t_start = time.monotonic()

        def watch_serial() -> None:
            while not stop_watch.is_set():
                if serial_log.is_file():
                    try:
                        txt = serial_log.read_text(encoding="utf-8", errors="ignore")
                    except OSError:
                        txt = ""
                    now = time.monotonic() - t_start
                    if "t_post_ebs_s" not in milestones and "BM1 POST_EBS" in txt:
                        milestones["t_post_ebs_s"] = now
                    if "t_model_sha_s" not in milestones and "BM1 MODEL_SHA" in txt:
                        milestones["t_model_sha_s"] = now
                    if "t_done_s" not in milestones and "BM1 DONE" in txt:
                        milestones["t_done_s"] = now
                time.sleep(0.005)

        watcher = threading.Thread(target=watch_serial, daemon=True)
        watcher.start()

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        timed_out = False
        try:
            _, stderr_b = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            _, stderr_b = proc.communicate()
        finally:
            stop_watch.set()
            watcher.join(timeout=1.0)

        qemu_wall_s = time.monotonic() - t_start
        if timed_out:
            raise QemuError(f"QEMU exceeded timeout {timeout_s:.2f}s (cpu={cpu})")

        if proc.returncode != expect_rc:
            err_tail = stderr_b.decode("utf-8", "replace").strip()
            ser_tail = ""
            if serial_log.is_file():
                ser_tail = serial_log.read_text(encoding="utf-8", errors="replace")[-600:]
            raise QemuError(
                f"QEMU exit status {proc.returncode} != expected {expect_rc}. "
                f"stderr={err_tail!r} serial_tail={ser_tail!r}"
            )

        t_cmp0 = time.monotonic()
        cmp_res: dict[str, object] | None = None
        if ref_path is not None:
            try:
                cmp_res = compare.compare_run(
                    ref_path,
                    serial_log,
                    expect_cpu_path=expect_cpu_path,
                )
            except compare.CompareError as exc:
                raise QemuError(f"Comparison failed: {exc}") from exc
        compare_s = time.monotonic() - t_cmp0
        total_s = time.monotonic() - t_start

        if ref_path is not None and total_s >= timeout_s:
            raise QemuError(
                f"Cold boot + verify took {total_s:.3f}s (>= {timeout_s:.2f}s deadline)"
            )

        t_ebs = milestones.get("t_post_ebs_s", qemu_wall_s)
        t_sha = milestones.get("t_model_sha_s", t_ebs)
        t_done = milestones.get("t_done_s", qemu_wall_s)

        return {
            "qemu_rc": proc.returncode,
            "cpu": cpu,
            "qemu_argv": cmd,
            "qemu_wall_s": round(qemu_wall_s, 4),
            "compare_s": round(compare_s, 4),
            "total_boot_verify_s": round(total_s, 4),
            "breakdown_s": {
                "firmware_and_efi_load_s": round(t_ebs, 4),
                "hash_and_setup_s": round(max(0.0, t_sha - t_ebs), 4),
                "decode_and_serial_s": round(max(0.0, t_done - t_sha), 4),
                "teardown_s": round(max(0.0, qemu_wall_s - t_done), 4),
            },
            "compare": cmp_res,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Boot SandRunes Bare-Metal image in QEMU/OVMF and verify")
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--reference", default=None, type=Path)
    ap.add_argument("--serial", required=True, type=Path)
    ap.add_argument("--cpu", default="max")
    ap.add_argument("--mem-mb", type=int, default=512)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--expect-rc", type=int, default=33)
    ap.add_argument("--expect-cpu-path", default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    try:
        res = run_qemu_and_verify(
            args.image,
            args.reference,
            args.serial,
            cpu=args.cpu,
            mem_mb=args.mem_mb,
            timeout_s=args.timeout,
            expect_rc=args.expect_rc,
            expect_cpu_path=args.expect_cpu_path,
        )
    except QemuError as exc:
        print(f"QEMU_FAIL: {exc}")
        return 1

    if args.json_out:
        args.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print(
        f"QEMU_PASS rc={res['qemu_rc']} cpu={res['cpu']} "
        f"total={res['total_boot_verify_s']:.3f}s "
        f"(fw+load={res['breakdown_s']['firmware_and_efi_load_s']:.3f}s, "
        f"decode+tx={res['breakdown_s']['decode_and_serial_s']:.3f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
