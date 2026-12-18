#!/usr/bin/env python3
"""SandRunes Bare-Metal Mode CLI helper (invoked lazily by tools/sandrune/sandrune)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_BM_ROOT = Path(__file__).resolve().parent
_HOST_DIR = _BM_ROOT / "host"
if str(_HOST_DIR) not in sys.path:
    sys.path.insert(0, str(_HOST_DIR))

import compare  # noqa: E402
import image  # noqa: E402
import run_qemu  # noqa: E402


def _reject_ctrl(val: str, label: str) -> str:
    if any(ord(c) < 32 or ord(c) == 127 for c in val):
        raise SystemExit(f"ERROR: {label} contains disallowed control characters")
    return val


def _require_ordinary_file(p: Path, label: str) -> Path:
    _reject_ctrl(str(p), label)
    if not p.exists() or not p.is_file():
        raise SystemExit(f"ERROR: {label} is not an existing regular file: {p}")
    return p


def _require_writable_dir(d: Path, label: str) -> Path:
    _reject_ctrl(str(d), label)
    if str(d).startswith("/dev/"):
        raise SystemExit(f"ERROR: {label} cannot be a device path: {d}")
    d.mkdir(parents=True, exist_ok=True)
    if not d.is_dir() or not os.access(d, os.W_OK):
        raise SystemExit(f"ERROR: {label} is not a writable directory: {d}")
    return d


def _run_checked(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)
    if res.returncode != 0:
        msg = res.stderr.strip() or res.stdout.strip() or f"exit {res.returncode}"
        raise SystemExit(f"ERROR: command failed ({' '.join(cmd)}): {msg}")
    return res


def _inspect_pe32plus(efi_path: Path, arch: str, ci_mode: bool) -> dict[str, object]:
    readobj = shutil.which("llvm-readobj")
    if not readobj:
        raise SystemExit("ERROR: llvm-readobj not found on PATH")
    res = _run_checked([
        readobj, "--file-headers", "--sections", "--coff-imports", "--coff-basereloc", str(efi_path)
    ])
    txt = res.stdout
    expected_fmt = "Format: COFF-x86-64" if arch == "x86_64" else "Format: COFF-ARM64"
    if expected_fmt not in txt or "Subsystem: IMAGE_SUBSYSTEM_EFI_APPLICATION (0xA)" not in txt:
        raise SystemExit(f"ERROR: unexpected PE32+ format ({expected_fmt}) or subsystem in {efi_path}")
    if "DIR64" not in txt:
        raise SystemExit(f"ERROR: missing DIR64 base relocations in {efi_path}")

    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("Import {"):
            raise SystemExit(f"ERROR: non-empty COFF imports in {efi_path}")

    sec_blocks = txt.split("  Section {")[1:]
    if not sec_blocks:
        raise SystemExit(f"ERROR: no sections found in {efi_path}")
    for blk in sec_blocks:
        if "IMAGE_SCN_MEM_EXECUTE" in blk and "IMAGE_SCN_MEM_WRITE" in blk:
            raise SystemExit(f"ERROR: W+X section forbidden in {efi_path}")

    if not ci_mode:
        objdump = shutil.which("llvm-objdump")
        if not objdump:
            raise SystemExit("ERROR: llvm-objdump not found on PATH (required to audit production EFI binary)")
        dres = _run_checked([objdump, "-d", str(efi_path)])
        if arch == "x86_64":
            if re.search(r"\boutl\b|\$0xf4\b", dres.stdout, re.IGNORECASE):
                raise SystemExit(f"ERROR: production {efi_path} contains forbidden debug exit outl/$0xf4")
        elif arch == "aarch64":
            if re.search(r"#0x8400\b|\bhlt\s+#0xf000\b", dres.stdout, re.IGNORECASE):
                raise SystemExit(f"ERROR: production {efi_path} contains forbidden debug exit PSCI_SYSTEM_OFF/hlt")
            dis_lines = dres.stdout.splitlines()
            psci_cpu_on_count = 0
            for idx, ln in enumerate(dis_lines):
                if re.search(r"\b(?:hvc|smc)\b", ln, re.IGNORECASE):
                    prev1 = dis_lines[idx - 1] if idx >= 1 else ""
                    prev2 = dis_lines[idx - 2] if idx >= 2 else ""
                    is_cpu_on = (
                        bool(re.search(r"\bmov\s+[xw]0,\s*#0x3\b", prev2, re.IGNORECASE))
                        and bool(re.search(r"\bmovk\s+[xw]0,\s*#0xc400,\s*lsl\s*#16\b", prev1, re.IGNORECASE))
                        and bool(re.search(r"\b(?:hvc|smc)\s+#(?:0x)?0\b", ln, re.IGNORECASE))
                    )
                    if not is_cpu_on:
                        raise SystemExit(f"ERROR: production {efi_path} contains forbidden debug exit hvc/smc")
                    psci_cpu_on_count += 1
            if psci_cpu_on_count > 2:
                raise SystemExit(f"ERROR: production {efi_path} has unexpected hvc/smc count ({psci_cpu_on_count})")

    return {"efi": str(efi_path), "arch": arch, "sections": len(sec_blocks), "pe_ok": True}


def cmd_doctor(args: argparse.Namespace) -> int:
    arch = args.arch
    qemu_bin = "qemu-system-x86_64" if arch == "x86_64" else "qemu-system-aarch64"
    tools = [
        "clang", "lld-link", "llvm-readobj", "llvm-objdump", "make", "cmake", "ninja",
        "g++", "python3", qemu_bin, "mmd", "mcopy", "mdir",
        "mkfs.fat", "sgdisk", "timeout",
    ]
    missing = []
    found = {}
    for t in tools:
        p = shutil.which(t)
        if p:
            found[t] = p
        else:
            missing.append(t)

    fw_ok = True
    try:
        fw_code, fw_vars = run_qemu.find_ovmf_pair() if arch == "x86_64" else run_qemu.find_aavmf_pair()
        fw_info = {"code": str(fw_code), "vars": str(fw_vars)}
    except run_qemu.QemuError as exc:
        fw_ok = False
        fw_info = {"error": str(exc)}

    kvm_rw = os.path.exists("/dev/kvm") and os.access("/dev/kvm", os.R_OK | os.W_OK)
    report = {
        "arch": arch,
        "tools_found": found,
        "tools_missing": missing,
        "firmware": fw_info,
        "ovmf": fw_info,
        "kvm_rw": kvm_rw,
        "ready": len(missing) == 0 and fw_ok,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"SandRunes Bare-Metal Doctor (arch={arch}, ready={report['ready']}, kvm_rw={kvm_rw})")
        print(f"  Firmware: {fw_info}")
        if missing:
            print(f"  Missing tools: {', '.join(missing)}")
        else:
            print(f"  All {len(tools)} toolchain & QEMU/FAT tools present.")
    return 0 if report["ready"] else 1


def _build_efi(out_dir: Path, ci_mode: bool, arch: str = "x86_64", target: str = "generic") -> Path:
    if target == "steamdeck" and arch != "x86_64":
        raise SystemExit(f"ERROR: --target steamdeck requires --arch x86_64 (got {arch!r})")
    sub_out = out_dir / f"efi-{arch}-{'ci' if ci_mode else 'prod'}-{target}"
    sub_out.mkdir(parents=True, exist_ok=True)
    _run_checked([
        "make", "-C", str(_BM_ROOT),
        f"ARCH={arch}",
        f"OUT={sub_out.resolve()}",
        f"BM_CI={1 if ci_mode else 0}",
        f"BM_TARGET={target}",
    ])
    efi_name = "BOOTX64.EFI" if arch == "x86_64" else "BOOTAA64.EFI"
    efi_path = sub_out / efi_name
    _inspect_pe32plus(efi_path, arch=arch, ci_mode=ci_mode)
    return efi_path


def _build_host_oracle(out_dir: Path) -> Path:
    host_build = out_dir / "host-build"
    host_build.mkdir(parents=True, exist_ok=True)
    gen = ["-G", "Ninja"] if shutil.which("ninja") else []
    _run_checked([
        "cmake", *gen,
        "-S", str(_HOST_DIR),
        "-B", str(host_build),
        "-DCMAKE_BUILD_TYPE=Release",
    ])
    _run_checked(["cmake", "--build", str(host_build), "-j", str(os.cpu_count() or 2), "--target", "sandrune_bm_ref"])
    ref_bin = host_build / "sandrune_bm_ref"
    if not ref_bin.is_file():
        raise SystemExit(f"ERROR: failed to build {ref_bin}")
    return ref_bin


def cmd_build(args: argparse.Namespace) -> int:
    target = getattr(args, "target", "generic")
    arch = args.arch
    if target == "steamdeck" and arch != "x86_64":
        raise SystemExit(f"ERROR: --target steamdeck requires --arch x86_64 (got {arch!r})")
    model_arg = getattr(args, "model", None)
    model_path: Path | None = None
    prompt = getattr(args, "prompt", "Once")
    tokens = int(getattr(args, "tokens", 32))
    ctx = int(getattr(args, "ctx", 256))
    if model_arg is not None:
        model_path = _require_ordinary_file(Path(model_arg).resolve(), "--model")
        model_size = model_path.stat().st_size
        if model_size > image.BM_GUEST_MAX_FILE_BYTES:
            raise SystemExit(
                f"ERROR: --model exceeds bare-metal guest 512 MiB max file size "
                f"({image.BM_GUEST_MAX_FILE_BYTES} bytes, got {model_size} bytes): {model_path}"
            )
        _reject_ctrl(prompt, "--prompt")
        if tokens < 1 or tokens > 256:
            raise SystemExit("ERROR: --tokens must be in 1..256")
        if ctx < 8 or ctx > 2048:
            raise SystemExit("ERROR: --ctx must be in 8..2048")

    out_dir = _require_writable_dir(Path(args.out).resolve(), "--out")
    img_out: Path | None = None
    if model_path is not None:
        img_name = "sandrune-steamdeck.img" if target == "steamdeck" else "sandrune-bm.img"
        img_out = out_dir / img_name
        if img_out.exists():
            raise SystemExit(f"ERROR: output image already exists (require fresh output): {img_out}")

    efi_prod = _build_efi(out_dir, ci_mode=False, arch=arch, target=target)
    efi_ci = _build_efi(out_dir, ci_mode=True, arch=arch, target=target)
    ref_bin = _build_host_oracle(out_dir)

    if model_path is not None and img_out is not None:
        run_bin = out_dir / "RUN.BIN"
        ref_out = out_dir / "ref.bin"
        _run_checked([
            str(ref_bin), "--quiet",
            "--model", str(model_path),
            "--prompt", prompt,
            "--ctx", str(ctx),
            "--tokens", str(tokens),
            "--run-out", str(run_bin),
            "--ref-out", str(ref_out),
        ])
        image.build_esp_image(efi_prod, model_path, run_bin, img_out, arch=arch)

    if target == "steamdeck":
        manifest = {
            "target": "steamdeck",
            "arch": arch,
            "cpu_profile": "AMD Zen 2 4C/8T AVX2+FMA SMP",
            "gpu_probe": "AMD Van Gogh RDNA2 (1002:163f) PCIe ECAM + UC MMIO + SMP CPU fallback",
            "display": "UEFI GOP 1280x800 / 800x1280 linear framebuffer",
            "prod_efi": str(efi_prod),
            "prod_efi_sha256": image.sha256_file(efi_prod),
            "ci_efi": str(efi_ci),
            "ci_efi_sha256": image.sha256_file(efi_ci),
            "oracle": str(ref_bin),
            "usb_image": str(img_out) if img_out is not None else None,
            "usb_image_sha256": image.sha256_file(img_out) if img_out is not None else None,
            "boot_instructions": "Flash image to USB drive, power off Steam Deck, hold Vol- + press Power, select USB EFI device.",
            "docs": "baremetal/docs/STEAMDECK-BAREMETAL.md",
        }
        (out_dir / "steamdeck-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    extra = f" usb_image={img_out}" if img_out is not None else ""
    print(f"BUILD_OK target={target} arch={arch} prod_efi={efi_prod} ci_efi={efi_ci} oracle={ref_bin}{extra}")
    return 0


def cmd_image(args: argparse.Namespace) -> int:
    target = getattr(args, "target", "generic")
    arch = args.arch
    if target == "steamdeck" and arch != "x86_64":
        raise SystemExit(f"ERROR: --target steamdeck requires --arch x86_64 (got {arch!r})")
    model_path = _require_ordinary_file(Path(args.model).resolve(), "--model")
    model_size = model_path.stat().st_size
    if model_size > image.BM_GUEST_MAX_FILE_BYTES:
        raise SystemExit(
            f"ERROR: --model exceeds bare-metal guest 512 MiB max file size "
            f"({image.BM_GUEST_MAX_FILE_BYTES} bytes, got {model_size} bytes): {model_path}"
        )
    _reject_ctrl(args.prompt, "--prompt")
    if args.tokens < 1 or args.tokens > 256:
        raise SystemExit("ERROR: --tokens must be in 1..256")
    if args.ctx < 8 or args.ctx > 2048:
        raise SystemExit("ERROR: --ctx must be in 8..2048")
    out_dir = _require_writable_dir(Path(args.out).resolve(), "--out")

    img_name = "sandrune-steamdeck.img" if target == "steamdeck" else "sandrune-bm.img"
    img_out = out_dir / img_name
    if img_out.exists():
        raise SystemExit(f"ERROR: output image already exists (require fresh output): {img_out}")

    efi_path = _build_efi(out_dir, ci_mode=bool(args.ci), arch=arch, target=target)
    ref_bin = _build_host_oracle(out_dir)
    run_bin = out_dir / "RUN.BIN"
    ref_out = out_dir / "ref.bin"
    _run_checked([
        str(ref_bin), "--quiet",
        "--model", str(model_path),
        "--prompt", args.prompt,
        "--ctx", str(args.ctx),
        "--tokens", str(args.tokens),
        "--run-out", str(run_bin),
        "--ref-out", str(ref_out),
    ])
    info = image.build_esp_image(efi_path, model_path, run_bin, img_out, arch=arch)
    print(f"IMAGE_READY target={target} arch={arch} path={info['image']} sha256={image.sha256_file(img_out)}")
    return 0


def _pick_hosted_asan_cc() -> str:
    clang = shutil.which("clang")
    if clang:
        probe = subprocess.run(
            [clang, "--print-file-name=libclang_rt.asan-x86_64.a"],
            text=True,
            capture_output=True,
        )
        rt_path = Path(probe.stdout.strip()) if probe.returncode == 0 else None
        if rt_path is not None and rt_path.is_file():
            return clang
    gcc = shutil.which("gcc")
    if gcc:
        return gcc
    if clang:
        return clang
    raise SystemExit("ERROR: neither clang nor gcc found for hosted core tests")


def _run_hosted_core_tests(out_dir: Path, cases: list[tuple[Path, Path, Path]]) -> None:
    test_bin = out_dir / "test_core_asan"
    cc = _pick_hosted_asan_cc()
    srcs = [
        _BM_ROOT / "tests" / "test_core.c",
        _BM_ROOT / "core" / "mem.c",
        _BM_ROOT / "core" / "math.c",
        _BM_ROOT / "core" / "sha256.c",
        _BM_ROOT / "core" / "gguf.c",
        _BM_ROOT / "core" / "llama.c",
        _BM_ROOT / "core" / "quant.c",
        _BM_ROOT / "core" / "console.c",
        _BM_ROOT / "gpu" / "gpu.c",
        _BM_ROOT / "gpu" / "amd_rdna2_pm4.c",
        _BM_ROOT / "gpu" / "amd_rdna2_psp.c",
        _BM_ROOT / "arch" / "x86_64" / "acpi.c",
        _BM_ROOT / "arch" / "x86_64" / "pci.c",
        _BM_ROOT / "arch" / "x86_64" / "paging.c",
        _BM_ROOT / "arch" / "aarch64" / "acpi_fdt.c",
        _BM_ROOT / "kernels" / "x86_64" / "avx2.c",
        _BM_ROOT / "efi" / "entry.c",
    ]
    obj_dir = out_dir / "hosted-obj"
    obj_dir.mkdir(parents=True, exist_ok=True)
    objs = []
    common_flags = [
        "-O1", "-g", "-Wall", "-Wextra", "-Wpedantic", "-Wshadow", "-Werror",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-DBM_HOSTED_TEST=1", f"-I{_BM_ROOT / 'include'}",
    ]
    for s in srcs:
        obj = obj_dir / (s.name + ".o")
        extra = ["-mavx2", "-mfma"] if s.name == "avx2.c" else ["-mno-avx"]
        _run_checked([cc, "-std=c17", *common_flags, *extra, "-c", str(s), "-o", str(obj)])
        objs.append(str(obj))
    _run_checked([cc, "-fsanitize=address,undefined", *objs, "-lm", "-o", str(test_bin)])

    flat_args = []
    for m_p, r_p, ref_p in cases:
        flat_args.extend([str(m_p), str(r_p), str(ref_p)])
    res = _run_checked([str(test_bin), *flat_args])
    print(res.stdout.strip())


def cmd_test(args: argparse.Namespace) -> int:
    arch = args.arch
    t_job0 = time.monotonic()
    fixture = _require_ordinary_file(Path(args.fixture).resolve(), "--fixture")
    out_dir = _require_writable_dir(Path(args.out).resolve(), "--out")

    # Verify against fixture.lock if filename matches pinned fixture
    lock_path = _BM_ROOT / "tests" / "fixture.lock"
    if lock_path.is_file() and fixture.name == "stories260K.gguf":
        lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
        exp_sha = lock_data["sha256"]
        exp_sz = int(lock_data["size_bytes"])
        act_sz = fixture.stat().st_size
        act_sha = image.sha256_file(fixture)
        if act_sz != exp_sz or act_sha != exp_sha:
            raise SystemExit(
                f"ERROR: pinned fixture mismatch: size={act_sz}/{exp_sz}, sha={act_sha}/{exp_sha}"
            )

    efi_prod = _build_efi(out_dir, ci_mode=False, arch=arch)
    efi_ci = _build_efi(out_dir, ci_mode=True, arch=arch)
    ref_bin = _build_host_oracle(out_dir)

    # Derive mixed (Q4_0/Q8_0/F32) + dedicated Q8_0, Q4_K, Q6_K fixtures
    mixed_gguf = out_dir / "stories260K-mixed.gguf"
    q8_0_gguf = out_dir / "tiny-q8_0.gguf"
    q4_k_gguf = out_dir / "tiny-q4_k.gguf"
    q6_k_gguf = out_dir / "tiny-q6_k.gguf"

    _run_checked([str(ref_bin), "--quiet", "--model", str(fixture), "--derive-mixed", str(mixed_gguf)])
    _run_checked([str(ref_bin), "--quiet", "--model", str(fixture), "--derive-kquant", str(q8_0_gguf), "--kquant", "q8_0"])
    _run_checked([str(ref_bin), "--quiet", "--model", str(fixture), "--derive-kquant", str(q4_k_gguf), "--kquant", "q4_k"])
    _run_checked([str(ref_bin), "--quiet", "--model", str(fixture), "--derive-kquant", str(q6_k_gguf), "--kquant", "q6_k"])

    cases_spec = [
        ("f32_once", fixture, "Once", 4),
        ("mixed_once", mixed_gguf, "Once", 4),
        ("q8_0_once", q8_0_gguf, "Once", 4),
        ("q4_k_once", q4_k_gguf, "Once", 4),
        ("q6_k_once", q6_k_gguf, "Once", 4),
        ("f32_changed_prompt", fixture, "A dog", 4),
    ]
    hosted_cases: list[tuple[Path, Path, Path]] = []
    case_dirs: dict[str, tuple[Path, Path, Path, Path]] = {}

    for cname, mpath, prompt, tokens in cases_spec:
        cdir = _require_writable_dir(out_dir / cname, cname)
        run_p = cdir / "RUN.BIN"
        ref_p = cdir / "ref.bin"
        json_p = cdir / "ref.json"
        _run_checked([
            str(ref_bin), "--quiet",
            "--model", str(mpath),
            "--prompt", prompt,
            "--ctx", "64",
            "--tokens", str(tokens),
            "--run-out", str(run_p),
            "--ref-out", str(ref_p),
            "--json-out", str(json_p),
        ])
        img_p = cdir / f"sandrune-bm-{arch}.img"
        image.build_esp_image(efi_ci, mpath, run_p, img_p, arch=arch)
        if cname != "f32_changed_prompt":
            hosted_cases.append((mpath, run_p, ref_p))
        case_dirs[cname] = (mpath, run_p, ref_p, img_p)

    # 1. Hosted C + ASan/UBSan parity (F32, mixed Q4_0/Q8_0, Q8_0, Q4_K, Q6_K, SMP partition, ACPI MADT, EBS retry)
    if arch == "x86_64":
        _run_hosted_core_tests(out_dir, hosted_cases)

    results: dict[str, dict[str, object]] = {}
    smp_parity: dict[str, dict[str, object]] = {}

    if arch == "x86_64":
        qemu_runs = [
            ("f32_max_smp1_run1", "f32_once", "max", 1, "AVX2_FMA"),
            ("f32_max_smp1_run2", "f32_once", "max", 1, "AVX2_FMA"),
            ("f32_max_smp4", "f32_once", "max", 4, "AVX2_FMA"),
            ("f32_qemu64_smp1", "f32_once", "qemu64", 1, "SSE2"),
            ("mixed_max_smp1", "mixed_once", "max", 1, "AVX2_FMA"),
            ("mixed_max_smp4", "mixed_once", "max", 4, "AVX2_FMA"),
            ("mixed_qemu64_smp1", "mixed_once", "qemu64", 1, "SSE2"),
            ("q8_0_max_smp1", "q8_0_once", "max", 1, "AVX2_FMA"),
            ("q8_0_max_smp4", "q8_0_once", "max", 4, "AVX2_FMA"),
            ("q4_k_max_smp1", "q4_k_once", "max", 1, "AVX2_FMA"),
            ("q4_k_max_smp4", "q4_k_once", "max", 4, "AVX2_FMA"),
            ("q6_k_max_smp1", "q6_k_once", "max", 1, "AVX2_FMA"),
            ("q6_k_max_smp4", "q6_k_once", "max", 4, "AVX2_FMA"),
            ("changed_prompt_max", "f32_changed_prompt", "max", 1, "AVX2_FMA"),
        ]

        for label, cname, cpu_model, smp_n, exp_path in qemu_runs:
            _, _, ref_p, img_p = case_dirs[cname]
            ser_p = out_dir / f"{label}.serial.log"
            res = run_qemu.run_qemu_and_verify(
                img_p,
                ref_p,
                ser_p,
                arch="x86_64",
                cpu=cpu_model,
                smp=smp_n,
                mem_mb=512,
                timeout_s=15.0,
                expect_rc=33,
                expect_cpu_path=exp_path,
                expect_smp_cores=smp_n,
                expect_pci_min_devs=1,
            )
            results[label] = res

        # Verify bitwise determinism on repeated identical -smp 1 run (excluding dynamic cycle counter)
        def _strip_cycles(b: bytes) -> str:
            return re.sub(r"cycles=\d+", "cycles=0", b.decode("utf-8", "strict"))

        ser1 = _strip_cycles((out_dir / "f32_max_smp1_run1.serial.log").read_bytes())
        ser2 = _strip_cycles((out_dir / "f32_max_smp1_run2.serial.log").read_bytes())
        if hashlib.sha256(ser1.encode("utf-8")).hexdigest() != hashlib.sha256(ser2.encode("utf-8")).hexdigest():
            raise SystemExit("ERROR: repeated identical QEMU run was not bitwise identical")

        # Verify exact -smp 1 vs -smp 4 logit parity (NMSE < 1e-12) across all quant families
        for pair_name, s1_lbl, s4_lbl in (
            ("f32", "f32_max_smp1_run1", "f32_max_smp4"),
            ("mixed", "mixed_max_smp1", "mixed_max_smp4"),
            ("q8_0", "q8_0_max_smp1", "q8_0_max_smp4"),
            ("q4_k", "q4_k_max_smp1", "q4_k_max_smp4"),
            ("q6_k", "q6_k_max_smp1", "q6_k_max_smp4"),
        ):
            smp_parity[pair_name] = compare.compare_serial_logits(
                out_dir / f"{s1_lbl}.serial.log",
                out_dir / f"{s4_lbl}.serial.log",
                nmse_limit=1e-12,
            )

        # Verify changed prompt actually produced different logits from "Once"
        g1 = results["f32_max_smp1_run1"]["compare"]["gen_ids"]
        g_chg = results["changed_prompt_max"]["compare"]["steps"][0]["guest_id"]
        g_once_0 = results["f32_max_smp1_run1"]["compare"]["steps"][0]["guest_id"]
        if g1 == results["changed_prompt_max"]["compare"]["gen_ids"] and g_chg == g_once_0:
            if results["f32_max_smp1_run1"]["compare"]["steps"][0]["guest_margin"] == results["changed_prompt_max"]["compare"]["steps"][0]["guest_margin"]:
                raise SystemExit("ERROR: changed prompt produced identical output (replay guard failed)")

        # Negative QEMU tests (bad hash RUN.BIN, missing MODEL.GGUF)
        neg_dir = _require_writable_dir(out_dir / "neg_bad_hash", "neg_bad_hash")
        bad_run = neg_dir / "RUN.BIN"
        raw_run = bytearray(case_dirs["f32_once"][1].read_bytes())
        raw_run[10] ^= 0xFF
        bad_run.write_bytes(bytes(raw_run))
        neg_img = neg_dir / "sandrune-bm.img"
        image.build_esp_image(efi_ci, fixture, bad_run, neg_img, arch="x86_64")
        neg_ser = neg_dir / "serial.log"
        neg_res = run_qemu.run_qemu_and_verify(
            neg_img, None, neg_ser, arch="x86_64", cpu="max", smp=1, mem_mb=512, timeout_s=15.0, expect_rc=67
        )
        neg_ser_txt = neg_ser.read_text(encoding="utf-8", errors="replace")
        if "BM_ERR_HASH" not in neg_ser_txt or "BM_ERR_EBS" in neg_ser_txt:
            raise SystemExit("ERROR: negative bad-hash QEMU boot error mismatch")

        miss_dir = _require_writable_dir(out_dir / "neg_missing_model", "neg_missing_model")
        miss_img = miss_dir / "sandrune-bm.img"
        shutil.copyfile(case_dirs["f32_once"][3], miss_img)
        _run_checked(
            ["mdel", "-i", f"{miss_img}@@{image.ESP_OFFSET_BYTES}", "::/MODEL.GGUF"],
            env={**os.environ, "MTOOLS_SKIP_CHECK": "1"},
        )
        miss_ser = miss_dir / "serial.log"
        miss_res = run_qemu.run_qemu_and_verify(
            miss_img, None, miss_ser, arch="x86_64", cpu="max", smp=1, mem_mb=512, timeout_s=15.0, expect_rc=67
        )
        miss_ser_txt = miss_ser.read_text(encoding="utf-8", errors="replace")
        if "BM_ERR_IO" not in miss_ser_txt or "BM_ERR_EBS" in miss_ser_txt:
            raise SystemExit("ERROR: negative missing-file QEMU boot error mismatch")
        neg_summary = {"bad_hash_rc": neg_res["qemu_rc"], "missing_model_rc": miss_res["qemu_rc"]}
    else:
        qemu_runs = [
            ("arm64_f32_max_el1_smp1", "f32_once", "max", 1, "NEON", False),
            ("arm64_f32_max_el1_smp4", "f32_once", "max", 4, "NEON", False),
            ("arm64_f32_max_el2_smp1", "f32_once", "max", 1, "NEON", True),
            ("arm64_f32_max_el2_smp4", "f32_once", "max", 4, "NEON", True),
            ("arm64_f32_a72_el1_smp4", "f32_once", "cortex-a72", 4, "NEON", False),
            ("arm64_mixed_max_el1_smp1", "mixed_once", "max", 1, "NEON", False),
            ("arm64_mixed_max_el1_smp4", "mixed_once", "max", 4, "NEON", False),
            ("arm64_q8_0_max_el1_smp1", "q8_0_once", "max", 1, "NEON", False),
            ("arm64_q8_0_max_el1_smp4", "q8_0_once", "max", 4, "NEON", False),
            ("arm64_q4_k_max_el1_smp1", "q4_k_once", "max", 1, "NEON", False),
            ("arm64_q4_k_max_el1_smp4", "q4_k_once", "max", 4, "NEON", False),
            ("arm64_q6_k_max_el1_smp1", "q6_k_once", "max", 1, "NEON", False),
            ("arm64_q6_k_max_el1_smp4", "q6_k_once", "max", 4, "NEON", False),
            ("arm64_q6_k_max_el2_smp4", "q6_k_once", "max", 4, "NEON", True),
        ]
        for label, cname, cpu_model, smp_n, exp_path, virt_el2 in qemu_runs:
            _, _, ref_p, img_p = case_dirs[cname]
            ser_p = out_dir / f"{label}.serial.log"
            res = run_qemu.run_qemu_and_verify(
                img_p,
                ref_p,
                ser_p,
                arch="aarch64",
                cpu=cpu_model,
                smp=smp_n,
                virtualization=virt_el2,
                mem_mb=512,
                timeout_s=30.0,
                expect_rc=0,
                expect_cpu_path=exp_path,
                expect_smp_cores=smp_n,
            )
            results[label] = res

        # Verify exact ARM64 -smp 1 vs -smp 4 logit parity (NMSE < 1e-12) across EL1, EL2 & all quant families
        for pair_name, s1_lbl, s4_lbl in (
            ("arm64_f32_el1", "arm64_f32_max_el1_smp1", "arm64_f32_max_el1_smp4"),
            ("arm64_f32_el2", "arm64_f32_max_el2_smp1", "arm64_f32_max_el2_smp4"),
            ("arm64_mixed_el1", "arm64_mixed_max_el1_smp1", "arm64_mixed_max_el1_smp4"),
            ("arm64_q8_0_el1", "arm64_q8_0_max_el1_smp1", "arm64_q8_0_max_el1_smp4"),
            ("arm64_q4_k_el1", "arm64_q4_k_max_el1_smp1", "arm64_q4_k_max_el1_smp4"),
            ("arm64_q6_k_el1", "arm64_q6_k_max_el1_smp1", "arm64_q6_k_max_el1_smp4"),
            ("arm64_q6_k_el2", "arm64_q6_k_max_el1_smp1", "arm64_q6_k_max_el2_smp4"),
        ):
            smp_parity[pair_name] = compare.compare_serial_logits(
                out_dir / f"{s1_lbl}.serial.log",
                out_dir / f"{s4_lbl}.serial.log",
                nmse_limit=1e-12,
            )
        neg_summary = {}

    summary = {
        "arch": arch,
        "full_job_wall_s": round(time.monotonic() - t_job0, 4),
        "efi_prod_sha256": image.sha256_file(efi_prod),
        "efi_ci_sha256": image.sha256_file(efi_ci),
        "f32_sha256": image.sha256_file(fixture),
        "mixed_sha256": image.sha256_file(mixed_gguf),
        "q8_0_sha256": image.sha256_file(q8_0_gguf),
        "q4_k_sha256": image.sha256_file(q4_k_gguf),
        "q6_k_sha256": image.sha256_file(q6_k_gguf),
        "smp_parity": smp_parity,
        "negative": neg_summary,
        "runs": results,
    }
    receipt_path = out_dir / f"baremetal-receipt-{arch}.json"
    receipt_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"ALL BAREMETAL TESTS PASSED (arch={arch}) in {summary['full_job_wall_s']:.2f}s (receipt={receipt_path})")
    return 0


def _validate_amd_common_ucode_hdr(data: bytes, label: str) -> tuple[int, int, int]:
    if len(data) < 32:
        raise SystemExit(f"ERROR: {label} is smaller than 32-byte AMD common_firmware_header ({len(data)} bytes)")
    size_bytes, hdr_size, hdr_ver_major, _hdr_ver_minor, _ip_maj, _ip_min, ucode_ver, ucode_size, ucode_off, _crc = (
        struct.unpack_from("<IIHHHHIIII", data, 0)
    )
    if hdr_ver_major == 0 or hdr_size < 32:
        raise SystemExit(f"ERROR: {label} has invalid AMD firmware header (major={hdr_ver_major}, hdr_size={hdr_size})")
    if size_bytes < hdr_size or size_bytes > len(data):
        raise SystemExit(f"ERROR: {label} size_bytes={size_bytes} exceeds file size={len(data)}")
    if ucode_size == 0 or ucode_off < hdr_size or (ucode_off + ucode_size) > size_bytes:
        raise SystemExit(
            f"ERROR: {label} ucode extent [{ucode_off}..{ucode_off + ucode_size}) invalid for size_bytes={size_bytes}"
        )
    return ucode_off, ucode_size, ucode_ver


_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_MAX_FW_DECOMPRESSED_BYTES = 16 * 1024 * 1024


def _read_fw_blob(raw_path: Path, label: str, allowed_root: Path | None = None) -> bytes:
    if raw_path.is_symlink():
        if allowed_root is None:
            raise SystemExit(f"ERROR: symlink not permitted for {label}: {raw_path}")
        resolved = raw_path.resolve()
        try:
            resolved.relative_to(allowed_root)
        except ValueError:
            raise SystemExit(f"ERROR: symlink escapes --from-dir for {label}: {raw_path} -> {resolved}")
        src = _require_ordinary_file(resolved, f"--{label.lower()}")
    else:
        src = _require_ordinary_file(raw_path.resolve(), f"--{label.lower()}")

    st_sz = src.stat().st_size
    if st_sz == 0 or st_sz > _MAX_FW_DECOMPRESSED_BYTES:
        raise SystemExit(f"ERROR: firmware component size invalid for {label} ({st_sz} bytes; limit {_MAX_FW_DECOMPRESSED_BYTES}): {src}")
    data = src.read_bytes()

    if data[:4] == _ZSTD_MAGIC or src.suffix.lower() == ".zst":
        if data[:4] != _ZSTD_MAGIC:
            raise SystemExit(f"ERROR: invalid zstd header for {label}: {src}")
        decompressed: bytes | None = None
        try:
            import zstandard as _zstd_mod  # type: ignore[import-not-found]
            dctx = _zstd_mod.ZstdDecompressor()
            with dctx.stream_reader(data) as rdr:
                decompressed = rdr.read(_MAX_FW_DECOMPRESSED_BYTES + 1)
        except Exception:
            decompressed = None
        if decompressed is None:
            try:
                from compression import zstd as _py_zstd  # type: ignore[import-not-found]
                decomp = _py_zstd.ZstdDecompressor()
                decompressed = decomp.decompress(data, max_length=_MAX_FW_DECOMPRESSED_BYTES + 1)
            except Exception:
                decompressed = None
        if decompressed is None:
            zstd_bin = shutil.which("zstd")
            if not zstd_bin:
                raise SystemExit(
                    f"ERROR: {label} ({src.name}) is zstd-compressed but neither Python zstd nor 'zstd' CLI is available"
                )
            with subprocess.Popen(
                [zstd_bin, "-dc", "--", str(src)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as proc:
                assert proc.stdout is not None and proc.stderr is not None
                decompressed = proc.stdout.read(_MAX_FW_DECOMPRESSED_BYTES + 1)
                if len(decompressed) > _MAX_FW_DECOMPRESSED_BYTES:
                    proc.kill()
                    proc.wait()
                    raise SystemExit(
                        f"ERROR: decompressed {label} exceeded {_MAX_FW_DECOMPRESSED_BYTES} byte cap"
                    )
                err_b = proc.stderr.read(4096)
                rc = proc.wait()
                if rc != 0:
                    raise SystemExit(f"ERROR: zstd decompression failed for {label}: {err_b.decode('utf-8', 'replace').strip()}")
        if not decompressed or len(decompressed) > _MAX_FW_DECOMPRESSED_BYTES:
            raise SystemExit(
                f"ERROR: decompressed {label} size invalid ({len(decompressed)} bytes; limit {_MAX_FW_DECOMPRESSED_BYTES})"
            )
        return decompressed
    return data


def _resolve_from_dir(fw_dir: Path, stem: str) -> Path | None:
    for suffix in (".bin", ".bin.zst"):
        cand = fw_dir / f"{stem}{suffix}"
        if cand.exists() or cand.is_symlink():
            return cand
    return None


def _try_parse_amd_common_ucode_hdr(data: bytes) -> tuple[int, int, int] | None:
    if len(data) < 32:
        return None
    size_bytes, hdr_size, hdr_ver_major, _hdr_ver_minor, _ip_maj, _ip_min, ucode_ver, ucode_size, ucode_off, _crc = (
        struct.unpack_from("<IIHHHHIIII", data, 0)
    )
    if hdr_ver_major == 0 or hdr_size < 32:
        return None
    if size_bytes < hdr_size or size_bytes > len(data):
        return None
    if ucode_size == 0 or ucode_off < hdr_size or (ucode_off + ucode_size) > size_bytes:
        return None
    return ucode_off, ucode_size, ucode_ver


def cmd_pack_fw(args: argparse.Namespace) -> int:
    out_path = Path(args.out).resolve()
    _reject_ctrl(str(out_path), "--out")
    if str(out_path).startswith("/dev/"):
        raise SystemExit(f"ERROR: --out cannot target a device path: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    vendor_id = int(args.vendor, 0)
    device_id = int(args.device, 0)
    if not (0 < vendor_id <= 0xFFFF) or not (0 <= device_id <= 0xFFFF):
        raise SystemExit("ERROR: --vendor and --device must be valid 16-bit PCI IDs")

    from_dir_raw = getattr(args, "from_dir", None)
    from_dir: Path | None = None
    if from_dir_raw:
        _reject_ctrl(str(from_dir_raw), "--from-dir")
        from_dir = Path(from_dir_raw).resolve()
        if not from_dir.is_dir():
            raise SystemExit(f"ERROR: --from-dir is not a directory: {from_dir}")

    # (fw_type, arg_val, stem, label, requires_amd_hdr)
    specs = [
        (0xFE, args.toc, "vangogh_toc", "PSP_TOC", False),
        (0xFD, args.asd, "vangogh_asd", "PSP_ASD", False),
        (13, args.rlc, "vangogh_rlc", "RLC_G", True),
        (5, args.mec, "vangogh_mec", "CP_MEC_ME1", True),
        (6, args.mec2, "vangogh_mec2", "CP_MEC_ME2", True),
        (14, args.sdma, "vangogh_sdma", "SDMA0", True),
    ]

    entries: list[tuple[int, str, bytes, int, int, int, bytes]] = []
    for fw_type, raw_path, stem, label, need_hdr in specs:
        src_path: Path | None = None
        allowed_root: Path | None = None
        if raw_path:
            _reject_ctrl(str(raw_path), f"--{label.lower()}")
            src_path = Path(raw_path)
        elif from_dir is not None:
            src_path = _resolve_from_dir(from_dir, stem)
            allowed_root = from_dir
        if src_path is None:
            continue
        blob = _read_fw_blob(src_path, label, allowed_root=allowed_root)
        ucode_off = 0
        ucode_sz = len(blob)
        ucode_ver = 0
        if need_hdr:
            ucode_off, ucode_sz, ucode_ver = _validate_amd_common_ucode_hdr(blob, label)
        else:
            opt = _try_parse_amd_common_ucode_hdr(blob)
            if opt is not None:
                ucode_off, ucode_sz, ucode_ver = opt
        entries.append((fw_type, label, blob, ucode_off, ucode_sz, ucode_ver, hashlib.sha256(blob).digest()))

    present_types = {e[0] for e in entries}
    if not {0xFE, 13, 5}.issubset(present_types):
        raise SystemExit("ERROR: Van Gogh SRFW v2 bundle requires --toc, --rlc, and --mec (or --from-dir)")

    table_end = 16 + len(entries) * 48
    cur_off = (table_end + 255) & ~255
    toc_bytes = bytearray(struct.pack("<IIII", 0x32424756, len(entries), 0, 0))
    body = bytearray()
    manifest_entries = []

    for fw_type, label, blob, ucode_off, ucode_sz, ucode_ver, digest in entries:
        pad = cur_off - (table_end + len(body))
        if pad > 0:
            body.extend(b"\x00" * pad)
        toc_bytes.extend(struct.pack("<IIII", fw_type, cur_off, len(blob), ucode_ver))
        toc_bytes.extend(digest)
        body.extend(blob)
        manifest_entries.append({
            "label": label,
            "fw_type": fw_type,
            "offset": cur_off,
            "size": len(blob),
            "ucode_offset": ucode_off,
            "ucode_size": ucode_sz,
            "ucode_version": ucode_ver,
            "sha256": digest.hex(),
        })
        cur_off = ((cur_off + len(blob)) + 255) & ~255

    payload = bytes(toc_bytes) + bytes(body)
    payload_sha = hashlib.sha256(payload).digest()
    srfw_hdr = struct.pack("<IIHHI", 0x57465253, 2, vendor_id, device_id, len(payload)) + payload_sha
    bundle = srfw_hdr + payload
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(bundle)
            fh.flush()
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    os.replace(tmp_path, out_path)

    receipt = {
        "format": "SRFW-v2",
        "vendor_id": f"0x{vendor_id:04x}",
        "device_id": f"0x{device_id:04x}",
        "total_bytes": len(bundle),
        "payload_bytes": len(payload),
        "bundle_sha256": hashlib.sha256(bundle).hexdigest(),
        "payload_sha256": payload_sha.hex(),
        "components": manifest_entries,
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    mfd, mtmp_name = tempfile.mkstemp(prefix=f".{manifest_path.name}.", suffix=".tmp", dir=str(manifest_path.parent))
    mtmp_path = Path(mtmp_name)
    try:
        with os.fdopen(mfd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(receipt, indent=2) + "\n")
            fh.flush()
    except Exception:
        mtmp_path.unlink(missing_ok=True)
        raise
    os.replace(mtmp_path, manifest_path)
    print(json.dumps(receipt, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="sandrune baremetal", description="SandRunes Bare-Metal Mode toolchain")
    sub = ap.add_subparsers(dest="bm_cmd", required=True)

    pd = sub.add_parser("doctor", help="Check freestanding clang/lld/UEFI/QEMU/mtools availability")
    pd.add_argument("--arch", default="x86_64", choices=["x86_64", "aarch64"])
    pd.add_argument("--json", action="store_true")
    pd.set_defaults(fn=cmd_doctor)

    pb = sub.add_parser("build", help="Build production & CI EFI image + host CPU oracle")
    pb.add_argument("--arch", default="x86_64", choices=["x86_64", "aarch64"])
    pb.add_argument("--target", default="generic", choices=["generic", "steamdeck"])
    pb.add_argument("--model", default=None, help="Optional GGUF model to also emit a bootable USB ESP image")
    pb.add_argument("--prompt", default="Once")
    pb.add_argument("--ctx", type=int, default=256)
    pb.add_argument("--tokens", type=int, default=32)
    pb.add_argument("--out", required=True)
    pb.set_defaults(fn=cmd_build)

    pi = sub.add_parser("image", help="Build a bootable GPT+FAT32 ESP disk image")
    pi.add_argument("--arch", default="x86_64", choices=["x86_64", "aarch64"])
    pi.add_argument("--target", default="generic", choices=["generic", "steamdeck"])
    pi.add_argument("--model", required=True)
    pi.add_argument("--prompt", default="Once")
    pi.add_argument("--ctx", type=int, default=64)
    pi.add_argument("--tokens", type=int, default=4)
    pi.add_argument("--ci", action="store_true", help="Build with CI serial logits + debug exit")
    pi.add_argument("--out", required=True)
    pi.set_defaults(fn=cmd_image)

    pt = sub.add_parser("test", help="Run full oracle + ASan/UBSan + QEMU/UEFI verification matrix")
    pt.add_argument("--arch", default="x86_64", choices=["x86_64", "aarch64"])
    pt.add_argument("--fixture", required=True)
    pt.add_argument("--out", required=True)
    pt.set_defaults(fn=cmd_test)

    pf = sub.add_parser("pack-fw", help="Pack verified AMD Van Gogh microcode into SRFW v2 GPU.BIN")
    pf.add_argument("--from-dir", default=None, help="Auto-discover vangogh_*.bin[.zst] from firmware directory")
    pf.add_argument("--toc", default=None, help="Path to vangogh_toc.bin[.zst]")
    pf.add_argument("--rlc", default=None, help="Path to vangogh_rlc.bin[.zst]")
    pf.add_argument("--mec", default=None, help="Path to vangogh_mec.bin[.zst] (ME1)")
    pf.add_argument("--asd", default=None, help="Optional path to vangogh_asd.bin[.zst]")
    pf.add_argument("--mec2", default=None, help="Optional path to vangogh_mec2.bin[.zst] (ME2)")
    pf.add_argument("--sdma", default=None, help="Optional path to vangogh_sdma.bin[.zst]")
    pf.add_argument("--vendor", default="0x1002", help="PCI vendor ID (default 0x1002)")
    pf.add_argument("--device", default="0x163f", help="PCI device ID (default 0x163f Van Gogh)")
    pf.add_argument("--out", required=True, help="Output GPU.BIN path")
    pf.set_defaults(fn=cmd_pack_fw)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
