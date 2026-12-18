#!/usr/bin/env python3
"""GPT + FAT32 ESP image builder for SandRunes Bare-Metal Mode."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

SECTOR_SIZE = 512
ESP_START_LBA = 2048
ESP_OFFSET_BYTES = ESP_START_LBA * SECTOR_SIZE
TINY_IMAGE_BYTES = 128 * 1024 * 1024
BM_GUEST_MAX_FILE_BYTES = 512 * 1024 * 1024
FAT32_MAX_FILE_BYTES = (1 << 32) - 1


class ImageError(RuntimeError):
    """Raised when disk image construction or verification fails."""


def reject_control_chars(value: str, label: str) -> str:
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ImageError(f"{label} contains disallowed control characters")
    return value


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _run_tool(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[bytes]:
    res = subprocess.run(cmd, env=env, capture_output=True)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", "replace").strip()
        out = res.stdout.decode("utf-8", "replace").strip()
        raise ImageError(f"Command failed ({' '.join(cmd)}): {err or out}")
    return res


def _require_tools() -> None:
    for tool in ("sgdisk", "mkfs.fat", "mmd", "mcopy", "mdir"):
        if shutil.which(tool) is None:
            raise ImageError(f"Required tool {tool!r} not found on PATH")


def _validate_ordinary_input(path: Path, label: str) -> Path:
    reject_control_chars(str(path), label)
    if not path.exists() or not path.is_file():
        raise ImageError(f"{label} must be an existing regular file: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise ImageError(f"{label} is empty: {path}")
    if size > BM_GUEST_MAX_FILE_BYTES:
        raise ImageError(
            f"{label} exceeds bare-metal guest 512 MiB max file size "
            f"({BM_GUEST_MAX_FILE_BYTES} bytes, got {size} bytes): {path}"
        )
    if size > FAT32_MAX_FILE_BYTES:
        raise ImageError(f"{label} exceeds FAT32 4 GiB-1 file limit: {size} bytes")
    return path


def _validate_output_path(out_path: Path) -> Path:
    reject_control_chars(str(out_path), "--out")
    if str(out_path).startswith("/dev/"):
        raise ImageError(f"Refusing to write to device node: {out_path}")
    if out_path.exists() or out_path.is_symlink():
        raise ImageError(f"Output path already exists (fresh output required): {out_path}")
    if not out_path.parent.exists():
        raise ImageError(f"Output parent directory does not exist: {out_path.parent}")
    if not os.access(out_path.parent, os.W_OK):
        raise ImageError(f"Output parent directory is not writable: {out_path.parent}")
    return out_path


def _verify_gpt_copies(img_path: Path, total_sectors: int, esp_end_lba: int) -> None:
    with img_path.open("rb") as f:
        mbr = f.read(512)
        if len(mbr) != 512 or mbr[510:512] != b"\x55\xaa":
            raise ImageError("Invalid protective MBR signature")
        if mbr[450] != 0xEE:
            raise ImageError(f"Expected protective MBR type 0xEE, got 0x{mbr[450]:02x}")

        primary = bytearray(f.read(512))
        if len(primary) != 512 or primary[0:8] != b"EFI PART":
            raise ImageError("Missing primary GPT header")
        hdr_size = struct.unpack_from("<I", primary, 12)[0]
        if hdr_size < 92 or hdr_size > 512:
            raise ImageError(f"Invalid primary GPT header size: {hdr_size}")
        stored_crc = struct.unpack_from("<I", primary, 16)[0]
        primary[16:20] = b"\x00\x00\x00\x00"
        calc_crc = zlib.crc32(primary[:hdr_size]) & 0xFFFFFFFF
        if stored_crc != calc_crc:
            raise ImageError("Primary GPT header CRC32 mismatch")

        cur_lba, alt_lba, first_u, last_u = struct.unpack_from("<QQQQ", primary, 24)
        part_lba, num_parts, part_sz, part_crc = struct.unpack_from("<QIII", primary, 72)
        if cur_lba != 1 or alt_lba != total_sectors - 1:
            raise ImageError(f"Unexpected primary/backup LBA: {cur_lba} / {alt_lba}")

        f.seek(part_lba * SECTOR_SIZE)
        entries = f.read(num_parts * part_sz)
        if (zlib.crc32(entries) & 0xFFFFFFFF) != part_crc:
            raise ImageError("Primary GPT partition table CRC32 mismatch")
        first_lba, last_lba = struct.unpack_from("<QQ", entries, 32)
        if first_lba != ESP_START_LBA or last_lba != esp_end_lba:
            raise ImageError(f"ESP LBA mismatch: got {first_lba}..{last_lba}, expected {ESP_START_LBA}..{esp_end_lba}")

        f.seek((total_sectors - 1) * SECTOR_SIZE)
        backup = bytearray(f.read(512))
        if len(backup) != 512 or backup[0:8] != b"EFI PART":
            raise ImageError("Missing backup GPT header")
        b_hdr_size = struct.unpack_from("<I", backup, 12)[0]
        if b_hdr_size < 92 or b_hdr_size > 512:
            raise ImageError(f"Invalid backup GPT header size: {b_hdr_size}")
        b_stored_crc = struct.unpack_from("<I", backup, 16)[0]
        backup[16:20] = b"\x00\x00\x00\x00"
        if (zlib.crc32(backup[:b_hdr_size]) & 0xFFFFFFFF) != b_stored_crc:
            raise ImageError("Backup GPT header CRC32 mismatch")
        b_cur_lba, b_alt_lba, b_first_u, b_last_u = struct.unpack_from("<QQQQ", backup, 24)
        if b_cur_lba != total_sectors - 1 or b_alt_lba != 1:
            raise ImageError("Backup GPT LBA pointers invalid")
        if b_first_u != first_u or b_last_u != last_u or primary[56:72] != backup[56:72]:
            raise ImageError("Primary and backup GPT disk metadata mismatch")
        b_part_lba, b_num, b_sz, b_pcrc = struct.unpack_from("<QIII", backup, 72)
        if b_num != num_parts or b_sz != part_sz:
            raise ImageError(f"Primary and backup GPT entry layout mismatch: ({num_parts},{part_sz}) vs ({b_num},{b_sz})")
        f.seek(b_part_lba * SECTOR_SIZE)
        b_entries = f.read(b_num * b_sz)
        if (zlib.crc32(b_entries) & 0xFFFFFFFF) != b_pcrc:
            raise ImageError("Backup GPT partition table CRC32 mismatch")
        if b_entries != entries:
            raise ImageError("Primary and backup GPT partition entry arrays do not match")


def _efi_boot_filename(arch: str) -> str:
    if arch == "x86_64":
        return "BOOTX64.EFI"
    if arch == "aarch64":
        return "BOOTAA64.EFI"
    raise ImageError(f"Unsupported architecture {arch!r} (expected x86_64 or aarch64)")


def build_esp_image(
    efi_path: Path,
    model_path: Path,
    run_path: Path,
    out_img: Path,
    *,
    arch: str = "x86_64",
) -> dict[str, object]:
    _require_tools()
    efi_name = _efi_boot_filename(arch)
    efi_esp_path = f"::/EFI/BOOT/{efi_name}"
    _validate_ordinary_input(efi_path, "--efi")
    _validate_ordinary_input(model_path, "--model")
    _validate_ordinary_input(run_path, "--run")
    _validate_output_path(out_img)

    payload_bytes = efi_path.stat().st_size + model_path.stat().st_size + run_path.stat().st_size
    min_needed = payload_bytes + 16 * 1024 * 1024
    img_bytes = TINY_IMAGE_BYTES
    if min_needed > TINY_IMAGE_BYTES - 4 * 1024 * 1024:
        mib = (min_needed + 4 * 1024 * 1024 + (1024 * 1024 - 1)) // (1024 * 1024)
        img_bytes = mib * 1024 * 1024

    total_sectors = img_bytes // SECTOR_SIZE
    esp_end_lba = total_sectors - 2049
    esp_sectors = esp_end_lba - ESP_START_LBA + 1
    esp_bytes = esp_sectors * SECTOR_SIZE

    tmp_img = out_img.with_name(f".{out_img.name}.tmp.{os.getpid()}")

    mtools_env = {**os.environ, "MTOOLS_SKIP_CHECK": "1"}

    try:
        fd = os.open(tmp_img, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(fd, "wb") as f:
            f.truncate(img_bytes)

        _run_tool([
            "sgdisk",
            "--clear",
            f"--new=1:{ESP_START_LBA}:{esp_end_lba}",
            "--typecode=1:EF00",
            "--change-name=1:SANDRUNE_ESP",
            str(tmp_img),
        ])

        with tempfile.TemporaryDirectory(prefix="sandrune-esp-") as tmpdir:
            part_img = Path(tmpdir) / "esp.fat"
            with part_img.open("wb") as pf:
                pf.truncate(esp_bytes)

            _run_tool(["mkfs.fat", "-F", "32", "-s", "1", "-n", "SANDRUNE", str(part_img)])
            _run_tool(["mmd", "-i", str(part_img), "::/EFI", "::/EFI/BOOT"], env=mtools_env)
            _run_tool(["mcopy", "-i", str(part_img), str(efi_path.resolve()), efi_esp_path], env=mtools_env)
            _run_tool(["mcopy", "-i", str(part_img), str(model_path.resolve()), "::/MODEL.GGUF"], env=mtools_env)
            _run_tool(["mcopy", "-i", str(part_img), str(run_path.resolve()), "::/RUN.BIN"], env=mtools_env)

            # Insert partition at byte 1048576 without truncating backup GPT
            with tmp_img.open("r+b") as dst, part_img.open("rb") as src:
                dst.seek(ESP_OFFSET_BYTES)
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
                dst.flush()

        _run_tool(["sgdisk", "--verify", str(tmp_img)])
        _verify_gpt_copies(tmp_img, total_sectors, esp_end_lba)

        part_spec = f"{tmp_img}@@{ESP_OFFSET_BYTES}"
        _run_tool(["mdir", "-i", part_spec, "::/EFI/BOOT"], env=mtools_env)
        _run_tool(["mdir", "-i", part_spec, "::/"], env=mtools_env)

        hashes: dict[str, str] = {}
        for src_p, img_p in (
            (efi_path, efi_esp_path),
            (model_path, "::/MODEL.GGUF"),
            (run_path, "::/RUN.BIN"),
        ):
            expected = sha256_file(src_p)
            res = _run_tool(["mcopy", "-i", part_spec, img_p, "-"], env=mtools_env)
            actual = hashlib.sha256(res.stdout).hexdigest()
            if actual != expected:
                raise ImageError(f"ESP hash mismatch for {img_p}: expected {expected}, got {actual}")
            hashes[img_p] = actual

        try:
            os.link(tmp_img, out_img)
        except FileExistsError as exc:
            raise ImageError(f"Output path already exists (fresh output required): {out_img}") from exc
    finally:
        if tmp_img.exists():
            tmp_img.unlink()

    return {
        "image": str(out_img),
        "bytes": img_bytes,
        "esp_start_lba": ESP_START_LBA,
        "esp_end_lba": esp_end_lba,
        "esp_bytes": esp_bytes,
        "hashes": hashes,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build GPT + FAT32 ESP image for SandRunes Bare-Metal Mode")
    ap.add_argument("--efi", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--arch", default="x86_64", choices=["x86_64", "aarch64"])
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    try:
        info = build_esp_image(args.efi, args.model, args.run, args.out, arch=args.arch)
    except ImageError as exc:
        print(f"ERROR: {exc}")
        return 1

    print(
        f"IMAGE_OK path={info['image']} bytes={info['bytes']} "
        f"esp={info['esp_start_lba']}..{info['esp_end_lba']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
