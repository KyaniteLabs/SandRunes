#!/usr/bin/env bash
set -euo pipefail

SCHEMA_VERSION="1.0"
PROMPT="Explain why 17 + 25 equals 42 in one short sentence."

usage() {
  cat <<'EOF'
Usage: sandrune-android-verify.sh [options]

Options:
  --profile <edge|dory2>  Verification profile (default: edge)
  --model <gguf>          Model path (required unless --dry-run)
  --bin-dir <dir>         Binary directory (default: script directory)
  --out <json>            Receipt path (default: ./sandrune_android_verify_receipt.json)
  --cpu-only              Skip Vulkan steps and leave Vulkan parity null
  --threads <N>           Thread count (default: 4)
  --dry-run               Print planned commands without running or writing
  -h, --help              Show this help

Exit codes:
  0  All executed steps passed and all active parity checks matched (or --dry-run/--help)
  1  Receipt written, but one or more steps failed/missing or parity mismatched
  2  CLI usage error
EOF
}

die() {
  printf 'sandrune-android-verify: %s\n' "$*" >&2
  exit 2
}

check_value() {
  local name="$1"
  local value="$2"
  [[ -n "$value" ]] || die "empty value for $name"
  if [[ "$value" == *[[:cntrl:]]* ]]; then
    die "control characters are not allowed in $name"
  fi
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROFILE="edge"
MODEL=""
MODEL_SET=0
BIN_DIR="$SCRIPT_DIR"
OUT="./sandrune_android_verify_receipt.json"
CPU_ONLY=0
THREADS="4"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --cpu-only)
      CPU_ONLY=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --profile)
      [[ $# -ge 2 ]] || die "missing value for --profile"
      PROFILE="$2"
      check_value "--profile" "$PROFILE"
      shift 2
      ;;
    --model)
      [[ $# -ge 2 ]] || die "missing value for --model"
      MODEL="$2"
      check_value "--model" "$MODEL"
      MODEL_SET=1
      shift 2
      ;;
    --bin-dir)
      [[ $# -ge 2 ]] || die "missing value for --bin-dir"
      BIN_DIR="$2"
      check_value "--bin-dir" "$BIN_DIR"
      shift 2
      ;;
    --out)
      [[ $# -ge 2 ]] || die "missing value for --out"
      OUT="$2"
      check_value "--out" "$OUT"
      shift 2
      ;;
    --threads)
      [[ $# -ge 2 ]] || die "missing value for --threads"
      THREADS="$2"
      check_value "--threads" "$THREADS"
      shift 2
      ;;
    *)
      die "unknown option: $1"
      ;;
  esac
done

if [[ "$PROFILE" != "edge" && "$PROFILE" != "dory2" ]]; then
  die "invalid profile: $PROFILE"
fi
if [[ ! "$THREADS" =~ ^[1-9][0-9]*$ ]]; then
  die "invalid thread count: $THREADS"
fi
if [[ $MODEL_SET -eq 0 ]]; then
  if [[ $DRY_RUN -eq 1 ]]; then
    MODEL="placeholder.gguf"
  else
    die "missing required --model"
  fi
fi

if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$BIN_DIR:$LD_LIBRARY_PATH"
else
  export LD_LIBRARY_PATH="$BIN_DIR"
fi

quote_arg() {
  local s="$1"
  if [[ "$s" =~ ^[A-Za-z0-9_./:=+,%-]+$ ]]; then
    printf '%s' "$s"
  else
    printf '"%s"' "$s"
  fi
}

dry_cmd() {
  local arg out=""
  for arg in "$@"; do
    if [[ -n "$out" ]]; then
      out+=" "
    fi
    out+="$(quote_arg "$arg")"
  done
  printf '%s\n' "$out"
}

dry_edge_commands() {
  if [[ $CPU_ONLY -eq 0 ]]; then
    dry_cmd "$BIN_DIR/vk_roof_probe"
  fi
  dry_cmd "$BIN_DIR/test-backend-ops" test -b CPU -o RMS_NORM
  dry_cmd "$BIN_DIR/test-backend-ops" test -b CPU -o GATED_DELTA_NET
  if [[ $CPU_ONLY -eq 0 ]]; then
    dry_cmd "$BIN_DIR/test-backend-ops" test -b Vulkan0 -o RMS_NORM
    dry_cmd "$BIN_DIR/test-backend-ops" test -b Vulkan0 -o GATED_DELTA_NET
  fi
  dry_cmd "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -n 64 --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" -ngl 0
  if [[ $CPU_ONLY -eq 0 ]]; then
    dry_cmd "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -n 64 --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" -ngl 99
  fi
  dry_cmd "$BIN_DIR/llama-bench" -m "$MODEL" -p 128 -n 32 -t "$THREADS" -ctk q8_0 -ctv q8_0 -o json -ngl 0
  if [[ $CPU_ONLY -eq 0 ]]; then
    dry_cmd "$BIN_DIR/llama-bench" -m "$MODEL" -p 128 -n 32 -t "$THREADS" -ctk q8_0 -ctv q8_0 -o json -ngl 99
  fi
}

dry_dory2_commands() {
  local loops kv
  for loops in 1 2 3 4; do
    for kv in last_loop per_loop; do
      dry_cmd "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -n 64 --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" --dory2-loops "$loops" --dory2-kv-mode "$kv" -ngl 0
      if [[ $CPU_ONLY -eq 0 ]]; then
        dry_cmd "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -n 64 --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" --dory2-loops "$loops" --dory2-kv-mode "$kv" -ngl 99
      fi
    done
  done
  dry_cmd env SANDRUNE_LOOP_DRAFT=1 SANDRUNE_LOOP_DRAFT_K=1 "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -n 64 --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" --dory2-loops 4 --dory2-kv-mode last_loop -ngl 0
  if [[ $CPU_ONLY -eq 0 ]]; then
    dry_cmd env SANDRUNE_LOOP_DRAFT=1 SANDRUNE_LOOP_DRAFT_K=1 "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -n 64 --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" --dory2-loops 4 --dory2-kv-mode last_loop -ngl 99
  fi
}

if [[ $DRY_RUN -eq 1 ]]; then
  dry_edge_commands
  if [[ "$PROFILE" == "dory2" ]]; then
    dry_dory2_commands
  fi
  exit 0
fi

TMP_RUN="$(mktemp -d)"
trap 'rm -rf "$TMP_RUN"' EXIT

HARDWARE=""
SOC_MODEL=""
CPUINFO_HARDWARE=""
CPUINFO_FPHP_OR_ASIMDHP="false"
CPUINFO_ASIMDDP="false"
CPUINFO_I8MM="false"
CPUINFO_SVE="false"
CPUINFO_SVE2="false"
MEM_TOTAL=""
MEM_AVAILABLE=""
CPU_PARTS=()
CPU_BACKEND_VARIANTS=()

STEP_NAMES=()
declare -A STEP_STATUS=()
declare -A STEP_RC=()
declare -A STEP_SHA=()
PARITY_NAMES=()
declare -A PARITY=()

bool_str() {
  if [[ "$1" -eq 1 ]]; then
    printf 'true'
  else
    printf 'false'
  fi
}

sha256_file() {
  local file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$file" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$file" | awk '{print $1}'
  else
    die "sha256sum or shasum is required"
  fi
}

capture_device() {
  local line base lib
  if command -v getprop >/dev/null 2>&1; then
    HARDWARE="$(getprop ro.hardware 2>/dev/null || true)"
    SOC_MODEL="$(getprop ro.soc.model 2>/dev/null || true)"
  fi
  if [[ -r /proc/cpuinfo ]]; then
    CPUINFO_HARDWARE="$(awk -F: '/^Hardware[[:space:]]*:/ { v=$2; gsub(/^[[:space:]]+|[[:space:]]+$/, "", v); print v; exit }' /proc/cpuinfo 2>/dev/null || true)"
    while IFS= read -r line; do
      if [[ -n "$line" ]]; then
        CPU_PARTS+=("$line")
      fi
    done < <(awk -F: '/^CPU part[[:space:]]*:/ { v=$2; gsub(/^[[:space:]]+|[[:space:]]+$/, "", v); if (v != "") print v }' /proc/cpuinfo 2>/dev/null | LC_ALL=C sort -u)
    if grep -Eq '(^|[[:space:]])(fphp|asimdhp)([[:space:]]|$)' /proc/cpuinfo 2>/dev/null; then
      CPUINFO_FPHP_OR_ASIMDHP="true"
    fi
    if grep -Eq '(^|[[:space:]])asimddp([[:space:]]|$)' /proc/cpuinfo 2>/dev/null; then
      CPUINFO_ASIMDDP="true"
    fi
    if grep -Eq '(^|[[:space:]])i8mm([[:space:]]|$)' /proc/cpuinfo 2>/dev/null; then
      CPUINFO_I8MM="true"
    fi
    if grep -Eq '(^|[[:space:]])sve([[:space:]]|$)' /proc/cpuinfo 2>/dev/null; then
      CPUINFO_SVE="true"
    fi
    if grep -Eq '(^|[[:space:]])sve2([[:space:]]|$)' /proc/cpuinfo 2>/dev/null; then
      CPUINFO_SVE2="true"
    fi
  fi
  MEM_TOTAL="$(awk '$1 == "MemTotal:" { $1=""; sub(/^[[:space:]]+/, ""); print; exit }' /proc/meminfo 2>/dev/null || true)"
  MEM_AVAILABLE="$(awk '$1 == "MemAvailable:" { $1=""; sub(/^[[:space:]]+/, ""); print; exit }' /proc/meminfo 2>/dev/null || true)"
  if [[ -d "$BIN_DIR" ]]; then
    shopt -s nullglob
    local libs=("$BIN_DIR"/libggml-cpu-*.so)
    shopt -u nullglob
    if (( ${#libs[@]} > 0 )); then
      while IFS= read -r base; do
        if [[ -n "$base" ]]; then
          CPU_BACKEND_VARIANTS+=("$base")
        fi
      done < <(for lib in "${libs[@]}"; do printf '%s\n' "${lib##*/}"; done | LC_ALL=C sort -u)
    fi
  fi
}

record_missing() {
  local step="$1"
  STEP_STATUS["$step"]="missing"
  STEP_RC["$step"]=""
  STEP_SHA["$step"]=""
  STEP_NAMES+=("$step")
}

finish_split() {
  local step="$1"
  local rc="$2"
  local sha
  sha="$(sha256_file "$TMP_RUN/${step}.out")"
  STEP_RC["$step"]="$rc"
  STEP_SHA["$step"]="$sha"
  if [[ "$rc" -eq 0 ]]; then
    STEP_STATUS["$step"]="ok"
  else
    STEP_STATUS["$step"]="failed"
  fi
  STEP_NAMES+=("$step")
}

run_capture() {
  local step="$1"
  shift
  local bin="$1"
  if [[ ! -e "$bin" ]]; then
    record_missing "$step"
    return 0
  fi
  local rc=0
  local file="$TMP_RUN/${step}.combined"
  set +e
  "$@" >"$file" 2>&1
  rc=$?
  set -e
  local sha
  sha="$(sha256_file "$file")"
  STEP_RC["$step"]="$rc"
  STEP_SHA["$step"]="$sha"
  if [[ "$rc" -eq 0 ]]; then
    STEP_STATUS["$step"]="ok"
  else
    STEP_STATUS["$step"]="failed"
  fi
  STEP_NAMES+=("$step")
}

run_capture_split() {
  local step="$1"
  shift
  local bin="$1"
  if [[ ! -e "$bin" ]]; then
    record_missing "$step"
    return 0
  fi
  local rc=0
  set +e
  "$@" >"$TMP_RUN/${step}.out" 2>"$TMP_RUN/${step}.err"
  rc=$?
  set -e
  finish_split "$step" "$rc"
}

run_draft_split() {
  local step="$1"
  shift
  local bin="$1"
  shift
  if [[ ! -e "$bin" ]]; then
    record_missing "$step"
    return 0
  fi
  local rc=0
  set +e
  env SANDRUNE_LOOP_DRAFT=1 SANDRUNE_LOOP_DRAFT_K=1 "$bin" "$@" >"$TMP_RUN/${step}.out" 2>"$TMP_RUN/${step}.err"
  rc=$?
  set -e
  finish_split "$step" "$rc"
}

execute_edge() {
  if [[ $CPU_ONLY -eq 0 ]]; then
    run_capture vk_roof_probe "$BIN_DIR/vk_roof_probe"
  fi
  run_capture backend_cpu_rms_norm "$BIN_DIR/test-backend-ops" test -b CPU -o RMS_NORM
  run_capture backend_cpu_gdn "$BIN_DIR/test-backend-ops" test -b CPU -o GATED_DELTA_NET
  if [[ $CPU_ONLY -eq 0 ]]; then
    run_capture backend_vulkan_rms_norm "$BIN_DIR/test-backend-ops" test -b Vulkan0 -o RMS_NORM
    run_capture backend_vulkan_gdn "$BIN_DIR/test-backend-ops" test -b Vulkan0 -o GATED_DELTA_NET
  fi
  run_capture_split completion_cpu "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -n 64 --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" -ngl 0
  if [[ $CPU_ONLY -eq 0 ]]; then
    run_capture_split completion_vulkan "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -n 64 --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" -ngl 99
  fi
  run_capture_split bench_cpu "$BIN_DIR/llama-bench" -m "$MODEL" -p 128 -n 32 -t "$THREADS" -ctk q8_0 -ctv q8_0 -o json -ngl 0
  if [[ $CPU_ONLY -eq 0 ]]; then
    run_capture_split bench_vulkan "$BIN_DIR/llama-bench" -m "$MODEL" -p 128 -n 32 -t "$THREADS" -ctk q8_0 -ctv q8_0 -o json -ngl 99
  fi
}

execute_dory2() {
  local loops kv step
  for loops in 1 2 3 4; do
    for kv in last_loop per_loop; do
      step="completion_cpu_l${loops}_${kv}"
      run_capture_split "$step" "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -n 64 --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" --dory2-loops "$loops" --dory2-kv-mode "$kv" -ngl 0
      if [[ $CPU_ONLY -eq 0 ]]; then
        step="completion_vulkan_l${loops}_${kv}"
        run_capture_split "$step" "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -n 64 --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" --dory2-loops "$loops" --dory2-kv-mode "$kv" -ngl 99
      fi
    done
  done
  run_draft_split loop_draft_cpu_l4_last_loop "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -n 64 --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" --dory2-loops 4 --dory2-kv-mode last_loop -ngl 0
  if [[ $CPU_ONLY -eq 0 ]]; then
    run_draft_split loop_draft_vulkan_l4_last_loop "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -n 64 --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" --dory2-loops 4 --dory2-kv-mode last_loop -ngl 99
  fi
}

compute_parity() {
  local a="$1"
  local b="$2"
  if [[ "${STEP_STATUS[$a]:-missing}" == "ok" && "${STEP_STATUS[$b]:-missing}" == "ok" && "${STEP_RC[$a]:-}" == "0" && "${STEP_RC[$b]:-}" == "0" && -n "${STEP_SHA[$a]:-}" && -n "${STEP_SHA[$b]:-}" && "${STEP_SHA[$a]}" == "${STEP_SHA[$b]}" ]]; then
    printf 'true'
  else
    printf 'false'
  fi
}

set_parity() {
  PARITY_NAMES+=("$1")
  PARITY["$1"]="$2"
}

record_parities() {
  local loops kv value
  if [[ $CPU_ONLY -eq 0 ]]; then
    set_parity edge_cpu_vulkan_parity "$(compute_parity completion_cpu completion_vulkan)"
  else
    set_parity edge_cpu_vulkan_parity "null"
  fi
  if [[ "$PROFILE" == "dory2" ]]; then
    for loops in 1 2 3 4; do
      for kv in last_loop per_loop; do
        if [[ $CPU_ONLY -eq 0 ]]; then
          value="$(compute_parity "completion_cpu_l${loops}_${kv}" "completion_vulkan_l${loops}_${kv}")"
        else
          value="null"
        fi
        set_parity "dory2_l${loops}_${kv}_parity" "$value"
      done
    done
    set_parity loop_draft_cpu_parity "$(compute_parity loop_draft_cpu_l4_last_loop completion_cpu_l4_last_loop)"
    if [[ $CPU_ONLY -eq 0 ]]; then
      set_parity loop_draft_vulkan_parity "$(compute_parity loop_draft_vulkan_l4_last_loop completion_vulkan_l4_last_loop)"
    else
      set_parity loop_draft_vulkan_parity "null"
    fi
  fi
}

sanitize_field() {
  printf '%s' "$1" | tr '\n\r\t' '   '
}

json_escape() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  s="${s//$'\t'/\\t}"
  s="${s//$'\r'/\\r}"
  s="${s//$'\n'/\\n}"
  printf '%s' "$s"
}

write_json_python() {
  local data_path="$1"
  local out_path="$2"
  python3 - "$data_path" "$out_path" <<'PY'
import json
import sys

data_path, out_path = sys.argv[1], sys.argv[2]
doc = {
    "schema_version": "1.0",
    "profile": "",
    "timestamp_utc": "",
    "model": "",
    "bin_dir": "",
    "threads": 0,
    "cpu_only": False,
    "device": {
        "hardware": "",
        "soc_model": "",
        "cpuinfo_hardware": "",
        "cpu_parts": [],
        "fphp_or_asimdhp": False,
        "asimddp": False,
        "i8mm": False,
        "sve": False,
        "sve2": False,
        "mem_total": "",
        "mem_available": "",
    },
    "cpu_backend_variants": [],
    "steps": {},
    "parity": {},
}
bool_device_keys = {"fphp_or_asimdhp", "asimddp", "i8mm", "sve", "sve2"}

with open(data_path, "r", encoding="utf-8") as handle:
    for raw in handle:
        line = raw.rstrip("\n")
        if not line:
            continue
        parts = line.split("\t")
        kind = parts[0]
        if kind == "F":
            key, value = parts[1], parts[2]
            if key == "threads":
                doc[key] = int(value)
            elif key == "cpu_only":
                doc[key] = value == "true"
            else:
                doc[key] = value
        elif kind == "D":
            key, value = parts[1], parts[2]
            if key in bool_device_keys:
                doc["device"][key] = value == "true"
            else:
                doc["device"][key] = value
        elif kind == "C":
            doc["device"]["cpu_parts"].append(parts[1])
        elif kind == "L":
            doc["cpu_backend_variants"].append(parts[1])
        elif kind == "S":
            step, status, rc_text, sha_text = parts[1], parts[2], parts[3], parts[4]
            doc["steps"][step] = {
                "exit_code": int(rc_text) if rc_text != "" else None,
                "status": status,
                "stdout_sha256": sha_text if sha_text != "" else None,
            }
        elif kind == "P":
            name, value = parts[1], parts[2]
            if value == "true":
                parsed = True
            elif value == "false":
                parsed = False
            else:
                parsed = None
            doc["parity"][name] = parsed

overall_ok = True
for step in doc["steps"].values():
    if step["status"] == "missing" or step["exit_code"] != 0:
        overall_ok = False
for value in doc["parity"].values():
    if value is not None and value is not True:
        overall_ok = False
doc["overall_ok"] = overall_ok

with open(out_path, "w", encoding="utf-8") as handle:
    json.dump(doc, handle, indent=2)
    handle.write("\n")
PY
}

write_json_fallback() {
  local out="$1"
  local overall="true"
  local step p part value
  local first_part first_step first_parity
  local rc_json sha_json
  for step in "${STEP_NAMES[@]}"; do
    if [[ "${STEP_STATUS[$step]}" == "missing" || "${STEP_RC[$step]}" != "0" ]]; then
      overall="false"
    fi
  done
  for p in "${PARITY_NAMES[@]}"; do
    value="${PARITY[$p]}"
    if [[ "$value" != "null" && "$value" != "true" ]]; then
      overall="false"
    fi
  done
  {
    printf '{\n'
    printf '  "schema_version": "%s",\n' "$(json_escape "$SCHEMA_VERSION")"
    printf '  "profile": "%s",\n' "$(json_escape "$PROFILE")"
    printf '  "timestamp_utc": "%s",\n' "$(json_escape "$TIMESTAMP")"
    printf '  "model": "%s",\n' "$(json_escape "$MODEL")"
    printf '  "bin_dir": "%s",\n' "$(json_escape "$BIN_DIR")"
    printf '  "threads": %s,\n' "$THREADS"
    printf '  "cpu_only": %s,\n' "$(bool_str "$CPU_ONLY")"
    printf '  "device": {\n'
    printf '    "hardware": "%s",\n' "$(json_escape "$HARDWARE")"
    printf '    "soc_model": "%s",\n' "$(json_escape "$SOC_MODEL")"
    printf '    "cpuinfo_hardware": "%s",\n' "$(json_escape "$CPUINFO_HARDWARE")"
    printf '    "cpu_parts": ['
    if (( ${#CPU_PARTS[@]} > 0 )); then
      printf '\n'
      first_part=1
      for part in "${CPU_PARTS[@]}"; do
        if [[ $first_part -eq 0 ]]; then
          printf ',\n'
        fi
        first_part=0
        printf '      "%s"' "$(json_escape "$part")"
      done
      printf '\n    '
    fi
    printf '],\n'
    printf '    "fphp_or_asimdhp": %s,\n' "$CPUINFO_FPHP_OR_ASIMDHP"
    printf '    "asimddp": %s,\n' "$CPUINFO_ASIMDDP"
    printf '    "i8mm": %s,\n' "$CPUINFO_I8MM"
    printf '    "sve": %s,\n' "$CPUINFO_SVE"
    printf '    "sve2": %s,\n' "$CPUINFO_SVE2"
    printf '    "mem_total": "%s",\n' "$(json_escape "$MEM_TOTAL")"
    printf '    "mem_available": "%s"\n' "$(json_escape "$MEM_AVAILABLE")"
    printf '  },\n'
    printf '  "cpu_backend_variants": ['
    if (( ${#CPU_BACKEND_VARIANTS[@]} > 0 )); then
      printf '\n'
      first_part=1
      for part in "${CPU_BACKEND_VARIANTS[@]}"; do
        if [[ $first_part -eq 0 ]]; then
          printf ',\n'
        fi
        first_part=0
        printf '    "%s"' "$(json_escape "$part")"
      done
      printf '\n  '
    fi
    printf '],\n'
    printf '  "steps": {'
    if (( ${#STEP_NAMES[@]} > 0 )); then
      printf '\n'
      first_step=1
      for step in "${STEP_NAMES[@]}"; do
        if [[ $first_step -eq 0 ]]; then
          printf ',\n'
        fi
        first_step=0
        rc_json="null"
        if [[ -n "${STEP_RC[$step]}" ]]; then
          rc_json="${STEP_RC[$step]}"
        fi
        sha_json="null"
        if [[ -n "${STEP_SHA[$step]}" ]]; then
          sha_json="\"$(json_escape "${STEP_SHA[$step]}")\""
        fi
        printf '    "%s": {\n      "exit_code": %s,\n      "status": "%s",\n      "stdout_sha256": %s\n    }' "$(json_escape "$step")" "$rc_json" "$(json_escape "${STEP_STATUS[$step]}")" "$sha_json"
      done
      printf '\n  '
    fi
    printf '},\n'
    printf '  "parity": {'
    if (( ${#PARITY_NAMES[@]} > 0 )); then
      printf '\n'
      first_parity=1
      for p in "${PARITY_NAMES[@]}"; do
        if [[ $first_parity -eq 0 ]]; then
          printf ',\n'
        fi
        first_parity=0
        printf '    "%s": %s' "$(json_escape "$p")" "${PARITY[$p]}"
      done
      printf '\n  '
    fi
    printf '},\n'
    printf '  "overall_ok": %s\n' "$overall"
    printf '}\n'
  } > "$out"
}

print_summary() {
  local total=${#STEP_NAMES[@]}
  local ok_count=0
  local failed_count=0
  local missing_count=0
  local step p
  for step in "${STEP_NAMES[@]}"; do
    case "${STEP_STATUS[$step]}" in
      ok) ok_count=$((ok_count + 1)) ;;
      failed) failed_count=$((failed_count + 1)) ;;
      missing) missing_count=$((missing_count + 1)) ;;
    esac
  done
  printf '## SandRunes Android verification\n\n'
  printf -- '- Profile: `%s`\n' "$PROFILE"
  printf -- '- Model: `%s`\n' "$MODEL"
  printf -- '- Threads: `%s`\n' "$THREADS"
  printf -- '- CPU only: `%s`\n' "$(bool_str "$CPU_ONLY")"
  printf -- '- Overall OK: `%s`\n' "$OVERALL_OK"
  printf -- '- Receipt: `%s`\n' "$OUT"
  printf -- '- Steps: %d total, %d ok, %d failed, %d missing\n' "$total" "$ok_count" "$failed_count" "$missing_count"
  if (( failed_count + missing_count > 0 )); then
    printf -- '- Problem steps:'
    for step in "${STEP_NAMES[@]}"; do
      if [[ "${STEP_STATUS[$step]}" != "ok" ]]; then
        printf ' `%s`(%s)' "$step" "${STEP_STATUS[$step]}"
      fi
    done
    printf '\n'
  fi
  printf -- '- Parity:\n'
  for p in "${PARITY_NAMES[@]}"; do
    printf '  - `%s`: %s\n' "$p" "${PARITY[$p]}"
  done
}

TIMESTAMP="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
capture_device
execute_edge
if [[ "$PROFILE" == "dory2" ]]; then
  execute_dory2
fi
record_parities

DATA_FILE="$TMP_RUN/records.tsv"
: > "$DATA_FILE"
append_f() {
  local key="$1"
  local value
  value="$(sanitize_field "$2")"
  printf 'F\t%s\t%s\n' "$key" "$value" >> "$DATA_FILE"
}
append_d() {
  local key="$1"
  local value
  value="$(sanitize_field "$2")"
  printf 'D\t%s\t%s\n' "$key" "$value" >> "$DATA_FILE"
}

append_f schema_version "$SCHEMA_VERSION"
append_f profile "$PROFILE"
append_f timestamp_utc "$TIMESTAMP"
append_f model "$MODEL"
append_f bin_dir "$BIN_DIR"
append_f threads "$THREADS"
append_f cpu_only "$(bool_str "$CPU_ONLY")"
append_d hardware "$HARDWARE"
append_d soc_model "$SOC_MODEL"
append_d cpuinfo_hardware "$CPUINFO_HARDWARE"
append_d fphp_or_asimdhp "$CPUINFO_FPHP_OR_ASIMDHP"
append_d asimddp "$CPUINFO_ASIMDDP"
append_d i8mm "$CPUINFO_I8MM"
append_d sve "$CPUINFO_SVE"
append_d sve2 "$CPUINFO_SVE2"
append_d mem_total "$MEM_TOTAL"
append_d mem_available "$MEM_AVAILABLE"
if (( ${#CPU_PARTS[@]} > 0 )); then
  for part in "${CPU_PARTS[@]}"; do
    printf 'C\t%s\n' "$(sanitize_field "$part")" >> "$DATA_FILE"
  done
fi
if (( ${#CPU_BACKEND_VARIANTS[@]} > 0 )); then
  for part in "${CPU_BACKEND_VARIANTS[@]}"; do
    printf 'L\t%s\n' "$(sanitize_field "$part")" >> "$DATA_FILE"
  done
fi
for step in "${STEP_NAMES[@]}"; do
  printf 'S\t%s\t%s\t%s\t%s\n' "$step" "${STEP_STATUS[$step]}" "${STEP_RC[$step]}" "${STEP_SHA[$step]}" >> "$DATA_FILE"
done
for p in "${PARITY_NAMES[@]}"; do
  printf 'P\t%s\t%s\n' "$p" "${PARITY[$p]}" >> "$DATA_FILE"
done

RECEIPT_TMP="$TMP_RUN/receipt.json"
if command -v python3 >/dev/null 2>&1; then
  if ! write_json_python "$DATA_FILE" "$RECEIPT_TMP"; then
    write_json_fallback "$RECEIPT_TMP"
  fi
else
  write_json_fallback "$RECEIPT_TMP"
fi

mkdir -p "$(dirname "$OUT")"
mv "$RECEIPT_TMP" "$OUT"

OVERALL_OK="true"
for step in "${STEP_NAMES[@]}"; do
  if [[ "${STEP_STATUS[$step]}" == "missing" || "${STEP_RC[$step]}" != "0" ]]; then
    OVERALL_OK="false"
  fi
done
for p in "${PARITY_NAMES[@]}"; do
  if [[ "${PARITY[$p]}" != "null" && "${PARITY[$p]}" != "true" ]]; then
    OVERALL_OK="false"
  fi
done

print_summary
if [[ "$OVERALL_OK" == "true" ]]; then
  exit 0
fi
exit 1
