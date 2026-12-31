#!/usr/bin/env bash
set -euo pipefail

SCHEMA_VERSION="1.1"
PROMPT="Explain why 17 + 25 equals 42 in one short sentence."

usage() {
  cat <<'EOF'
Usage: sandrune-android-verify.sh [options]

Options:
  --profile <edge|dory2>  Verification profile (default: edge)
  --model <gguf>          Model path (required unless --dry-run)
  --bin-dir <dir>         Binary directory (default: script directory, or <script>/bin)
  --out <json>            Receipt path (default: ./sandrune_android_verify_receipt.json)
  --cpu-only              Skip Vulkan steps and leave Vulkan checks null
  --threads <N>           Thread count (default: 4)
  --n-predict <N>         Tokens to generate per completion/draft step (default: 24)
  --bench-reps <N>        llama-bench repetition count (default: 2)
  --dry-run               Print planned commands without running or writing
  -h, --help              Show this help

Exit codes:
  0  All executed steps passed and all active loop_draft gates passed (or --dry-run/--help)
  1  Receipt written, but one or more steps failed/missing or an active loop_draft gate failed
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
BIN_DIR_SET=0
OUT="./sandrune_android_verify_receipt.json"
CPU_ONLY=0
THREADS="4"
N_PREDICT="24"
BENCH_REPS="2"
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
      BIN_DIR_SET=1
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
    --n-predict)
      [[ $# -ge 2 ]] || die "missing value for --n-predict"
      N_PREDICT="$2"
      check_value "--n-predict" "$N_PREDICT"
      shift 2
      ;;
    --bench-reps)
      [[ $# -ge 2 ]] || die "missing value for --bench-reps"
      BENCH_REPS="$2"
      check_value "--bench-reps" "$BENCH_REPS"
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
if [[ ! "$N_PREDICT" =~ ^[1-9][0-9]*$ ]]; then
  die "invalid --n-predict value: $N_PREDICT"
fi
if [[ ! "$BENCH_REPS" =~ ^[1-9][0-9]*$ ]]; then
  die "invalid --bench-reps value: $BENCH_REPS"
fi
if [[ $MODEL_SET -eq 0 ]]; then
  if [[ $DRY_RUN -eq 1 ]]; then
    MODEL="placeholder.gguf"
  else
    die "missing required --model"
  fi
fi

if [[ $BIN_DIR_SET -eq 0 && ! -e "$SCRIPT_DIR/llama-completion" && -e "$SCRIPT_DIR/bin/llama-completion" ]]; then
  BIN_DIR="$SCRIPT_DIR/bin"
fi

LIB_CANDIDATES=("$BIN_DIR" "$BIN_DIR/../lib/arm64-v8a" "$SCRIPT_DIR/lib/arm64-v8a")
LIB_DIRS=()
for d in "${LIB_CANDIDATES[@]}"; do
  if [[ -d "$d" ]]; then
    resolved="$(cd "$d" && pwd)"
    seen=0
    for existing in "${LIB_DIRS[@]}"; do
      if [[ "$existing" == "$resolved" ]]; then
        seen=1
        break
      fi
    done
    if [[ $seen -eq 0 ]]; then
      LIB_DIRS+=("$resolved")
    fi
  fi
done

PREPEND_LD=""
for d in "${LIB_DIRS[@]}"; do
  if [[ -n "$PREPEND_LD" ]]; then
    PREPEND_LD+=":$d"
  else
    PREPEND_LD="$d"
  fi
done
if [[ -n "$PREPEND_LD" ]]; then
  if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="$PREPEND_LD:$LD_LIBRARY_PATH"
  else
    export LD_LIBRARY_PATH="$PREPEND_LD"
  fi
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
  dry_cmd "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -c 2048 -n "$N_PREDICT" --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" -fit off -ngl 0
  if [[ $CPU_ONLY -eq 0 ]]; then
    dry_cmd "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -c 2048 -n "$N_PREDICT" --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" -fit off -ngl 99
  fi
  dry_cmd "$BIN_DIR/llama-bench" -m "$MODEL" -p 128 -n 32 -r "$BENCH_REPS" -t "$THREADS" -ctk q8_0 -ctv q8_0 -o json -ngl 0
  if [[ $CPU_ONLY -eq 0 ]]; then
    dry_cmd "$BIN_DIR/llama-bench" -m "$MODEL" -p 128 -n 32 -r "$BENCH_REPS" -t "$THREADS" -ctk q8_0 -ctv q8_0 -o json -ngl 99
  fi
}

dry_dory2_commands() {
  local loops kv
  dry_cmd "$BIN_DIR/test-dory2-cond-hoist"
  if [[ $CPU_ONLY -eq 1 ]]; then
    dry_cmd env "GGML_VK_VISIBLE_DEVICES=" "$BIN_DIR/test-dory2-loop-draft"
  else
    dry_cmd "$BIN_DIR/test-dory2-loop-draft"
  fi
  for loops in 1 2 3 4; do
    for kv in last_loop per_loop; do
      dry_cmd "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -c 2048 -n "$N_PREDICT" --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" -fit off --dory2-loops "$loops" --dory2-kv-mode "$kv" -ngl 0
      if [[ $CPU_ONLY -eq 0 ]]; then
        dry_cmd "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -c 2048 -n "$N_PREDICT" --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" -fit off --dory2-loops "$loops" --dory2-kv-mode "$kv" -ngl 99
      fi
    done
  done
  for kv in per_loop last_loop; do
    dry_cmd env SANDRUNE_LOOP_DRAFT=1 SANDRUNE_LOOP_DRAFT_K=1 "$BIN_DIR/llama-speculative-simple" -m "$MODEL" -p "$PROMPT" -c 2048 -n "$N_PREDICT" --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" -fit off --dory2-loops 4 --dory2-kv-mode "$kv" --spec-type loop_draft --spec-draft-n-max 3 -ngl 0
    if [[ $CPU_ONLY -eq 0 ]]; then
      dry_cmd env SANDRUNE_LOOP_DRAFT=1 SANDRUNE_LOOP_DRAFT_K=1 "$BIN_DIR/llama-speculative-simple" -m "$MODEL" -p "$PROMPT" -c 2048 -n "$N_PREDICT" --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" -fit off --dory2-loops 4 --dory2-kv-mode "$kv" --spec-type loop_draft --spec-draft-n-max 3 -ngl 99
    fi
  done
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

RUNTIME_CPU_SYSTEM_INFO=""
RUNTIME_VK_PROBE_SUMMARY=""
RUNTIME_BENCH_CPU_SUMMARY=""
RUNTIME_BENCH_VULKAN_SUMMARY=""

STEP_NAMES=()
declare -A STEP_STATUS=()
declare -A STEP_RC=()
declare -A STEP_SHA=()
LOOP_DRAFT_STEPS=()
declare -A LD_DRAFTED=()
declare -A LD_ACCEPT=()
declare -A LD_ACCEPT_PCT=()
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

sanitize_field() {
  printf '%s' "$1" | tr '\n\r\t' '   ' | tr -d '\000-\010\013\014\016-\037\177'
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

capture_device() {
  local line base lib d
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
  local found_libs=()
  for d in "${LIB_DIRS[@]}"; do
    shopt -s nullglob
    local libs=("$d"/libggml-cpu-*.so)
    shopt -u nullglob
    if (( ${#libs[@]} > 0 )); then
      for lib in "${libs[@]}"; do
        found_libs+=("${lib##*/}")
      done
    fi
  done
  if (( ${#found_libs[@]} > 0 )); then
    while IFS= read -r base; do
      if [[ -n "$base" ]]; then
        CPU_BACKEND_VARIANTS+=("$base")
      fi
    done < <(for base in "${found_libs[@]}"; do printf '%s\n' "$base"; done | LC_ALL=C sort -u)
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
  local out_file="$TMP_RUN/${step}.out"
  local sha
  sha="$(sha256_file "$out_file")"
  STEP_RC["$step"]="$rc"
  STEP_SHA["$step"]="$sha"
  if [[ "$rc" -ne 0 ]]; then
    STEP_STATUS["$step"]="failed"
  elif [[ "$step" =~ ^(completion_|loop_draft_) && ! -s "$out_file" ]]; then
    STEP_STATUS["$step"]="failed"
  else
    STEP_STATUS["$step"]="ok"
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
  "$@" </dev/null >"$file" 2>&1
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

run_capture_env() {
  local step="$1"
  local env_kv="$2"
  local bin="$3"
  shift 3
  if [[ ! -e "$bin" ]]; then
    record_missing "$step"
    return 0
  fi
  local rc=0
  local file="$TMP_RUN/${step}.combined"
  set +e
  env "$env_kv" "$bin" "$@" </dev/null >"$file" 2>&1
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
  "$@" </dev/null >"$TMP_RUN/${step}.out" 2>"$TMP_RUN/${step}.err"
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
  env SANDRUNE_LOOP_DRAFT=1 SANDRUNE_LOOP_DRAFT_K=1 "$bin" "$@" </dev/null >"$TMP_RUN/${step}.out" 2>"$TMP_RUN/${step}.err"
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
  run_capture_split completion_cpu "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -c 2048 -n "$N_PREDICT" --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" -fit off -ngl 0
  if [[ $CPU_ONLY -eq 0 ]]; then
    run_capture_split completion_vulkan "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -c 2048 -n "$N_PREDICT" --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" -fit off -ngl 99
  fi
  run_capture_split bench_cpu "$BIN_DIR/llama-bench" -m "$MODEL" -p 128 -n 32 -r "$BENCH_REPS" -t "$THREADS" -ctk q8_0 -ctv q8_0 -o json -ngl 0
  if [[ $CPU_ONLY -eq 0 ]]; then
    run_capture_split bench_vulkan "$BIN_DIR/llama-bench" -m "$MODEL" -p 128 -n 32 -r "$BENCH_REPS" -t "$THREADS" -ctk q8_0 -ctv q8_0 -o json -ngl 99
  fi
}

execute_dory2() {
  local loops kv step
  run_capture dory2_cond_hoist "$BIN_DIR/test-dory2-cond-hoist"
  if [[ $CPU_ONLY -eq 1 ]]; then
    run_capture_env dory2_loop_draft_unit "GGML_VK_VISIBLE_DEVICES=" "$BIN_DIR/test-dory2-loop-draft"
  else
    run_capture dory2_loop_draft_unit "$BIN_DIR/test-dory2-loop-draft"
  fi
  for loops in 1 2 3 4; do
    for kv in last_loop per_loop; do
      step="completion_cpu_l${loops}_${kv}"
      run_capture_split "$step" "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -c 2048 -n "$N_PREDICT" --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" -fit off --dory2-loops "$loops" --dory2-kv-mode "$kv" -ngl 0
      if [[ $CPU_ONLY -eq 0 ]]; then
        step="completion_vulkan_l${loops}_${kv}"
        run_capture_split "$step" "$BIN_DIR/llama-completion" -m "$MODEL" -no-cnv -p "$PROMPT" -c 2048 -n "$N_PREDICT" --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" -fit off --dory2-loops "$loops" --dory2-kv-mode "$kv" -ngl 99
      fi
    done
  done
  for kv in per_loop last_loop; do
    step="loop_draft_cpu_l4_${kv}"
    run_draft_split "$step" "$BIN_DIR/llama-speculative-simple" -m "$MODEL" -p "$PROMPT" -c 2048 -n "$N_PREDICT" --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" -fit off --dory2-loops 4 --dory2-kv-mode "$kv" --spec-type loop_draft --spec-draft-n-max 3 -ngl 0
    LOOP_DRAFT_STEPS+=("$step")
    if [[ $CPU_ONLY -eq 0 ]]; then
      step="loop_draft_vulkan_l4_${kv}"
      run_draft_split "$step" "$BIN_DIR/llama-speculative-simple" -m "$MODEL" -p "$PROMPT" -c 2048 -n "$N_PREDICT" --temp 0 --seed 1234 -ctk q8_0 -ctv q8_0 -t "$THREADS" -fit off --dory2-loops 4 --dory2-kv-mode "$kv" --spec-type loop_draft --spec-draft-n-max 3 -ngl 99
      LOOP_DRAFT_STEPS+=("$step")
    fi
  done
}

parse_bench_summary() {
  local out_file="$1"
  if [[ ! -s "$out_file" ]]; then
    return 0
  fi
  if command -v python3 >/dev/null 2>&1; then
    python3 - "$out_file" <<'PY' 2>/dev/null || true
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8", errors="replace") as handle:
    raw = handle.read().strip()
start = raw.find("[")
end = raw.rfind("]")
if start < 0 or end <= start:
    raise SystemExit(0)
rows = json.loads(raw[start : end + 1])
if not isinstance(rows, list):
    raise SystemExit(0)
parts = []
for row in rows:
    if not isinstance(row, dict):
        continue
    avg = row.get("avg_ts")
    if not isinstance(avg, (int, float)):
        continue
    n_prompt = row.get("n_prompt") or 0
    n_gen = row.get("n_gen") or 0
    if isinstance(n_prompt, (int, float)) and n_prompt > 0 and (not n_gen):
        parts.append(f"pp{int(n_prompt)}={avg:.2f} t/s")
    elif isinstance(n_gen, (int, float)) and n_gen > 0 and (not n_prompt):
        parts.append(f"tg{int(n_gen)}={avg:.2f} t/s")
if parts:
    print(", ".join(parts))
PY
  fi
}

capture_runtime_telemetry() {
  local step err_file line drafted accept pct
  if [[ -r "$TMP_RUN/completion_cpu.err" ]]; then
    line="$(grep -m 1 'system_info:' "$TMP_RUN/completion_cpu.err" 2>/dev/null || true)"
    if [[ -n "$line" ]]; then
      line="${line#*system_info:}"
      line="system_info:${line}"
      RUNTIME_CPU_SYSTEM_INFO="$(sanitize_field "$line" | cut -c1-240)"
    fi
  fi
  if [[ -r "$TMP_RUN/vk_roof_probe.combined" ]]; then
    line="$(grep -Em 1 '(GB/s|Device|Vulkan|GPU)' "$TMP_RUN/vk_roof_probe.combined" 2>/dev/null || true)"
    if [[ -z "$line" ]]; then
      line="$(grep -m 1 '[^[:space:]]' "$TMP_RUN/vk_roof_probe.combined" 2>/dev/null || true)"
    fi
    if [[ -n "$line" ]]; then
      RUNTIME_VK_PROBE_SUMMARY="$(sanitize_field "$line" | cut -c1-200)"
    fi
  fi
  if [[ -r "$TMP_RUN/bench_cpu.out" ]]; then
    RUNTIME_BENCH_CPU_SUMMARY="$(sanitize_field "$(parse_bench_summary "$TMP_RUN/bench_cpu.out")" | cut -c1-160)"
  fi
  if [[ -r "$TMP_RUN/bench_vulkan.out" ]]; then
    RUNTIME_BENCH_VULKAN_SUMMARY="$(sanitize_field "$(parse_bench_summary "$TMP_RUN/bench_vulkan.out")" | cut -c1-160)"
  fi
  if (( ${#LOOP_DRAFT_STEPS[@]} > 0 )); then
    for step in "${LOOP_DRAFT_STEPS[@]}"; do
      drafted=""
      accept=""
      pct=""
      err_file="$TMP_RUN/${step}.err"
      if [[ -r "$err_file" ]]; then
        drafted="$(sed -n 's/.*n_drafted[[:space:]]*=[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$err_file" 2>/dev/null | tail -n 1 || true)"
        accept="$(sed -n 's/.*n_accept[[:space:]]*=[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$err_file" 2>/dev/null | tail -n 1 || true)"
        pct="$(sed -n 's/.*accept[[:space:]]*=[[:space:]]*\([0-9.][0-9.]*%\).*/\1/p' "$err_file" 2>/dev/null | tail -n 1 || true)"
      fi
      LD_DRAFTED["$step"]="$drafted"
      LD_ACCEPT["$step"]="$accept"
      LD_ACCEPT_PCT["$step"]="$pct"
    done
  fi
}

compute_sha_match() {
  local a="$1"
  local b="$2"
  if [[ "${STEP_STATUS[$a]:-missing}" == "ok" && "${STEP_STATUS[$b]:-missing}" == "ok" && "${STEP_RC[$a]:-}" == "0" && "${STEP_RC[$b]:-}" == "0" && -n "${STEP_SHA[$a]:-}" && -n "${STEP_SHA[$b]:-}" && "${STEP_SHA[$a]}" == "${STEP_SHA[$b]}" ]]; then
    printf 'true'
  else
    printf 'false'
  fi
}

compute_loop_draft_active() {
  local step="$1"
  local drafted="${LD_DRAFTED[$step]:-}"
  if [[ "${STEP_STATUS[$step]:-missing}" == "ok" && "${STEP_RC[$step]:-}" == "0" && "$drafted" =~ ^[0-9]+$ && "$drafted" -gt 0 ]]; then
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
    set_parity edge_cpu_vulkan_sha_match "$(compute_sha_match completion_cpu completion_vulkan)"
  else
    set_parity edge_cpu_vulkan_sha_match "null"
  fi
  if [[ "$PROFILE" == "dory2" ]]; then
    for loops in 1 2 3 4; do
      for kv in last_loop per_loop; do
        if [[ $CPU_ONLY -eq 0 ]]; then
          value="$(compute_sha_match "completion_cpu_l${loops}_${kv}" "completion_vulkan_l${loops}_${kv}")"
        else
          value="null"
        fi
        set_parity "dory2_l${loops}_${kv}_sha_match" "$value"
      done
    done
    set_parity loop_draft_cpu_per_loop_active "$(compute_loop_draft_active loop_draft_cpu_l4_per_loop)"
    set_parity loop_draft_cpu_last_loop_active "$(compute_loop_draft_active loop_draft_cpu_l4_last_loop)"
    if [[ $CPU_ONLY -eq 0 ]]; then
      set_parity loop_draft_vulkan_per_loop_active "$(compute_loop_draft_active loop_draft_vulkan_l4_per_loop)"
      set_parity loop_draft_vulkan_last_loop_active "$(compute_loop_draft_active loop_draft_vulkan_l4_last_loop)"
    else
      set_parity loop_draft_vulkan_per_loop_active "null"
      set_parity loop_draft_vulkan_last_loop_active "null"
    fi
  fi
}

write_json_python() {
  local data_path="$1"
  local out_path="$2"
  python3 - "$data_path" "$out_path" <<'PY'
import json
import sys

data_path, out_path = sys.argv[1], sys.argv[2]
doc = {
    "schema_version": "1.1",
    "profile": "",
    "timestamp_utc": "",
    "model": "",
    "bin_dir": "",
    "threads": 0,
    "n_predict": 0,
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
    "runtime": {
        "cpu_system_info": "",
        "vk_probe_summary": "",
        "bench_cpu_summary": "",
        "bench_vulkan_summary": "",
        "loop_draft": {},
    },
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
            if key in ("threads", "n_predict"):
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
        elif kind == "R":
            key, value = parts[1], parts[2]
            doc["runtime"][key] = value
        elif kind == "LD":
            step, drafted, accept, pct = parts[1], parts[2], parts[3], parts[4]
            doc["runtime"]["loop_draft"][step] = {
                "n_drafted": int(drafted) if drafted != "" else None,
                "n_accept": int(accept) if accept != "" else None,
                "accept_pct": pct,
            }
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
    if step["status"] != "ok" or step["exit_code"] != 0:
        overall_ok = False
for name, value in doc["parity"].items():
    if name.endswith("_active") and value is not None and value is not True:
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
  local first_part first_step first_parity first_ld
  local rc_json sha_json d_json a_json
  for step in "${STEP_NAMES[@]}"; do
    if [[ "${STEP_STATUS[$step]}" != "ok" || "${STEP_RC[$step]}" != "0" ]]; then
      overall="false"
    fi
  done
  for p in "${PARITY_NAMES[@]}"; do
    value="${PARITY[$p]}"
    if [[ "$p" == *_active && "$value" != "null" && "$value" != "true" ]]; then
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
    printf '  "n_predict": %s,\n' "$N_PREDICT"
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
    printf '  "runtime": {\n'
    printf '    "cpu_system_info": "%s",\n' "$(json_escape "$RUNTIME_CPU_SYSTEM_INFO")"
    printf '    "vk_probe_summary": "%s",\n' "$(json_escape "$RUNTIME_VK_PROBE_SUMMARY")"
    printf '    "bench_cpu_summary": "%s",\n' "$(json_escape "$RUNTIME_BENCH_CPU_SUMMARY")"
    printf '    "bench_vulkan_summary": "%s",\n' "$(json_escape "$RUNTIME_BENCH_VULKAN_SUMMARY")"
    printf '    "loop_draft": {'
    if (( ${#LOOP_DRAFT_STEPS[@]} > 0 )); then
      printf '\n'
      first_ld=1
      for step in "${LOOP_DRAFT_STEPS[@]}"; do
        if [[ $first_ld -eq 0 ]]; then
          printf ',\n'
        fi
        first_ld=0
        d_json="null"
        if [[ -n "${LD_DRAFTED[$step]:-}" ]]; then
          d_json="${LD_DRAFTED[$step]}"
        fi
        a_json="null"
        if [[ -n "${LD_ACCEPT[$step]:-}" ]]; then
          a_json="${LD_ACCEPT[$step]}"
        fi
        printf '      "%s": {\n        "n_drafted": %s,\n        "n_accept": %s,\n        "accept_pct": "%s"\n      }' "$(json_escape "$step")" "$d_json" "$a_json" "$(json_escape "${LD_ACCEPT_PCT[$step]:-}")"
      done
      printf '\n    '
    fi
    printf '}\n'
    printf '  },\n'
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
  printf -- '- Threads: `%s` (`n_predict=%s`, `bench_reps=%s`)\n' "$THREADS" "$N_PREDICT" "$BENCH_REPS"
  printf -- '- CPU only: `%s`\n' "$(bool_str "$CPU_ONLY")"
  printf -- '- Overall OK: `%s`\n' "$OVERALL_OK"
  printf -- '- Receipt: `%s`\n' "$OUT"
  printf -- '- Steps: %d total, %d ok, %d failed, %d missing\n' "$total" "$ok_count" "$failed_count" "$missing_count"
  if [[ -n "$RUNTIME_CPU_SYSTEM_INFO" ]]; then
    printf -- '- CPU system_info: `%s`\n' "$RUNTIME_CPU_SYSTEM_INFO"
  fi
  if [[ -n "$RUNTIME_VK_PROBE_SUMMARY" ]]; then
    printf -- '- vk_roof_probe: `%s`\n' "$RUNTIME_VK_PROBE_SUMMARY"
  fi
  if [[ -n "$RUNTIME_BENCH_CPU_SUMMARY" ]]; then
    printf -- '- llama-bench CPU: `%s`\n' "$RUNTIME_BENCH_CPU_SUMMARY"
  fi
  if [[ -n "$RUNTIME_BENCH_VULKAN_SUMMARY" ]]; then
    printf -- '- llama-bench Vulkan: `%s`\n' "$RUNTIME_BENCH_VULKAN_SUMMARY"
  fi
  if (( ${#LOOP_DRAFT_STEPS[@]} > 0 )); then
    printf -- '- loop_draft stats:\n'
    for step in "${LOOP_DRAFT_STEPS[@]}"; do
      printf '  - `%s`: n_drafted=%s, n_accept=%s, accept=%s\n' "$step" "${LD_DRAFTED[$step]:-null}" "${LD_ACCEPT[$step]:-null}" "${LD_ACCEPT_PCT[$step]:-n/a}"
    done
  fi
  if (( failed_count + missing_count > 0 )); then
    printf -- '- Problem steps:'
    for step in "${STEP_NAMES[@]}"; do
      if [[ "${STEP_STATUS[$step]}" != "ok" ]]; then
        printf ' `%s`(%s)' "$step" "${STEP_STATUS[$step]}"
      fi
    done
    printf '\n'
  fi
  printf -- '- Parity and checks:\n'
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
capture_runtime_telemetry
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
append_r() {
  local key="$1"
  local value
  value="$(sanitize_field "$2")"
  printf 'R\t%s\t%s\n' "$key" "$value" >> "$DATA_FILE"
}

append_f schema_version "$SCHEMA_VERSION"
append_f profile "$PROFILE"
append_f timestamp_utc "$TIMESTAMP"
append_f model "$MODEL"
append_f bin_dir "$BIN_DIR"
append_f threads "$THREADS"
append_f n_predict "$N_PREDICT"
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
append_r cpu_system_info "$RUNTIME_CPU_SYSTEM_INFO"
append_r vk_probe_summary "$RUNTIME_VK_PROBE_SUMMARY"
append_r bench_cpu_summary "$RUNTIME_BENCH_CPU_SUMMARY"
append_r bench_vulkan_summary "$RUNTIME_BENCH_VULKAN_SUMMARY"
if (( ${#LOOP_DRAFT_STEPS[@]} > 0 )); then
  for step in "${LOOP_DRAFT_STEPS[@]}"; do
    printf 'LD\t%s\t%s\t%s\t%s\n' "$step" "$(sanitize_field "${LD_DRAFTED[$step]:-}")" "$(sanitize_field "${LD_ACCEPT[$step]:-}")" "$(sanitize_field "${LD_ACCEPT_PCT[$step]:-}")" >> "$DATA_FILE"
  done
fi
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
  if [[ "${STEP_STATUS[$step]}" != "ok" || "${STEP_RC[$step]}" != "0" ]]; then
    OVERALL_OK="false"
  fi
done
for p in "${PARITY_NAMES[@]}"; do
  if [[ "$p" == *_active && "${PARITY[$p]}" != "null" && "${PARITY[$p]}" != "true" ]]; then
    OVERALL_OK="false"
  fi
done

print_summary
if [[ "$OVERALL_OK" == "true" ]]; then
  exit 0
fi
exit 1
