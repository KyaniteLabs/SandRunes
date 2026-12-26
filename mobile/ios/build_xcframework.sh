#!/usr/bin/env bash
set -euo pipefail

# Deterministic Sandrune iOS & iPadOS XCFramework builder.
# Cross-compiles llama.cpp + ggml-metal (embedded Metal shaders) + sandrune_ios.mm
# for OS64 (arm64 iphoneos) and SIMULATORARM64 (arm64 iphonesimulator), then
# packages both static archives and headers into Sandrune.xcframework.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

DRY_RUN=0
DEPLOYMENT_TARGET="16.0"
BUILD_DIR="${SCRIPT_DIR}/build"
OUTPUT_XCFRAMEWORK=""
JOBS=""

usage() {
    cat <<'EOF'
Usage: build_xcframework.sh [OPTIONS]

Options:
  --dry-run                    Print build plan and commands without executing (Linux CI safe)
  --build-dir <dir>            Working build directory (default: mobile/ios/build)
  --output <path>              Output XCFramework path (default: <build-dir>/Sandrune.xcframework)
  --deployment-target <ver>    Minimum iOS/iPadOS deployment target (default: 16.0)
  --jobs <n>                   Parallel build jobs (default: auto)
  --help                       Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --build-dir)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "error: --build-dir requires a non-empty path" >&2
                exit 2
            fi
            BUILD_DIR="$2"
            shift 2
            ;;
        --output)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "error: --output requires a non-empty path" >&2
                exit 2
            fi
            OUTPUT_XCFRAMEWORK="$2"
            shift 2
            ;;
        --deployment-target)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "error: --deployment-target requires a version" >&2
                exit 2
            fi
            DEPLOYMENT_TARGET="$2"
            shift 2
            ;;
        --jobs)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "error: --jobs requires a positive integer" >&2
                exit 2
            fi
            JOBS="$2"
            shift 2
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ ! "${DEPLOYMENT_TARGET}" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
    echo "error: invalid --deployment-target '${DEPLOYMENT_TARGET}'" >&2
    exit 2
fi

DEPLOY_MAJOR="${DEPLOYMENT_TARGET%%.*}"
if (( 10#${DEPLOY_MAJOR} < 16 )); then
    echo "error: --deployment-target must be >= 16.0 (got '${DEPLOYMENT_TARGET}')" >&2
    exit 2
fi

if [[ -z "${OUTPUT_XCFRAMEWORK}" ]]; then
    OUTPUT_XCFRAMEWORK="${BUILD_DIR}/Sandrune.xcframework"
fi

if [[ -z "${JOBS}" ]]; then
    if command -v sysctl >/dev/null 2>&1 && [[ "$(uname -s)" == "Darwin" ]]; then
        JOBS="$(sysctl -n hw.ncpu)"
    elif command -v nproc >/dev/null 2>&1; then
        JOBS="$(nproc)"
    else
        JOBS="4"
    fi
fi

if [[ ! "${JOBS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: --jobs must be a positive integer, got '${JOBS}'" >&2
    exit 2
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
    if [[ "$(uname -s)" != "Darwin" ]]; then
        echo "error: building Sandrune.xcframework requires macOS with Xcode (use --dry-run on Linux)" >&2
        exit 1
    fi
    for req_tool in cmake xcrun xcodebuild lipo nm; do
        if ! command -v "${req_tool}" >/dev/null 2>&1; then
            echo "error: required tool not found in PATH: ${req_tool}" >&2
            exit 1
        fi
    done
fi

run_cmd() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
        return 0
    fi
    "$@"
}

build_slice() {
    local slice_name="$1"
    local sdk_name="$2"
    local target_triple="$3"
    local asm_min_flag="$4"

    local slice_build="${BUILD_DIR}/${slice_name}"
    local sdk_path="${sdk_name}"
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        sdk_path="$(xcrun --sdk "${sdk_name}" --show-sdk-path)"
        if [[ -z "${sdk_path}" || ! -d "${sdk_path}" ]]; then
            echo "error: failed to resolve Xcode SDK path for ${sdk_name}" >&2
            exit 1
        fi
    fi

    echo "=== Building slice ${slice_name} (sdk=${sdk_name}, target=${target_triple}) ==="

    local cmake_args=(
        -S "${REPO_ROOT}"
        -B "${slice_build}"
        "-DCMAKE_PROJECT_INCLUDE=${SCRIPT_DIR}/MetalSchedule.cmake"
        -DCMAKE_SYSTEM_NAME=iOS
        -DCMAKE_SYSTEM_PROCESSOR=arm64
        -DCMAKE_OSX_ARCHITECTURES=arm64
        -DCMAKE_OSX_DEPLOYMENT_TARGET="${DEPLOYMENT_TARGET}"
        -DCMAKE_OSX_SYSROOT="${sdk_path}"
        -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY
        -DCMAKE_BUILD_TYPE=Release
        "-DCMAKE_ASM_FLAGS=${asm_min_flag}"
        -DBUILD_SHARED_LIBS=OFF
        -DGGML_METAL=ON
        -DGGML_VULKAN=OFF
        -DGGML_METAL_EMBED_LIBRARY=ON
        -DGGML_METAL_TARGET_OS=ios
        -DGGML_OPENMP=OFF
        -DGGML_NATIVE=OFF
        -DGGML_ACCELERATE=ON
        -DLLAMA_BUILD_COMMON=OFF
        -DLLAMA_BUILD_TESTS=OFF
        -DLLAMA_BUILD_TOOLS=OFF
        -DLLAMA_BUILD_EXAMPLES=OFF
        -DLLAMA_BUILD_SERVER=OFF
        -DLLAMA_BUILD_APP=OFF
        -DLLAMA_OPENSSL=OFF
        -DLLAMA_SUBPROCESS=OFF
    )

    if [[ "${slice_name}" == "OS64" ]]; then
        cmake_args+=(
            "-DCMAKE_C_FLAGS=-march=armv8.4-a+fp16+dotprod"
            "-DCMAKE_CXX_FLAGS=-march=armv8.4-a+fp16+dotprod"
        )
    fi

    run_cmd cmake "${cmake_args[@]}"
    run_cmd cmake --build "${slice_build}" --config Release --target llama --parallel "${JOBS}"

    local jinja_srcs=(
        "${REPO_ROOT}/common/jinja/lexer.cpp"
        "${REPO_ROOT}/common/jinja/parser.cpp"
        "${REPO_ROOT}/common/jinja/runtime.cpp"
        "${REPO_ROOT}/common/jinja/string.cpp"
        "${REPO_ROOT}/common/jinja/value.cpp"
        "${REPO_ROOT}/common/unicode.cpp"
        "${REPO_ROOT}/common/json.cpp"
    )
    local jinja_objs=()
    local j_idx=0
    for j_src in "${jinja_srcs[@]}"; do
        local j_obj="${slice_build}/sandrune_jinja_${j_idx}_$(basename "${j_src}" .cpp).o"
        jinja_objs+=("${j_obj}")
        run_cmd xcrun --sdk "${sdk_name}" clang++ \
            -std=c++17 \
            -O2 \
            -target "${target_triple}" \
            -isysroot "${sdk_path}" \
            -I"${REPO_ROOT}/common" \
            -I"${REPO_ROOT}/vendor" \
            -I"${REPO_ROOT}/ggml/include" \
            -c "${j_src}" \
            -o "${j_obj}"
        j_idx=$((j_idx + 1))
    done

    local bridge_obj="${slice_build}/sandrune_ios.o"
    run_cmd xcrun --sdk "${sdk_name}" clang++ \
        -x objective-c++ \
        -fobjc-arc \
        -std=c++17 \
        -O2 \
        -DSANDRUNE_IOS_HAS_JINJA=1 \
        -target "${target_triple}" \
        -isysroot "${sdk_path}" \
        -Wall \
        -Wextra \
        -I"${REPO_ROOT}/src" \
        -I"${REPO_ROOT}/include" \
        -I"${REPO_ROOT}/ggml/include" \
        -I"${REPO_ROOT}/common" \
        -I"${REPO_ROOT}/vendor" \
        -I"${REPO_ROOT}/mobile/common" \
        -I"${SCRIPT_DIR}/include" \
        -c "${SCRIPT_DIR}/src/sandrune_ios.mm" \
        -o "${bridge_obj}"

    local merged_lib="${slice_build}/libsandrune.a"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        run_cmd xcrun libtool -static -o "${merged_lib}" \
            "${bridge_obj}" \
            "${jinja_objs[@]}" \
            "${slice_build}/src/libllama.a" \
            "${slice_build}/ggml/src/libggml.a" \
            "${slice_build}/ggml/src/libggml-base.a" \
            "${slice_build}/ggml/src/libggml-cpu.a" \
            "${slice_build}/ggml/src/ggml-metal/libggml-metal.a" \
            "${slice_build}/ggml/src/ggml-blas/libggml-blas.a"
        return 0
    fi

    local static_libs=()
    while IFS= read -r lib_path; do
        [[ -n "${lib_path}" ]] && static_libs+=("${lib_path}")
    done < <(
        find "${slice_build}/src" "${slice_build}/ggml/src" \
            -type f -name 'lib*.a' \
            ! -path '*/CMakeFiles/*' \
            ! -name 'libsandrune.a' \
            | LC_ALL=C sort
    )

    if [[ "${#static_libs[@]}" -eq 0 ]]; then
        echo "error: no static libraries built in ${slice_build}" >&2
        exit 1
    fi

    local has_llama=0
    local has_ggml=0
    local has_ggml_base=0
    local has_ggml_cpu=0
    local has_metal=0
    local has_blas=0
    for lib_path in "${static_libs[@]}"; do
        case "$(basename "${lib_path}")" in
            libllama.a) has_llama=1 ;;
            libggml.a) has_ggml=1 ;;
            libggml-base.a) has_ggml_base=1 ;;
            libggml-cpu.a) has_ggml_cpu=1 ;;
            libggml-metal.a) has_metal=1 ;;
            libggml-blas.a) has_blas=1 ;;
        esac
    done
    if [[ "${has_llama}" -ne 1 || "${has_ggml}" -ne 1 || "${has_ggml_base}" -ne 1 || "${has_ggml_cpu}" -ne 1 || "${has_metal}" -ne 1 ]]; then
        echo "error: missing required static archives in ${slice_build} (llama=${has_llama}, ggml=${has_ggml}, ggml-base=${has_ggml_base}, ggml-cpu=${has_ggml_cpu}, ggml-metal=${has_metal})" >&2
        exit 1
    fi
    echo "Bundling static archives for ${slice_name} (count=${#static_libs[@]}, ggml-blas=${has_blas})"

    rm -f "${merged_lib}"
    xcrun libtool -static -o "${merged_lib}" "${bridge_obj}" "${jinja_objs[@]}" "${static_libs[@]}"
    nm -gU "${merged_lib}" >/dev/null
    ! nm -gU "${merged_lib}" | grep -E ' _main$| _info_compiler$' >/dev/null || {
        echo "error: unexpected CMake compiler-ID or main symbol found in ${merged_lib}" >&2
        exit 1
    }
    lipo -info "${merged_lib}"
}

HEADERS_STAGE_DIR="${BUILD_DIR}/headers"
OS64_LIB="${BUILD_DIR}/OS64/libsandrune.a"
SIM_LIB="${BUILD_DIR}/SIMULATORARM64/libsandrune.a"

build_slice "OS64" "iphoneos" "arm64-apple-ios${DEPLOYMENT_TARGET}" "-miphoneos-version-min=${DEPLOYMENT_TARGET}"
build_slice "SIMULATORARM64" "iphonesimulator" "arm64-apple-ios${DEPLOYMENT_TARGET}-simulator" "-mios-simulator-version-min=${DEPLOYMENT_TARGET}"

echo "=== Staging headers and packaging Sandrune.xcframework ==="
run_cmd rm -rf "${HEADERS_STAGE_DIR}" "${OUTPUT_XCFRAMEWORK}"
run_cmd mkdir -p "${HEADERS_STAGE_DIR}"
run_cmd cp "${SCRIPT_DIR}/include/sandrune_ios.h" "${HEADERS_STAGE_DIR}/sandrune_ios.h"
run_cmd cp "${SCRIPT_DIR}/include/module.modulemap" "${HEADERS_STAGE_DIR}/module.modulemap"

run_cmd xcodebuild -create-xcframework \
    -library "${OS64_LIB}" \
    -headers "${HEADERS_STAGE_DIR}" \
    -library "${SIM_LIB}" \
    -headers "${HEADERS_STAGE_DIR}" \
    -output "${OUTPUT_XCFRAMEWORK}"

if [[ "${DRY_RUN}" -eq 0 ]]; then
    if [[ ! -f "${OUTPUT_XCFRAMEWORK}/Info.plist" ]]; then
        echo "error: XCFramework Info.plist missing at ${OUTPUT_XCFRAMEWORK}" >&2
        exit 1
    fi
fi

echo "=== Sandrune.xcframework ready: ${OUTPUT_XCFRAMEWORK} ==="
