#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ANDROID_ABI="arm64-v8a"
ANDROID_PLATFORM="android-28"
BUILD_TYPE="Release"
BUILD_DIR=""
NDK_DIR=""
DRY_RUN=0
PROBES_ONLY=0
WITH_CLI=0
WITH_OPENCL=0
OPENCL_REQUIRE=0
OPENCL_INCLUDE_DIR=""
OPENCL_LIB_DIR=""
VULKAN_OPT="on"
ARCH_PRESET="auto"
ARM_ARCH=""
ALL_CPU_VARIANTS_FLAG="ON"
JOBS=""

usage() {
    cat <<'EOF'
Usage: build_android.sh [options]

Build Sandrune Android native artifacts (libsandrune_jni.so, vk_runner, vk_roof_probe)
targeting arm64-v8a with Vulkan 1.3/1.4 support via the Android NDK.

Options:
  --ndk <path>         Android NDK root (default: ANDROID_NDK_LATEST_HOME / ANDROID_NDK_HOME)
  --abi <abi>          Target Android ABI (default: arm64-v8a)
  --platform <api>     Android API level (default: android-28)
  --build-dir <path>   CMake build directory (default: mobile/android/build-<abi>)
  --build-type <type>  CMake build type (default: Release)
  --jobs <N>           Parallel build jobs (default: nproc)
  --arch <preset>      ARM64 arch preset: auto, default, or armv9 (default: auto)
  --arm-arch <march>   Explicit arm64-v8a -march / GGML_CPU_ARM_ARCH value (disables auto multi-variant)
  --vulkan <on|off>    Enable or disable Vulkan backend (default: on)
  --opencl             Also build the Adreno OpenCL backend (libggml-opencl.so) alongside Vulkan.
                       Requires OpenCL headers (CL/cl.h) and a link-time libOpenCL.so in the NDK
                       sysroot (see docs/backend/OPENCL.md, Android) or the explicit hints below.
  --opencl-require     With --opencl: fail the CMake configure if OpenCL headers/loader are missing
  --opencl-include <dir>  With --opencl: directory containing CL/cl.h (forwarded to CMake)
  --opencl-lib <dir>      With --opencl: directory containing libOpenCL.so (forwarded to CMake)
  --with-cli           Also build llama-completion, llama-bench, llama-speculative-simple, test-backend-ops, test-dory2-cond-hoist, and test-dory2-loop-draft
  --probes-only        Build standalone vk_runner and vk_roof_probe only
  --dry-run            Print resolved CMake configure/build commands without executing
  -h, --help           Show this help message
EOF
}

reject_unsafe_value() {
    local label="$1"
    local value="$2"
    if [[ -z "${value}" ]]; then
        echo "ERROR: ${label} must not be empty" >&2
        exit 2
    fi
    if [[ "${value}" =~ [[:cntrl:]] ]]; then
        echo "ERROR: ${label} contains disallowed control characters" >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ndk)
            [[ $# -ge 2 ]] || { echo "ERROR: --ndk requires a value" >&2; exit 2; }
            NDK_DIR="$2"
            shift 2
            ;;
        --abi)
            [[ $# -ge 2 ]] || { echo "ERROR: --abi requires a value" >&2; exit 2; }
            ANDROID_ABI="$2"
            shift 2
            ;;
        --platform)
            [[ $# -ge 2 ]] || { echo "ERROR: --platform requires a value" >&2; exit 2; }
            ANDROID_PLATFORM="$2"
            shift 2
            ;;
        --build-dir)
            [[ $# -ge 2 ]] || { echo "ERROR: --build-dir requires a value" >&2; exit 2; }
            BUILD_DIR="$2"
            shift 2
            ;;
        --build-type)
            [[ $# -ge 2 ]] || { echo "ERROR: --build-type requires a value" >&2; exit 2; }
            BUILD_TYPE="$2"
            shift 2
            ;;
        --jobs)
            [[ $# -ge 2 ]] || { echo "ERROR: --jobs requires a value" >&2; exit 2; }
            JOBS="$2"
            shift 2
            ;;
        --arch)
            [[ $# -ge 2 ]] || { echo "ERROR: --arch requires a value" >&2; exit 2; }
            ARCH_PRESET="$2"
            shift 2
            ;;
        --arm-arch)
            [[ $# -ge 2 ]] || { echo "ERROR: --arm-arch requires a value" >&2; exit 2; }
            ARM_ARCH="$2"
            shift 2
            ;;
        --vulkan)
            [[ $# -ge 2 ]] || { echo "ERROR: --vulkan requires a value" >&2; exit 2; }
            VULKAN_OPT="$2"
            shift 2
            ;;
        --opencl)
            WITH_OPENCL=1
            shift
            ;;
        --opencl-require)
            OPENCL_REQUIRE=1
            shift
            ;;
        --opencl-include)
            [[ $# -ge 2 ]] || { echo "ERROR: --opencl-include requires a value" >&2; exit 2; }
            OPENCL_INCLUDE_DIR="$2"
            shift 2
            ;;
        --opencl-lib)
            [[ $# -ge 2 ]] || { echo "ERROR: --opencl-lib requires a value" >&2; exit 2; }
            OPENCL_LIB_DIR="$2"
            shift 2
            ;;
        --with-cli)
            WITH_CLI=1
            shift
            ;;
        --probes-only)
            PROBES_ONLY=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "${ANDROID_ABI}" in
    arm64-v8a|armeabi-v7a|x86_64) ;;
    *)
        echo "ERROR: unsupported Android ABI '${ANDROID_ABI}' (expected arm64-v8a, armeabi-v7a, or x86_64)" >&2
        exit 2
        ;;
esac

if [[ ! "${ANDROID_PLATFORM}" =~ ^android-[0-9]+$ ]]; then
    echo "ERROR: invalid Android platform '${ANDROID_PLATFORM}' (expected android-<api>, e.g. android-28)" >&2
    exit 2
fi

API_NUM="${ANDROID_PLATFORM#android-}"
if (( API_NUM < 24 || API_NUM > 99 )); then
    echo "ERROR: Android API level must be between 24 and 99 (Vulkan requires API 24+, recommended 28+)" >&2
    exit 2
fi

case "${BUILD_TYPE}" in
    Release|Debug|RelWithDebInfo|MinSizeRel) ;;
    *)
        echo "ERROR: unsupported build type '${BUILD_TYPE}'" >&2
        exit 2
        ;;
esac

if [[ -z "${JOBS}" ]]; then
    if command -v nproc >/dev/null 2>&1; then
        JOBS="$(nproc)"
    else
        JOBS="4"
    fi
fi
if [[ ! "${JOBS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --jobs must be a positive integer, got '${JOBS}'" >&2
    exit 2
fi

case "${VULKAN_OPT}" in
    on|ON) VULKAN_FLAG="ON" ;;
    off|OFF) VULKAN_FLAG="OFF" ;;
    *)
        echo "ERROR: invalid --vulkan value '${VULKAN_OPT}' (expected on or off)" >&2
        exit 2
        ;;
esac

if [[ -n "${ARM_ARCH}" ]]; then
    reject_unsafe_value "ARM_ARCH" "${ARM_ARCH}"
    if [[ ! "${ARM_ARCH}" =~ ^[a-zA-Z0-9.+_-]+$ ]]; then
        echo "ERROR: invalid --arm-arch value '${ARM_ARCH}' (expected [a-zA-Z0-9.+_-]+)" >&2
        exit 2
    fi
    ALL_CPU_VARIANTS_FLAG="OFF"
else
    case "${ARCH_PRESET}" in
        auto)
            ALL_CPU_VARIANTS_FLAG="ON"
            ARM_ARCH=""
            ;;
        default)
            ALL_CPU_VARIANTS_FLAG="OFF"
            ARM_ARCH="armv8.2-a+fp16+dotprod"
            ;;
        armv9)
            ALL_CPU_VARIANTS_FLAG="OFF"
            ARM_ARCH="armv8.6-a+fp16+dotprod+i8mm"
            ;;
        *)
            echo "ERROR: invalid --arch preset '${ARCH_PRESET}' (expected auto, default, or armv9)" >&2
            exit 2
            ;;
    esac
fi

if (( PROBES_ONLY == 1 && WITH_CLI == 1 )); then
    echo "ERROR: --with-cli cannot be combined with --probes-only" >&2
    exit 2
fi

if (( PROBES_ONLY == 1 && WITH_OPENCL == 1 )); then
    echo "ERROR: --opencl cannot be combined with --probes-only (probes do not build the OpenCL backend)" >&2
    exit 2
fi

if (( WITH_OPENCL == 0 )); then
    if (( OPENCL_REQUIRE == 1 )) || [[ -n "${OPENCL_INCLUDE_DIR}" ]] || [[ -n "${OPENCL_LIB_DIR}" ]]; then
        echo "ERROR: --opencl-require, --opencl-include, and --opencl-lib require --opencl" >&2
        exit 2
    fi
fi

if [[ -n "${OPENCL_INCLUDE_DIR}" ]]; then
    reject_unsafe_value "OPENCL_INCLUDE_DIR" "${OPENCL_INCLUDE_DIR}"
    if (( DRY_RUN == 0 )) && [[ ! -f "${OPENCL_INCLUDE_DIR}/CL/cl.h" ]]; then
        echo "ERROR: --opencl-include '${OPENCL_INCLUDE_DIR}' does not contain CL/cl.h" >&2
        exit 1
    fi
fi

if [[ -n "${OPENCL_LIB_DIR}" ]]; then
    reject_unsafe_value "OPENCL_LIB_DIR" "${OPENCL_LIB_DIR}"
    if (( DRY_RUN == 0 )) && [[ ! -f "${OPENCL_LIB_DIR}/libOpenCL.so" ]]; then
        echo "ERROR: --opencl-lib '${OPENCL_LIB_DIR}' does not contain libOpenCL.so" >&2
        exit 1
    fi
fi

if [[ -z "${NDK_DIR}" ]]; then
    NDK_DIR="${ANDROID_NDK_LATEST_HOME:-${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-${NDK_HOME:-}}}}"
fi

if [[ -z "${NDK_DIR}" ]]; then
    if (( DRY_RUN == 1 )); then
        NDK_DIR="/opt/android-ndk"
    else
        echo "ERROR: Android NDK not found. Set ANDROID_NDK_LATEST_HOME / ANDROID_NDK_HOME or pass --ndk <path>." >&2
        exit 1
    fi
fi
reject_unsafe_value "NDK_DIR" "${NDK_DIR}"

if [[ -z "${BUILD_DIR}" ]]; then
    BUILD_DIR="${SCRIPT_DIR}/build-${ANDROID_ABI}"
fi
reject_unsafe_value "BUILD_DIR" "${BUILD_DIR}"

TOOLCHAIN_FILE="${NDK_DIR}/build/cmake/android.toolchain.cmake"
if (( DRY_RUN == 0 )) && [[ ! -f "${TOOLCHAIN_FILE}" ]]; then
    echo "ERROR: Android CMake toolchain file not found: ${TOOLCHAIN_FILE}" >&2
    exit 1
fi

BUILD_JNI_FLAG="ON"
BUILD_CLI_FLAG="OFF"
TARGETS=("sandrune_jni" "vk_runner" "vk_roof_probe")
if (( PROBES_ONLY == 1 )); then
    BUILD_JNI_FLAG="OFF"
    TARGETS=("vk_runner" "vk_roof_probe")
elif (( WITH_CLI == 1 )); then
    BUILD_CLI_FLAG="ON"
    TARGETS=("sandrune_jni" "vk_runner" "vk_roof_probe" "llama-completion" "llama-bench" "llama-speculative-simple" "test-backend-ops" "test-dory2-cond-hoist" "test-dory2-loop-draft")
fi

CONFIGURE_CMD=(
    cmake
    -S "${SCRIPT_DIR}"
    -B "${BUILD_DIR}"
    "-DCMAKE_TOOLCHAIN_FILE=${TOOLCHAIN_FILE}"
    "-DANDROID_ABI=${ANDROID_ABI}"
    "-DANDROID_PLATFORM=${ANDROID_PLATFORM}"
    "-DANDROID_STL=c++_shared"
    "-DCMAKE_BUILD_TYPE=${BUILD_TYPE}"
    "-DGGML_VULKAN=${VULKAN_FLAG}"
    "-DSANDRUNE_ANDROID_VULKAN=${VULKAN_FLAG}"
    "-DSANDRUNE_ANDROID_ALL_CPU_VARIANTS=${ALL_CPU_VARIANTS_FLAG}"
    "-DSANDRUNE_ANDROID_ARM_ARCH=${ARM_ARCH}"
    "-DBUILD_SHARED_LIBS=ON"
    "-DSANDRUNE_ANDROID_BUILD_JNI=${BUILD_JNI_FLAG}"
    "-DSANDRUNE_ANDROID_BUILD_CLI=${BUILD_CLI_FLAG}"
    "-DSANDRUNE_ANDROID_BUILD_PROBES=ON"
)

if (( WITH_OPENCL == 1 )); then
    CONFIGURE_CMD+=("-DSANDRUNE_ANDROID_OPENCL=ON")
    if (( OPENCL_REQUIRE == 1 )); then
        CONFIGURE_CMD+=("-DSANDRUNE_ANDROID_REQUIRE_OPENCL=ON")
    fi
    if [[ -n "${OPENCL_INCLUDE_DIR}" ]]; then
        CONFIGURE_CMD+=("-DSANDRUNE_ANDROID_OPENCL_INCLUDE_DIR=${OPENCL_INCLUDE_DIR}")
    fi
    if [[ -n "${OPENCL_LIB_DIR}" ]]; then
        CONFIGURE_CMD+=("-DSANDRUNE_ANDROID_OPENCL_LIBRARY_DIR=${OPENCL_LIB_DIR}")
    fi
fi

BUILD_CMD=(
    cmake
    --build "${BUILD_DIR}"
    -j "${JOBS}"
    --target "${TARGETS[@]}"
)

if (( DRY_RUN == 1 )); then
    printf '[dry-run] configure:'
    printf ' %q' "${CONFIGURE_CMD[@]}"
    printf '\n'
    printf '[dry-run] build:'
    printf ' %q' "${BUILD_CMD[@]}"
    printf '\n'
    exit 0
fi

"${CONFIGURE_CMD[@]}"
"${BUILD_CMD[@]}"
