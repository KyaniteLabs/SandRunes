cmake_minimum_required(VERSION 3.22)
project(sandrune_android LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(SANDRUNE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)

option(SANDRUNE_ANDROID_BUILD_JNI "Build libsandrune_jni.so Android JNI bridge" ON)
option(SANDRUNE_ANDROID_BUILD_PROBES "Build standalone Android arm64-v8a Vulkan probes" ON)
option(SANDRUNE_ANDROID_VULKAN "Enable Vulkan backend for Android" ON)
option(SANDRUNE_ANDROID_BUILD_CLI "Build standalone Android CLI tools (llama-completion, llama-bench, llama-speculative-simple, test-backend-ops, test-dory2-cond-hoist, test-dory2-loop-draft)" OFF)
option(SANDRUNE_ANDROID_OPENCL "Enable Adreno OpenCL backend alongside Vulkan on Android" OFF)
option(SANDRUNE_ANDROID_REQUIRE_OPENCL "Fail configure if OpenCL headers/loader missing when SANDRUNE_ANDROID_OPENCL=ON" OFF)
set(SANDRUNE_ANDROID_OPENCL_INCLUDE_DIR "" CACHE PATH "Optional directory containing CL/cl.h (Khronos OpenCL-Headers); empty = discover via the NDK sysroot")
set(SANDRUNE_ANDROID_OPENCL_LIBRARY_DIR "" CACHE PATH "Optional directory containing libOpenCL.so (Khronos OpenCL-ICD-Loader); empty = discover via the NDK sysroot")
option(SANDRUNE_ANDROID_HEXAGON "Enable Qualcomm Hexagon HTP NPU backend on Android (requires QNN SDK)" OFF)
option(SANDRUNE_ANDROID_ALL_CPU_VARIANTS "Build dynamic ARM64 CPU backend variants (armv8.0..armv9.2 i8mm/sve2) selected at runtime" ON)
set(SANDRUNE_ANDROID_ARM_ARCH "" CACHE STRING "Optional explicit ARM64 -march / GGML_CPU_ARM_ARCH override (disables multi-variant dispatch)")

set(_sandrune_use_all_variants OFF)
if (SANDRUNE_ANDROID_ALL_CPU_VARIANTS AND ANDROID AND ANDROID_ABI STREQUAL "arm64-v8a" AND NOT SANDRUNE_ANDROID_ARM_ARCH)
    set(_sandrune_use_all_variants ON)
endif()

if (_sandrune_use_all_variants AND NOT SANDRUNE_ANDROID_BUILD_CLI AND DEFINED CMAKE_LIBRARY_OUTPUT_DIRECTORY AND NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    # ggml writes GGML_BACKEND_DL MODULE backends to CMAKE_RUNTIME_OUTPUT_DIRECTORY;
    # route them to AGP's CMAKE_LIBRARY_OUTPUT_DIRECTORY so the APK bundles them.
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")
endif()

if (NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()
if (NOT DEFINED CMAKE_LIBRARY_OUTPUT_DIRECTORY)
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endif()

if (SANDRUNE_ANDROID_BUILD_JNI OR SANDRUNE_ANDROID_BUILD_CLI)
    if (SANDRUNE_ANDROID_VULKAN)
        set(GGML_VULKAN ON CACHE BOOL "Enable Vulkan backend for Android" FORCE)
    else()
        set(GGML_VULKAN OFF CACHE BOOL "Disable Vulkan backend for Android" FORCE)
    endif()
    if (SANDRUNE_ANDROID_OPENCL)
        # Mirror docs/backend/OPENCL.md (Android): stage Khronos OpenCL-Headers (CL/) into the NDK
        # sysroot usr/include and a cross-compiled OpenCL-ICD-Loader libOpenCL.so into the sysroot
        # usr/lib/<abi>. Explicit hints below are searched exclusively (never re-rooted into the
        # sysroot); otherwise the NDK sysroot is searched. The resolved paths are seeded into the
        # FindOpenCL cache variables so ggml/src/ggml-opencl/CMakeLists.txt (find_package(OpenCL
        # REQUIRED)) consumes exactly what was validated here. The loader is a link-time stub
        # only: the vendor libOpenCL.so is resolved on-device and must never be packaged.
        # Re-resolve on every configure so a changed hint is honored across incremental builds.
        unset(SANDRUNE_OPENCL_INCLUDE_DIR CACHE)
        unset(SANDRUNE_OPENCL_LIBRARY CACHE)
        set(_sandrune_ndk_triple "aarch64-linux-android")
        if (DEFINED CMAKE_ANDROID_ARCH_TRIPLE AND CMAKE_ANDROID_ARCH_TRIPLE)
            set(_sandrune_ndk_triple "${CMAKE_ANDROID_ARCH_TRIPLE}")
        elseif (DEFINED ANDROID_ABI AND ANDROID_ABI STREQUAL "x86_64")
            set(_sandrune_ndk_triple "x86_64-linux-android")
        endif()
        if (SANDRUNE_ANDROID_OPENCL_INCLUDE_DIR)
            find_path(SANDRUNE_OPENCL_INCLUDE_DIR NAMES CL/cl.h
                HINTS "${SANDRUNE_ANDROID_OPENCL_INCLUDE_DIR}"
                NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
        else()
            find_path(SANDRUNE_OPENCL_INCLUDE_DIR NAMES CL/cl.h)
            if (NOT SANDRUNE_OPENCL_INCLUDE_DIR AND CMAKE_SYSROOT)
                find_path(SANDRUNE_OPENCL_INCLUDE_DIR NAMES CL/cl.h
                    HINTS "${CMAKE_SYSROOT}/usr/include"
                    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
            endif()
        endif()
        if (SANDRUNE_ANDROID_OPENCL_LIBRARY_DIR)
            find_library(SANDRUNE_OPENCL_LIBRARY NAMES OpenCL
                HINTS "${SANDRUNE_ANDROID_OPENCL_LIBRARY_DIR}"
                NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
        else()
            find_library(SANDRUNE_OPENCL_LIBRARY NAMES OpenCL)
            if (NOT SANDRUNE_OPENCL_LIBRARY AND CMAKE_SYSROOT)
                find_library(SANDRUNE_OPENCL_LIBRARY NAMES OpenCL
                    HINTS
                        "${CMAKE_SYSROOT}/usr/lib/${_sandrune_ndk_triple}"
                        "${CMAKE_SYSROOT}/usr/lib/${_sandrune_ndk_triple}/${ANDROID_PLATFORM_LEVEL}"
                    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
            endif()
        endif()
        if (NOT SANDRUNE_OPENCL_INCLUDE_DIR OR NOT SANDRUNE_OPENCL_LIBRARY)
            if (SANDRUNE_ANDROID_REQUIRE_OPENCL)
                message(FATAL_ERROR
                    "SANDRUNE_ANDROID_REQUIRE_OPENCL=ON but the Android OpenCL toolchain is incomplete:\n"
                    "  OpenCL headers (CL/cl.h)     : ${SANDRUNE_OPENCL_INCLUDE_DIR}\n"
                    "  OpenCL loader (libOpenCL.so) : ${SANDRUNE_OPENCL_LIBRARY}\n"
                    "Stage pinned Khronos OpenCL-Headers + OpenCL-ICD-Loader into the NDK sysroot per "
                    "docs/backend/OPENCL.md (Android), or pass "
                    "-DSANDRUNE_ANDROID_OPENCL_INCLUDE_DIR=<dir with CL/cl.h> "
                    "-DSANDRUNE_ANDROID_OPENCL_LIBRARY_DIR=<dir with libOpenCL.so>.")
            endif()
            message(WARNING
                "SANDRUNE_ANDROID_OPENCL=ON but OpenCL headers/loader were not found "
                "(CL/cl.h: ${SANDRUNE_OPENCL_INCLUDE_DIR}, libOpenCL.so: ${SANDRUNE_OPENCL_LIBRARY}); "
                "the ggml-opencl backend will fail to configure. See docs/backend/OPENCL.md (Android).")
        else()
            set(OpenCL_INCLUDE_DIR "${SANDRUNE_OPENCL_INCLUDE_DIR}" CACHE PATH "OpenCL include dir resolved by SandRunes Android" FORCE)
            set(OpenCL_LIBRARY "${SANDRUNE_OPENCL_LIBRARY}" CACHE FILEPATH "OpenCL library resolved by SandRunes Android" FORCE)
            message(STATUS "Android OpenCL: headers=${SANDRUNE_OPENCL_INCLUDE_DIR} loader=${SANDRUNE_OPENCL_LIBRARY}")
        endif()
        set(GGML_OPENCL ON CACHE BOOL "Enable OpenCL backend for Android Adreno GPUs" FORCE)
        set(GGML_OPENCL_USE_ADRENO_KERNELS ON CACHE BOOL "Enable Adreno OpenCL kernels" FORCE)
    endif()
    if (SANDRUNE_ANDROID_HEXAGON)
        set(GGML_HEXAGON ON CACHE BOOL "Enable Qualcomm Hexagon HTP NPU backend for Android" FORCE)
    endif()
    if (_sandrune_use_all_variants)
        set(GGML_NATIVE OFF CACHE BOOL "Disable host native probing for Android multi-variant build" FORCE)
        set(GGML_BACKEND_DL ON CACHE BOOL "Enable dynamic backend loading for Android multi-variant build" FORCE)
        set(GGML_CPU_ALL_VARIANTS ON CACHE BOOL "Build all Android ARM64 CPU backend variants" FORCE)
        set(GGML_CPU_ARM_ARCH "" CACHE STRING "Cleared when GGML_CPU_ALL_VARIANTS is ON" FORCE)
    else()
        set(GGML_BACKEND_DL OFF CACHE BOOL "Disable dynamic backend loading for single-arch Android build" FORCE)
        set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "Disable multi-variant CPU backends for single-arch Android build" FORCE)
        if (ANDROID AND ANDROID_ABI STREQUAL "arm64-v8a")
            if (SANDRUNE_ANDROID_ARM_ARCH)
                set(GGML_CPU_ARM_ARCH "${SANDRUNE_ANDROID_ARM_ARCH}" CACHE STRING "ARM64 target architecture for ggml-cpu" FORCE)
            else()
                set(GGML_CPU_ARM_ARCH "armv8.2-a+fp16+dotprod" CACHE STRING "ARM64 target architecture for ggml-cpu" FORCE)
            endif()
        endif()
    endif()
    set(BUILD_SHARED_LIBS ON CACHE BOOL "Build shared libraries for Android" FORCE)
    set(GGML_OPENMP OFF CACHE BOOL "Disable OpenMP on Android to avoid unpackaged libomp.so; use ggml pthread pool" FORCE)
    if (ANDROID AND ANDROID_ABI STREQUAL "arm64-v8a")
        add_link_options("LINKER:-z,max-page-size=16384")
    endif()
    if (SANDRUNE_ANDROID_BUILD_CLI)
        set(LLAMA_BUILD_TESTS ON CACHE BOOL "Enable llama tests (test-backend-ops) in Android CLI build" FORCE)
        set(LLAMA_BUILD_TOOLS ON CACHE BOOL "Enable llama tools (llama-completion, llama-bench) in Android CLI build" FORCE)
        set(LLAMA_BUILD_COMMON ON CACHE BOOL "Enable llama common in Android CLI build" FORCE)
    else()
        set(LLAMA_BUILD_TESTS OFF CACHE BOOL "Disable llama tests in Android build" FORCE)
        set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "Disable llama tools in Android build" FORCE)
        set(LLAMA_BUILD_COMMON OFF CACHE BOOL "Disable llama common in Android JNI build" FORCE)
    endif()
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "Disable llama examples in Android build" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "Disable llama server in Android build" FORCE)
    set(LLAMA_BUILD_APP OFF CACHE BOOL "Disable llama unified app in Android build" FORCE)
    set(LLAMA_OPENSSL OFF CACHE BOOL "Disable OpenSSL in Android build" FORCE)
    set(LLAMA_SUBPROCESS OFF CACHE BOOL "Disable subprocess in Android build" FORCE)
    set(LLAMA_CURL OFF CACHE BOOL "Disable libcurl in Android build" FORCE)

    if (SANDRUNE_ANDROID_VULKAN AND ANDROID AND NOT DEFINED SPIRV-Headers_DIR)
        foreach(_spirv_dir "/usr/share/cmake/SPIRV-Headers" "/usr/lib/cmake/SPIRV-Headers")
            if (EXISTS "${_spirv_dir}/SPIRV-HeadersConfig.cmake")
                set(SPIRV-Headers_DIR "${_spirv_dir}" CACHE PATH "Host header-only SPIRV-Headers CMake dir" FORCE)
                get_filename_component(_spirv_root "${_spirv_dir}/../.." ABSOLUTE)
                list(APPEND CMAKE_FIND_ROOT_PATH "${_spirv_root}")
                break()
            endif()
        endforeach()
    endif()

    # Android NDK ships C vulkan/vulkan.h without C++ vulkan/vulkan.hpp or spirv headers;
    # stage matched architecture-independent vulkan/ + vk_video/ + spirv/ headers without exposing /usr/include.
    if (SANDRUNE_ANDROID_VULKAN AND ANDROID AND EXISTS "/usr/include/vulkan/vulkan.hpp")
        set(_sandrune_vk_inc "${CMAKE_BINARY_DIR}/sandrune-vk-headers")
        if (NOT EXISTS "${_sandrune_vk_inc}/vulkan/vulkan.hpp")
            file(COPY "/usr/include/vulkan" DESTINATION "${_sandrune_vk_inc}")
        endif()
        if (EXISTS "/usr/include/vk_video" AND NOT EXISTS "${_sandrune_vk_inc}/vk_video")
            file(COPY "/usr/include/vk_video" DESTINATION "${_sandrune_vk_inc}")
        endif()
        if (EXISTS "/usr/include/spirv" AND NOT EXISTS "${_sandrune_vk_inc}/spirv")
            file(COPY "/usr/include/spirv" DESTINATION "${_sandrune_vk_inc}")
        endif()
        include_directories(BEFORE SYSTEM "${_sandrune_vk_inc}")
    endif()

    add_subdirectory("${SANDRUNE_ROOT}" "${CMAKE_BINARY_DIR}/sandrune-core" EXCLUDE_FROM_ALL)

    if (SANDRUNE_ANDROID_BUILD_CLI)
        add_executable(llama-speculative-simple
            "${SANDRUNE_ROOT}/examples/speculative-simple/speculative-simple.cpp"
        )
        target_compile_features(llama-speculative-simple PRIVATE cxx_std_17)
        target_link_libraries(llama-speculative-simple PRIVATE llama-common llama ggml)
        if (TARGET test-dory2-cond-hoist)
            target_link_libraries(test-dory2-cond-hoist PRIVATE ggml)
        endif()
    endif()

    if (SANDRUNE_ANDROID_BUILD_JNI)
        add_library(sandrune_jni SHARED
            "${CMAKE_CURRENT_LIST_DIR}/jni/sandrune_jni.cpp"
        )
        target_include_directories(sandrune_jni PRIVATE
            "${SANDRUNE_ROOT}/include"
            "${SANDRUNE_ROOT}/ggml/include"
            "${SANDRUNE_ROOT}/mobile/common"
            "${SANDRUNE_ROOT}/src/models"
        )
        target_compile_features(sandrune_jni PRIVATE cxx_std_17)
        target_compile_options(sandrune_jni PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
        if (SANDRUNE_ANDROID_OPENCL)
            # Gates the extractNativeLibs=false bare-soname load of libggml-opencl.so so
            # non-OpenCL builds never probe for it.
            target_compile_definitions(sandrune_jni PRIVATE SANDRUNE_ANDROID_OPENCL=1)
        else()
            target_compile_definitions(sandrune_jni PRIVATE SANDRUNE_ANDROID_OPENCL=0)
        endif()
        if (NOT _sandrune_use_all_variants AND ANDROID AND ANDROID_ABI STREQUAL "arm64-v8a" AND SANDRUNE_ANDROID_ARM_ARCH)
            target_compile_options(sandrune_jni PRIVATE "-march=${SANDRUNE_ANDROID_ARM_ARCH}")
        endif()
        target_link_libraries(sandrune_jni PRIVATE llama ggml)
        if (ANDROID)
            find_library(ANDROID_LOG_LIB log REQUIRED)
            find_library(ANDROID_LIB android REQUIRED)
            target_link_libraries(sandrune_jni PRIVATE "${ANDROID_LOG_LIB}" "${ANDROID_LIB}" ${CMAKE_DL_LIBS})
        endif()
    endif()
endif()

if (SANDRUNE_ANDROID_BUILD_PROBES)
    add_executable(vk_runner
        "${SANDRUNE_ROOT}/tools/sandrune/evolve/vk_runner.cpp"
    )
    target_compile_features(vk_runner PRIVATE cxx_std_17)
    target_compile_options(vk_runner PRIVATE -O2 -Wall -Wextra -Wpedantic -Wshadow)
    target_link_libraries(vk_runner PRIVATE ${CMAKE_DL_LIBS})

    add_executable(vk_roof_probe
        "${SANDRUNE_ROOT}/tools/sandrune/vk_roof_probe.cpp"
    )
    target_compile_features(vk_roof_probe PRIVATE cxx_std_17)
    target_compile_options(vk_roof_probe PRIVATE -O2 -Wall -Wextra -Wpedantic -Wshadow)
    target_link_libraries(vk_roof_probe PRIVATE ${CMAKE_DL_LIBS})
endif()
