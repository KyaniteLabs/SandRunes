cmake_minimum_required(VERSION 3.22)
project(sandrune_android LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(SANDRUNE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)

option(SANDRUNE_ANDROID_BUILD_JNI "Build libsandrune_jni.so Android JNI bridge" ON)
option(SANDRUNE_ANDROID_BUILD_PROBES "Build standalone Android arm64-v8a Vulkan probes" ON)

if (NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()
if (NOT DEFINED CMAKE_LIBRARY_OUTPUT_DIRECTORY)
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endif()

if (SANDRUNE_ANDROID_BUILD_JNI)
    set(GGML_VULKAN ON CACHE BOOL "Enable Vulkan backend for Android" FORCE)
    set(BUILD_SHARED_LIBS ON CACHE BOOL "Build shared libraries for Android" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "Disable llama tests in Android build" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "Disable llama examples in Android build" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "Disable llama tools in Android build" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "Disable llama server in Android build" FORCE)
    set(LLAMA_BUILD_APP OFF CACHE BOOL "Disable llama unified app in Android build" FORCE)
    set(LLAMA_BUILD_COMMON OFF CACHE BOOL "Disable llama common in Android JNI build" FORCE)
    set(LLAMA_OPENSSL OFF CACHE BOOL "Disable OpenSSL in Android JNI build" FORCE)
    set(LLAMA_SUBPROCESS OFF CACHE BOOL "Disable subprocess in Android JNI build" FORCE)

    add_subdirectory("${SANDRUNE_ROOT}" "${CMAKE_BINARY_DIR}/sandrune-core" EXCLUDE_FROM_ALL)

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
    if (ANDROID AND ANDROID_ABI STREQUAL "arm64-v8a")
        target_compile_options(sandrune_jni PRIVATE -march=armv8.2-a+fp16+dotprod)
    endif()
    target_link_libraries(sandrune_jni PRIVATE llama ggml)
    if (ANDROID)
        find_library(ANDROID_LOG_LIB log REQUIRED)
        find_library(ANDROID_LIB android REQUIRED)
        target_link_libraries(sandrune_jni PRIVATE "${ANDROID_LOG_LIB}" "${ANDROID_LIB}")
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
