# The iOS archive owns this override. Keep the shared Metal source untouched.
if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR OR DEFINED SANDRUNE_IOS_SCHEDULE)
    return()
endif()
set(SANDRUNE_IOS_SCHEDULE ON)

function(sandrune_ios_schedule)
    get_target_property(dir ggml-metal SOURCE_DIR)
    get_target_property(sources ggml-metal SOURCES)
    set(input "${dir}/ggml-metal-context.m")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
    file(READ "${input}" text)
    set(decl "const int n_nodes_chunk = 256;")
    set(loop "for (int i0 = 0; i0 < gf->n_nodes; ) {")
    foreach(marker IN ITEMS decl loop)
        string(FIND "${text}" "${${marker}}" first)
        string(FIND "${text}" "${${marker}}" last REVERSE)
        if(first LESS 0 OR NOT first EQUAL last)
            message(FATAL_ERROR "Metal chunk loop changed. Review the iOS scheduling hook.")
        endif()
    endforeach()
    string(REPLACE "${decl}" "" text "${text}")
    string(REPLACE "${loop}" "${loop}\n                const int n_nodes_chunk = ios_decode && i0 == 0 ? 32 : 256;" text "${text}")
    string(PREPEND text [=[
static _Thread_local int ios_decode;
int sandrune_ios_set_decode_scope(int enabled);
int sandrune_ios_set_decode_scope(int enabled) {
    int previous = ios_decode;
    ios_decode = enabled;
    return previous;
}
]=])
    set(output "${CMAKE_CURRENT_BINARY_DIR}/sandrune-ios-context.m")
    if(EXISTS "${output}")
        file(READ "${output}" previous)
    endif()
    if(NOT previous STREQUAL text)
        file(WRITE "${output}" "${text}")
    endif()
    list(TRANSFORM sources REPLACE "^(.*/)?ggml-metal-context[.]m$" "${output}")
    if(NOT output IN_LIST sources)
        message(FATAL_ERROR "Cannot locate ggml-metal-context.m in ggml-metal")
    endif()
    set_property(TARGET ggml-metal PROPERTY SOURCES "${sources}")
    target_include_directories(ggml-metal PRIVATE "${dir}")
endfunction()

cmake_language(DEFER CALL sandrune_ios_schedule)
