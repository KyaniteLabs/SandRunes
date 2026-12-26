if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "GGML_ANE requires Linux")
endif()

ggml_add_backend_library(ggml-ane ggml-ane.cpp runtime.cpp mock.cpp)
target_compile_features(ggml-ane PRIVATE cxx_std_17)
target_link_libraries(ggml-ane PRIVATE ${CMAKE_DL_LIBS})
