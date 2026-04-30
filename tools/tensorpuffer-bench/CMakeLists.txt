# Tensorpuffer KVBM smoke bench for llama.cpp.
#
# Demonstrates the round-trip: prefill on seq 1 → export → stash through
# libtensorpuffer → load → import into seq 2 → byte-fidelity assert.
#
# Requires:
#   -DLLAMA_TENSORPUFFER=ON
#   -DLLAMA_TENSORPUFFER_INCLUDE_DIR=/path/to/tensorpuffer/crates/tp-cabi/include
#   -DLLAMA_TENSORPUFFER_LIB=/path/to/libtensorpuffer.{dylib,so}

set(TARGET llama-tensorpuffer-bench)
add_executable(${TARGET} tensorpuffer-bench.cpp)

if (NOT LLAMA_TENSORPUFFER_INCLUDE_DIR OR NOT EXISTS "${LLAMA_TENSORPUFFER_INCLUDE_DIR}/tensorpuffer.h")
    message(FATAL_ERROR
        "LLAMA_TENSORPUFFER=ON requires LLAMA_TENSORPUFFER_INCLUDE_DIR to point at "
        "a directory containing tensorpuffer.h. "
        "Got: '${LLAMA_TENSORPUFFER_INCLUDE_DIR}'")
endif()

if (NOT LLAMA_TENSORPUFFER_LIB OR NOT EXISTS "${LLAMA_TENSORPUFFER_LIB}")
    message(FATAL_ERROR
        "LLAMA_TENSORPUFFER=ON requires LLAMA_TENSORPUFFER_LIB to point at "
        "libtensorpuffer.{dylib,so}. "
        "Got: '${LLAMA_TENSORPUFFER_LIB}'")
endif()

target_include_directories(${TARGET} PRIVATE ${LLAMA_TENSORPUFFER_INCLUDE_DIR})
target_link_libraries(${TARGET}
    PRIVATE
        llama-common
        llama
        ${LLAMA_TENSORPUFFER_LIB}
        ${CMAKE_THREAD_LIBS_INIT}
)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if (APPLE)
    # libtensorpuffer.dylib is loaded by absolute path at link time;
    # add an rpath so it can also be found at runtime relative to the
    # binary's install dir if the user copies it next to the executable.
    set_target_properties(${TARGET} PROPERTIES
        BUILD_RPATH "@executable_path"
        INSTALL_RPATH "@executable_path"
    )
endif()

if (LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
