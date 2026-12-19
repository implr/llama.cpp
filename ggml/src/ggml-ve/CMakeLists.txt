# NEC Vector Engine (VE) kernels
#
# GGML_VE_KERNELS_EMU: build the kernels for the host on top of an emulation of the VE intrinsics, with a test
# GGML_VE_CLANG:       a clang with the VE target, compiles the kernels to a VE object file

set(GGML_VE_KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/kernels)

if (GGML_VE_KERNELS_EMU)
    add_library(ggml-ve-kernels-emu STATIC
        kernels/ve-kernels.c
        kernels/ve-dispatch.c
        ve-repack.c)
    target_include_directories(ggml-ve-kernels-emu PUBLIC . PRIVATE ..)
    target_link_libraries(ggml-ve-kernels-emu PRIVATE ggml-base)
    target_compile_features(ggml-ve-kernels-emu PRIVATE c_std_11)
    find_library(GGML_VE_MATH_LIBRARY m)
    if (GGML_VE_MATH_LIBRARY)
        target_link_libraries(ggml-ve-kernels-emu PRIVATE ${GGML_VE_MATH_LIBRARY})
    endif()

    add_executable(test-ve-kernels tests/test-ve-kernels.cpp)
    target_link_libraries(test-ve-kernels PRIVATE ggml-ve-kernels-emu ggml)
    target_compile_features(test-ve-kernels PRIVATE cxx_std_17)
    add_test(NAME test-ve-kernels COMMAND test-ve-kernels)

    # meant for the VE, built here so it keeps compiling
    add_executable(bench-ve-kernels tests/bench-ve-kernels.c)
    target_link_libraries(bench-ve-kernels PRIVATE ggml-ve-kernels-emu)
    target_compile_definitions(bench-ve-kernels PRIVATE _POSIX_C_SOURCE=200809L)
endif()

if (GGML_VE_CLANG)
    # ve-dispatch.c is not built here: it needs the OpenMP runtime of the compiler that links the VE library
    set(GGML_VE_KERNELS_OBJ ${CMAKE_CURRENT_BINARY_DIR}/ve-kernels.o)
    add_custom_command(
        OUTPUT  ${GGML_VE_KERNELS_OBJ}
        COMMAND ${GGML_VE_CLANG} --target=ve-linux -O3 -fPIC -ffreestanding -c -o ${GGML_VE_KERNELS_OBJ} ${GGML_VE_KERNEL_DIR}/ve-kernels.c
        DEPENDS ${GGML_VE_KERNEL_DIR}/ve-kernels.c ${GGML_VE_KERNEL_DIR}/ve-kernels.h ${CMAKE_CURRENT_SOURCE_DIR}/ve-layout.h
        VERBATIM)
    add_custom_target(ggml-ve-kernels-obj ALL DEPENDS ${GGML_VE_KERNELS_OBJ})
endif()
