cmake_minimum_required(VERSION 3.23)
project(sdr_cuda_detector LANGUAGES CXX CUDA)

# ── Target: RTX 4090 = Ada Lovelace = sm_89 ─────────────────────────
set(CMAKE_CUDA_ARCHITECTURES 89)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD  17)

find_package(CUDAToolkit REQUIRED)

# ── RTL-SDR ──────────────────────────────────────────────────────────
if(NOT DEFINED RTLSDR_ROOT)
    set(RTLSDR_ROOT "${CMAKE_SOURCE_DIR}/rtl-sdr" CACHE PATH "RTL-SDR root")
endif()

find_path(RTLSDR_INCLUDE_DIR NAMES rtl-sdr.h
    PATHS "${RTLSDR_ROOT}/include" REQUIRED)
find_library(RTLSDR_LIBRARY NAMES rtlsdr
    PATHS "${RTLSDR_ROOT}" "${RTLSDR_ROOT}/x64" "${RTLSDR_ROOT}/lib" REQUIRED NO_DEFAULT_PATH)

# ── GLEW ─────────────────────────────────────────────────────────────
if(NOT DEFINED GLEW_ROOT)
    set(GLEW_ROOT "${CMAKE_SOURCE_DIR}/glew" CACHE PATH "GLEW root")
endif()

find_path(GLEW_INCLUDE_DIR NAMES GL/glew.h
    PATHS "${GLEW_ROOT}/include" REQUIRED)
find_library(GLEW_LIBRARY NAMES glew32
    PATHS "${GLEW_ROOT}/lib/Release/x64" "${GLEW_ROOT}/lib" REQUIRED)

# ── Dear ImGui ───────────────────────────────────────────────────────
set(IMGUI_DIR "${CMAKE_SOURCE_DIR}/imgui")
set(IMGUI_SOURCES
    ${IMGUI_DIR}/imgui.cpp
    ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/backends/imgui_impl_win32.cpp
    ${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp
)

# ── Executable ───────────────────────────────────────────────────────
add_executable(sdr_cuda_detector
    sdr_cuda_detector.cu
    viz.cu
    sweep.cu
    map.cu
    adsb.cu
    ais.cu
    ${IMGUI_SOURCES}
)

# ImGui must be compiled as C++, not CUDA
set_source_files_properties(${IMGUI_SOURCES} PROPERTIES LANGUAGE CXX)

target_include_directories(sdr_cuda_detector PRIVATE
    ${RTLSDR_INCLUDE_DIR}
    ${GLEW_INCLUDE_DIR}
    ${IMGUI_DIR}
    ${IMGUI_DIR}/backends
    ${CMAKE_SOURCE_DIR}
)

target_link_libraries(sdr_cuda_detector PRIVATE
    ${RTLSDR_LIBRARY}
    ${GLEW_LIBRARY}
    CUDA::cufft
    CUDA::cudart
    opengl32.lib
    imm32.lib
    dwmapi.lib
    wininet.lib      # Required for map.cu tile fetching
)

# ── Compiler Options ─────────────────────────────────────────────────
target_compile_options(sdr_cuda_detector PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --generate-code=arch=compute_89,code=sm_89
        --maxrregcount=128
        --use_fast_math
        -allow-unsupported-compiler  # Bypasses the VS 2022/2025 version check
        -Xcompiler /EHsc,/utf-8
    >
    $<$<COMPILE_LANGUAGE:CXX>:
        /O2 /W3 /EHsc /D_UNICODE /DUNICODE
    >
)

target_compile_definitions(sdr_cuda_detector PRIVATE
    IMGUI_IMPL_OPENGL_LOADER_GLEW
)

# ── Post-Build Notification ──────────────────────────────────────────
add_custom_command(TARGET sdr_cuda_detector POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E echo
        "-- IMPORTANT: Copy rtlsdr.dll and glew32.dll to your Release folder to run.")

message(STATUS "")
message(STATUS "=== sdr_cuda_detector Build Config ===")
message(STATUS "  RTL-SDR : ${RTLSDR_INCLUDE_DIR}")
message(STATUS "  GLEW    : ${GLEW_INCLUDE_DIR}")
message(STATUS "  ImGui   : ${IMGUI_DIR}")
message(STATUS "  Arch    : sm_89 (RTX 4090)")
message(STATUS "======================================")