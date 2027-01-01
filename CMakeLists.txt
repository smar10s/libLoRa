cmake_minimum_required(VERSION 3.20)
project(libLoRa
    VERSION 0.1.0
    LANGUAGES C
)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Sanitizers (development/CI)
option(LIBLORA_SANITIZERS "Enable ASan + UBSan" OFF)
option(LIBLORA_TSAN "Enable ThreadSanitizer" OFF)
if(LIBLORA_SANITIZERS AND LIBLORA_TSAN)
    message(FATAL_ERROR "LIBLORA_SANITIZERS and LIBLORA_TSAN are exclusive")
endif()
if(LIBLORA_SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()
if(LIBLORA_TSAN)
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
    add_link_options(-fsanitize=thread)
endif()

# Per-phase decoder profiling (see include/liblora/profile.h).  Off by default so
# the normal build and the C test suite are untouched.  Propagated PUBLIC so the
# tools that link lora_phy see it too.
option(LIBLORA_PROFILE "Enable per-phase decoder profiling" OFF)

# FFT backend: vdsp (macOS, Accelerate) or fftw3 (Linux/ARM).
if(NOT DEFINED LIBLORA_FFT_BACKEND)
    if(APPLE)
        set(LIBLORA_FFT_BACKEND "vdsp")
    else()
        set(LIBLORA_FFT_BACKEND "fftw3")
    endif()
endif()
message(STATUS "FFT backend: ${LIBLORA_FFT_BACKEND}")

if(LIBLORA_FFT_BACKEND STREQUAL "vdsp")
    if(NOT APPLE)
        message(FATAL_ERROR "vDSP backend requires macOS/iOS")
    endif()
    find_library(ACCELERATE_FW Accelerate REQUIRED)
elseif(LIBLORA_FFT_BACKEND STREQUAL "fftw3")
    find_library(FFTW3F_LIB fftw3f REQUIRED)
    find_path(FFTW3F_INCLUDE fftw3.h)
    if(NOT FFTW3F_INCLUDE)
        message(FATAL_ERROR
            "fftw3.h not found. Install FFTW3 (brew install fftw / apt install libfftw3-dev)")
    endif()
else()
    message(FATAL_ERROR
        "Unknown FFT backend: ${LIBLORA_FFT_BACKEND}. Use 'vdsp' or 'fftw3'.")
endif()

option(LIBLORA_BUILD_TOOLS "Build tools" ON)
if(LIBLORA_BUILD_TOOLS)
    # Optional shesha C client for host-side interop tools.  It is not a
    # dependency of lora_radio: the Pluto radio backend uses the on-device
    # Styx HAL.
    set(LIBLORA_SHESHA_CLIENT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../shesha/client/c"
        CACHE PATH "Path to the shesha C client source tree")
    if(EXISTS "${LIBLORA_SHESHA_CLIENT_DIR}/CMakeLists.txt")
        set(SHESHA_CLIENT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(SHESHA_CLIENT_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
        add_subdirectory("${LIBLORA_SHESHA_CLIENT_DIR}"
                         "${CMAKE_CURRENT_BINARY_DIR}/shesha_client"
                         EXCLUDE_FROM_ALL)
        message(STATUS "shesha C client found at ${LIBLORA_SHESHA_CLIENT_DIR}; "
                       "building host interop tools")
    else()
        message(STATUS "shesha C client not found at ${LIBLORA_SHESHA_CLIENT_DIR}; "
                       "building without host interop tools "
                       "(git clone https://github.com/smar10s/shesha ../shesha)")
    endif()
endif()

# Optional Styx HAL for the on-device Pluto radio backend and tools.  The HAL
# is Linux/Pluto-only; the host build gets the unavailable-backend stub.
set(LIBLORA_STYX_HAL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../styxsdr/firmware/src"
    CACHE PATH "Path to the styx HAL source directory")
if(CMAKE_CROSSCOMPILING AND EXISTS "${LIBLORA_STYX_HAL_DIR}/hal.c")
    include(GNUInstallDirs)
    add_library(styx_hal STATIC
        "${LIBLORA_STYX_HAL_DIR}/hal.c"
        "${LIBLORA_STYX_HAL_DIR}/dma_rx.c"
        "${LIBLORA_STYX_HAL_DIR}/dma_tx.c"
        "${LIBLORA_STYX_HAL_DIR}/convert.c"
    )
    target_include_directories(styx_hal PUBLIC
        $<BUILD_INTERFACE:${LIBLORA_STYX_HAL_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/liblora_styx>
    )
    target_link_libraries(styx_hal PUBLIC m)
    message(STATUS "styx HAL found at ${LIBLORA_STYX_HAL_DIR}; "
                   "building on-device radio backend and tools")
else()
    message(STATUS "styx HAL not used (not cross-compiling or not found at "
                   "${LIBLORA_STYX_HAL_DIR}); building Pluto radio backend "
                   "as unavailable")
endif()

include(GNUInstallDirs)
add_subdirectory(src)

option(LIBLORA_BUILD_EXAMPLES "Build liblora_radio examples" ON)
if(LIBLORA_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

option(LIBLORA_BUILD_TESTS "Build test suite" ON)
if(LIBLORA_BUILD_TESTS)
    enable_testing()
    add_subdirectory(test)
endif()

# Tools.  The benchmark and host diagnostic tools have no external dependency;
# the interop tools (lora_tx/lora_rx) additionally need the shesha C client
# (../shesha/client/c).  tools/CMakeLists.txt builds the latter only when that
# target is present, so the ARM cross-build (which does not mount shesha) still
# gets lora_bench.
if(LIBLORA_BUILD_TOOLS)
    add_subdirectory(tools)
endif()

# ─── Install rules ───────────────────────────────────────────────────────────

include(CMakePackageConfigHelpers)

set(LIBLORA_CMAKE_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/libLoRa")

set(LIBLORA_INSTALL_TARGETS lora_phy lora_radio)
if(TARGET styx_hal)
    list(APPEND LIBLORA_INSTALL_TARGETS styx_hal)
    install(DIRECTORY "${LIBLORA_STYX_HAL_DIR}/"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/liblora_styx"
        FILES_MATCHING PATTERN "*.h"
    )
endif()
install(TARGETS ${LIBLORA_INSTALL_TARGETS}
    EXPORT libLoRaTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(DIRECTORY include/liblora include/liblora_radio
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.h"
)
install(EXPORT libLoRaTargets
    FILE libLoRaTargets.cmake
    NAMESPACE libLoRa::
    DESTINATION ${LIBLORA_CMAKE_INSTALL_DIR}
)
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/libLoRaConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/libLoRaConfig.cmake"
    INSTALL_DESTINATION "${LIBLORA_CMAKE_INSTALL_DIR}"
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/libLoRaConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/libLoRaConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/libLoRaConfigVersion.cmake"
    DESTINATION "${LIBLORA_CMAKE_INSTALL_DIR}"
)
