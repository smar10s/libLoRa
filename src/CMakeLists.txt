# libLoRa PHY static library

if(LIBLORA_FFT_BACKEND STREQUAL "vdsp")
    set(FFT_SRC fft_vdsp.c)
elseif(LIBLORA_FFT_BACKEND STREQUAL "fftw3")
    set(FFT_SRC fft_fftw3.c)
endif()

add_library(lora_phy STATIC
    ${FFT_SRC}
    acquire.c
    acquire_decode.c
    acquire_dechirp.c
    acquire_frame_head.c
    acquire_frontend.c
    acquire_preamble.c
    acquire_profile.c
    acquire_stream.c
    acquire_timing.c
    acquire_tracker.c
    common.c
    demod.c
    mod.c
)

target_include_directories(lora_phy PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

if(LIBLORA_FFT_BACKEND STREQUAL "vdsp")
    target_link_libraries(lora_phy PUBLIC ${ACCELERATE_FW})
elseif(LIBLORA_FFT_BACKEND STREQUAL "fftw3")
    target_include_directories(lora_phy PRIVATE ${FFTW3F_INCLUDE})
    # The planner lock (fft_fftw3.c) needs pthreads.
    find_package(Threads REQUIRED)
    target_link_libraries(lora_phy PUBLIC ${FFTW3F_LIB} Threads::Threads)
endif()
target_link_libraries(lora_phy PUBLIC m)

target_compile_options(lora_phy PRIVATE
    -Wall -Wextra -Wpedantic -Werror
)

add_library(lora_radio STATIC
    radio.c
    radio_backend.c
    radio_loopback.c
    radio_pluto.c
    radio_pluto_channel.c
    radio_pluto_hw.c
    radio_worker.c
)
target_include_directories(lora_radio PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(lora_radio PUBLIC lora_phy)
find_package(Threads REQUIRED)
target_link_libraries(lora_radio PUBLIC Threads::Threads)
if(TARGET styx_hal)
    target_link_libraries(lora_radio PRIVATE styx_hal)
    target_compile_definitions(lora_radio PRIVATE LIBLORA_RADIO_WITH_STYX=1)
endif()
target_compile_options(lora_radio PRIVATE
    -Wall -Wextra -Wpedantic -Werror
)

if(LIBLORA_PROFILE)
    target_compile_definitions(lora_phy PUBLIC LIBLORA_PROFILE)
endif()
