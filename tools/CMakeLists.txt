# libLoRa tools.
#
# lora_bench and the host diagnostics have no external dependency.  lora_tx /
# lora_rx need the shesha C client, so they are built only when that target
# exists (the host build, where ../shesha/client/c is present).  On the ARM
# cross-build the device tools are statically linked.

if(NOT CMAKE_CROSSCOMPILING)
    # Replay a capture through the C streaming receiver (host).
    add_executable(lora_stream_file lora_stream_file.c)
    target_link_libraries(lora_stream_file PRIVATE lora_phy m)
    target_compile_options(lora_stream_file PRIVATE
        -Wall -Wextra -Wpedantic -Werror)
endif()

# On-target detector/decoder benchmark (synthesizes IQ in-process).
add_executable(lora_bench lora_bench.c)
target_link_libraries(lora_bench PRIVATE lora_phy m)
target_compile_options(lora_bench PRIVATE -Wall -Wextra -Wpedantic -Werror)

# AWGN sensitivity sweep (synthesizes IQ + noise in-process).
add_executable(lora_sensitivity lora_sensitivity.c)
target_link_libraries(lora_sensitivity PRIVATE lora_phy m)
target_compile_options(lora_sensitivity PRIVATE -Wall -Wextra -Wpedantic -Werror)

# Streaming detector throughput benchmark (synthesizes IQ in-process).
add_executable(lora_stream_bench lora_stream_bench.c)
target_link_libraries(lora_stream_bench PRIVATE lora_phy m)
target_compile_options(lora_stream_bench PRIVATE -Wall -Wextra -Wpedantic -Werror)

# Interop tools (require the host shesha C client).
if(NOT CMAKE_CROSSCOMPILING AND TARGET shesha_client::shesha_client)
    add_executable(lora_tx lora_tx.c)
    target_link_libraries(lora_tx PRIVATE lora_phy shesha_client::shesha_client m)
    target_compile_options(lora_tx PRIVATE -Wall -Wextra -Wpedantic -Werror)

    add_executable(lora_rx lora_rx.c)
    target_link_libraries(lora_rx PRIVATE lora_phy shesha_client::shesha_client m)
    target_compile_options(lora_rx PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

# On-device tools (require styx HAL; cross-compile only).
if(TARGET styx_hal AND CMAKE_CROSSCOMPILING)
    add_executable(lora_radio_probe lora_radio_probe.c)
    target_link_libraries(lora_radio_probe PRIVATE lora_radio styx_hal m)
    target_compile_options(lora_radio_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

# Device tools link statically: the Pluto rootfs is minimal and not persistent,
# and the cross FFTW3f is static-only.
if(CMAKE_CROSSCOMPILING)
    target_link_options(lora_bench PRIVATE -static)
    target_link_options(lora_sensitivity PRIVATE -static)
    target_link_options(lora_stream_bench PRIVATE -static)
    if(TARGET lora_tx)
        target_link_options(lora_tx PRIVATE -static)
        target_link_options(lora_rx PRIVATE -static)
    endif()
    if(TARGET lora_radio_probe)
        target_link_options(lora_radio_probe PRIVATE -static)
    endif()
endif()
