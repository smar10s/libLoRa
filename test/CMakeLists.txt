# libLoRa test suite

add_library(test_util STATIC test_util.c)
target_include_directories(test_util PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(test_util PUBLIC lora_phy)

macro(add_lora_test name)
    add_executable(${name} ${name}.c)
    target_link_libraries(${name} PRIVATE test_util lora_phy)
    target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(
        NAME ${name}
        COMMAND ${name}
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    )
endmacro()

add_lora_test(test_common)
# The --sync option parser is shared by the receiver tools.
target_include_directories(test_common PRIVATE ${PROJECT_SOURCE_DIR}/tools)
add_lora_test(test_fft)
add_lora_test(test_mod)
add_lora_test(test_demod)
# The time-on-air helper is shared with the benchmark tools.
target_include_directories(test_demod PRIVATE ${PROJECT_SOURCE_DIR}/tools)
add_lora_test(test_acquire)
add_lora_test(test_acquire_decode)
add_lora_test(test_frame_head)
add_executable(test_radio test_radio.c)
target_link_libraries(test_radio PRIVATE test_util lora_radio)
target_compile_options(test_radio PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME test_radio COMMAND test_radio WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
add_lora_test(test_detector)
add_lora_test(test_stream)
add_lora_test(test_stream_window)

find_package(Threads REQUIRED)
add_lora_test(test_threads)
target_link_libraries(test_threads PRIVATE Threads::Threads)

# Encoder symbol gate vs capture-derived golden symbols.
add_lora_test(test_symbols)
target_compile_definitions(test_symbols PRIVATE
    SYMBOLS_DIR="${PROJECT_SOURCE_DIR}/test/vectors/symbols"
)

# Decoder acquisition gate vs the short golden IQ vectors.
add_lora_test(test_acquire_vectors)
target_compile_definitions(test_acquire_vectors PRIVATE
    CAPTURES_DIR="${PROJECT_SOURCE_DIR}/captures/passing"
    ONLY_LONG=0
)

# Decoder acquisition gate vs the long (255 B) golden IQ vectors.
add_executable(test_acquire_long test_acquire_vectors.c)
target_link_libraries(test_acquire_long PRIVATE test_util lora_phy)
target_compile_options(test_acquire_long PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_compile_definitions(test_acquire_long PRIVATE
    CAPTURES_DIR="${PROJECT_SOURCE_DIR}/captures/passing"
    ONLY_LONG=1
)
add_test(NAME test_acquire_long COMMAND test_acquire_long
         WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})

# Decoder gate vs one-sample-per-chip captures: SX1262 packets received at
# the bandwidth rate, at preambles 8 and 16.  Each must decode from its first
# detection (D7, D11).
add_executable(test_acquire_one_sps test_acquire_vectors.c)
target_link_libraries(test_acquire_one_sps PRIVATE test_util lora_phy)
target_compile_options(test_acquire_one_sps PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_compile_definitions(test_acquire_one_sps PRIVATE
    CAPTURES_DIR="${PROJECT_SOURCE_DIR}/captures/one-sps"
    ALL_LENGTHS=1
    FIRST_DETECTION=1
)
add_test(NAME test_acquire_one_sps COMMAND test_acquire_one_sps
         WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})

# Internal-unit tests.  Unlike the suite above, these may include src/
# headers and call library-internal hooks.  They test mechanics the public
# API cannot reach quickly; the golden-vector gates stay public-only.
macro(add_lora_internal_test name)
    add_executable(${name} internal/${name}.c)
    target_link_libraries(${name} PRIVATE test_util lora_phy)
    target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME ${name} COMMAND ${name}
             WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(${name} PROPERTIES LABELS internal)
endmacro()

add_lora_internal_test(test_stream_wrap)
add_lora_internal_test(test_acquire_dechirp)
add_lora_internal_test(test_thread_cache)
target_link_libraries(test_thread_cache PRIVATE Threads::Threads)
add_lora_internal_test(test_radio_pump)
target_link_libraries(test_radio_pump PRIVATE lora_radio)
add_lora_internal_test(test_radio_worker)
target_link_libraries(test_radio_worker PRIVATE lora_radio Threads::Threads)
add_lora_internal_test(test_radio_channel)
target_link_libraries(test_radio_channel PRIVATE lora_radio)

# Golden captures through the shipped receive path: channel engine, streaming
# detector, and decode worker.  Short set and 255 B set.
add_lora_internal_test(test_radio_goldens)
target_link_libraries(test_radio_goldens PRIVATE lora_radio Threads::Threads)
target_compile_definitions(test_radio_goldens PRIVATE
    CAPTURES_DIR="${PROJECT_SOURCE_DIR}/captures/passing" ONLY_LONG=0)
add_executable(test_radio_goldens_long internal/test_radio_goldens.c)
target_link_libraries(test_radio_goldens_long PRIVATE test_util lora_phy
    lora_radio Threads::Threads)
target_include_directories(test_radio_goldens_long PRIVATE
    ${PROJECT_SOURCE_DIR}/src)
target_compile_options(test_radio_goldens_long PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
target_compile_definitions(test_radio_goldens_long PRIVATE
    CAPTURES_DIR="${PROJECT_SOURCE_DIR}/captures/passing" ONLY_LONG=1)
add_test(NAME test_radio_goldens_long COMMAND test_radio_goldens_long
         WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(test_radio_goldens_long PROPERTIES LABELS internal)

# The 255 B golden runs hold a whole long capture in memory.  Run them alone,
# so a parallel ctest stays inside a small container's memory.
set_tests_properties(test_acquire_long test_radio_goldens_long PROPERTIES
    RUN_SERIAL TRUE)
