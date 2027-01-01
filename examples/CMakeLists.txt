# liblora_radio examples.  These use only the public radio API.

add_executable(radio_tx radio_tx.c)
target_link_libraries(radio_tx PRIVATE lora_radio m)
target_compile_options(radio_tx PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_executable(radio_rx radio_rx.c)
target_link_libraries(radio_rx PRIVATE lora_radio m)
target_compile_options(radio_rx PRIVATE -Wall -Wextra -Wpedantic -Werror)

if(CMAKE_CROSSCOMPILING)
    target_link_options(radio_tx PRIVATE -static)
    target_link_options(radio_rx PRIVATE -static)
endif()
