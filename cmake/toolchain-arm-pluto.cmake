# CMake toolchain: ADALM-Pluto (Zynq-7010, dual Cortex-A9, hard-float + NEON).
#
# Driven by scripts/build_arm.sh, which runs the build inside a Docker image
# that supplies the arm-linux-gnueabihf toolchain and a NEON-enabled static
# FFTW3f (the `styx-firmware` image, or LIBLORA_DOCKER_IMAGE).
#
# The device tools are statically linked (see tools/CMakeLists.txt) so they do
# not depend on the Pluto's minimal, non-persistent rootfs.

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR arm)

set(CMAKE_C_COMPILER arm-linux-gnueabihf-gcc)
set(CMAKE_AR arm-linux-gnueabihf-ar)

# Cortex-A9 with NEON.
set(CMAKE_C_FLAGS_INIT "-mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard")

set(CMAKE_FIND_ROOT_PATH /usr/arm-linux-gnueabihf)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)

# FFTW3 is the only non-libc dependency; force that backend (the cross FFTW3f
# in the image is static, so the on-device tools link it statically).
set(LIBLORA_FFT_BACKEND "fftw3" CACHE STRING "FFT backend" FORCE)
