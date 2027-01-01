#!/usr/bin/env bash
# Run the C test suite as 32-bit ARM code, under user-mode emulation.
#
# The Pluto build compiles NEON loops and a fixed-point read that no host
# build runs.  This script cross-builds the test suite with the Pluto
# toolchain, then runs every test through qemu-arm in Docker.  The golden
# captures are read from the mounted checkout, so fetch them first.
#
# The image is the Pluto build image plus qemu-user.  It is built once, on
# first use, from scripts/arm-test.Dockerfile.
#
# Usage:
#   scripts/test_arm.sh               # build and run every test
#   scripts/test_arm.sh -R test_mod   # pass ctest arguments through
#   scripts/test_arm.sh -j 4          # parallel; the 255 B runs stay serial
#
# The full suite takes about 25 minutes at -j 8 on an Apple-silicon laptop.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_NAME="build-arm-test"
BASE_IMAGE="${LIBLORA_DOCKER_IMAGE:-styx-firmware}"
IMAGE="liblora-arm-test"

if ! command -v docker >/dev/null 2>&1; then
    echo "error: docker not found" >&2
    exit 1
fi
if ! docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
    echo "error: Docker image '$BASE_IMAGE' not found." >&2
    echo "       Build it from ../shesha as described in ../shesha/README.md:" >&2
    echo "       cd ../shesha && docker build -t styx-firmware -f ./firmware/platforms/styx/firmware/docker/Dockerfile ./firmware/platforms/styx/firmware/docker/" >&2
    exit 1
fi
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    docker build -q -t "$IMAGE" --build-arg BASE="$BASE_IMAGE" \
        -f "$SCRIPT_DIR/arm-test.Dockerfile" "$SCRIPT_DIR" >/dev/null
fi

DOCKER=(docker run --rm -v "$PROJECT_DIR:/src" -w /src
        -e QEMU_LD_PREFIX=/usr/arm-linux-gnueabihf "$IMAGE")

# Tools are off: they need the shesha client or the styx HAL, and the
# emulator only runs the test suite.  Force profile and sanitizer flags off so
# a reused build directory cannot carry stale values from another build.
"${DOCKER[@]}" cmake -B "/src/$BUILD_NAME" -S /src \
    -DCMAKE_TOOLCHAIN_FILE=/src/cmake/toolchain-arm-pluto.cmake \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CROSSCOMPILING_EMULATOR=qemu-arm \
    -DLIBLORA_BUILD_TESTS=ON -DLIBLORA_BUILD_TOOLS=OFF \
    -DLIBLORA_BUILD_EXAMPLES=OFF \
    -DLIBLORA_PROFILE=OFF -DLIBLORA_SANITIZERS=OFF -DLIBLORA_TSAN=OFF \
    >/dev/null
"${DOCKER[@]}" cmake --build "/src/$BUILD_NAME" --parallel >/dev/null
"${DOCKER[@]}" ctest --test-dir "/src/$BUILD_NAME" --output-on-failure \
    --timeout 7200 "$@"
