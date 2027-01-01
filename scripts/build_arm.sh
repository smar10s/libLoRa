#!/usr/bin/env bash
# Cross-build libLoRa for the ADALM-Pluto (Zynq-7010, Cortex-A9 + NEON).
#
# Runs CMake inside a Docker image that provides the arm-linux-gnueabihf
# toolchain and a NEON-enabled static FFTW3f.  Defaults to the `styx-firmware`
# image from ../shesha; override with LIBLORA_DOCKER_IMAGE.
#
# Usage:
#   scripts/build_arm.sh          # configure + build into build-arm/
#   scripts/build_arm.sh clean    # remove build-arm/ first
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$PROJECT_DIR/build-arm}"
case "$BUILD_DIR" in
    /*) ;;
    *) BUILD_DIR="$PROJECT_DIR/$BUILD_DIR" ;;
esac
case "$BUILD_DIR" in
    "$PROJECT_DIR"/*) ;;
    *)
        echo "error: BUILD_DIR must be inside $PROJECT_DIR (got $BUILD_DIR)" >&2
        exit 1
        ;;
esac
BUILD_REL="${BUILD_DIR#"$PROJECT_DIR"/}"
case "/$BUILD_REL/" in
    */../*)
        echo "error: BUILD_DIR must not contain '..' (got $BUILD_DIR)" >&2
        exit 1
        ;;
esac
if [ -z "$BUILD_REL" ]; then
    echo "error: BUILD_DIR must not be the project root" >&2
    exit 1
fi
BUILD_CONT="/src/$BUILD_REL"
IMAGE="${LIBLORA_DOCKER_IMAGE:-styx-firmware}"
TOOLCHAIN="/src/cmake/toolchain-arm-pluto.cmake"
STYXSDR_DIR="${LIBLORA_STYXSDR_DIR:-$PROJECT_DIR/../styxsdr}"

# Mount the project and (if present) the styxsdr tree for on-device tools.
DOCKER=(docker run --rm -v "$PROJECT_DIR:/src")
if [ -d "$STYXSDR_DIR/firmware/src" ]; then
    DOCKER+=(-v "$STYXSDR_DIR:/styxsdr")
fi

if ! command -v docker >/dev/null 2>&1; then
    echo "error: docker not found" >&2
    exit 1
fi
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "error: Docker image '$IMAGE' not found." >&2
    echo "       Build it from ../shesha as described in ../shesha/README.md:" >&2
    echo "       cd ../shesha && docker build -t styx-firmware -f ./firmware/platforms/styx/firmware/docker/Dockerfile ./firmware/platforms/styx/firmware/docker/" >&2
    echo "       Or set LIBLORA_DOCKER_IMAGE to an image providing the" >&2
    echo "       arm-linux-gnueabihf toolchain + a static FFTW3f." >&2
    exit 1
fi

if [ "${1:-}" = "clean" ]; then
    rm -rf "$BUILD_DIR"
fi

# Tests are off: they need the golden captures, which do not belong on target.
# Set the flag explicitly so a reused build directory cannot keep a stale value.
PROFILE_FLAG="-DLIBLORA_PROFILE=OFF"
if [ "${LIBLORA_PROFILE:-0}" = "1" ]; then
    PROFILE_FLAG="-DLIBLORA_PROFILE=ON"
fi

# Point CMake at the styx HAL if the mount exists inside the container.
CMAKE_FLAGS=(-DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" -DCMAKE_BUILD_TYPE=Release
             -DLIBLORA_BUILD_TESTS=OFF "$PROFILE_FLAG")
if [ -d "$STYXSDR_DIR/firmware/src" ]; then
    CMAKE_FLAGS+=("-DLIBLORA_STYX_HAL_DIR=/styxsdr/firmware/src")
fi

"${DOCKER[@]}" "$IMAGE" \
    cmake -B "$BUILD_CONT" -S /src "${CMAKE_FLAGS[@]}"
"${DOCKER[@]}" "$IMAGE" \
    cmake --build "$BUILD_CONT" --parallel

echo
echo "ARM binaries in $BUILD_REL/tools/:"
ls -1 "$BUILD_DIR/tools/" 2>/dev/null | sed 's/^/  /'
file "$BUILD_DIR/tools/lora_bench" 2>/dev/null || true
