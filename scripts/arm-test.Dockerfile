# The Pluto cross-build image plus a user-mode ARM emulator, for running the
# C test suite as 32-bit ARM code.  Built by scripts/test_arm.sh.
ARG BASE=styx-firmware
FROM ${BASE}
RUN apt-get update \
    && apt-get install -y --no-install-recommends qemu-user \
    && rm -rf /var/lib/apt/lists/*
