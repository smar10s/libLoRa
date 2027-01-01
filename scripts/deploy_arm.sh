#!/usr/bin/env bash
# Deploy the ARM libLoRa tools to the Pluto and run lora_bench on-target.
#
# Usage:
#   scripts/deploy_arm.sh [lora_bench args...]
#   scripts/deploy_arm.sh --all --plen 255 --cores both
#
# Environment:
#   PLUTO_HOST  Pluto's address, or user@host (default 192.168.2.1)
#   PLUTO_USER  SSH user, ignored when PLUTO_HOST has user@ (default root)
#   PLUTO_PASS  SSH password (default analog)
#   BENCH_BIN   Binary to deploy (default build-arm/tools/lora_bench)
#
# The daemon competes with the benchmark for the two Cortex-A9 cores, so it is
# stopped before the run (set KEEP_DAEMON=1 to leave it running).  Restart it
# with `cd ../shesha && make run`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${BENCH_BIN:-$PROJECT_DIR/build-arm/tools/lora_bench}"

PLUTO_HOST="${PLUTO_HOST:-192.168.2.1}"
PLUTO_USER="${PLUTO_USER:-root}"
PLUTO_PASS="${PLUTO_PASS:-analog}"
if [[ "$PLUTO_HOST" == *@* ]]; then
    PLUTO_TARGET="$PLUTO_HOST"
else
    PLUTO_TARGET="${PLUTO_USER}@${PLUTO_HOST}"
fi
SSH=(sshpass -p "$PLUTO_PASS" ssh -o StrictHostKeyChecking=no
     -o UserKnownHostsFile=/dev/null -o ConnectTimeout=8)
SCP=(sshpass -p "$PLUTO_PASS" scp -O -o StrictHostKeyChecking=no
     -o UserKnownHostsFile=/dev/null)

if ! command -v sshpass >/dev/null 2>&1; then
    echo "error: sshpass required (brew install sshpass)" >&2
    exit 1
fi
if [ ! -f "$BIN" ]; then
    echo "error: $BIN not found; run scripts/build_arm.sh first" >&2
    exit 1
fi

"${SCP[@]}" "$BIN" "$PLUTO_TARGET:/tmp/lora_bench"
"${SSH[@]}" "$PLUTO_TARGET" "chmod +x /tmp/lora_bench"

if [ "${KEEP_DAEMON:-0}" != "1" ]; then
    "${SSH[@]}" "$PLUTO_TARGET" "killall shesha-daemon 2>/dev/null || true"
fi

# The Pluto runs BusyBox sh, not bash.  Quote each argument in POSIX single
# quotes so the remote shell passes it through unchanged.
remote_cmd='/tmp/lora_bench'
for arg in "$@"; do
    q=$(printf '%s' "$arg" | sed "s/'/'\\\\''/g")
    remote_cmd+=" '$q'"
done
"${SSH[@]}" "$PLUTO_TARGET" "$remote_cmd"
