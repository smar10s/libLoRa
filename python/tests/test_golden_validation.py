"""Every golden sidecar records a hardware SX1262 decode of that file.

D2 makes the validation block part of what a golden is. This guards that rule;
without it a sidecar could lose its block and still pass every decode gate.
"""

import json
import math
from datetime import datetime
from pathlib import Path

from tests.vector_util import require_captures

_METHOD = "pluto_styx_replay_to_rak"
_REQUIRED = {
    "time",
    "method",
    "tx_atten_db",
    "attempt",
    "rx_rssi",
    "rx_snr",
    "payload_len",
}


def test_every_golden_has_hardware_validation():
    problems = []
    for iq_path in require_captures():
        sidecar = Path(iq_path).with_suffix(".json")
        if not sidecar.exists():
            problems.append(f"{sidecar.name}: missing sidecar")
            continue
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        validation = meta.get("validation")
        if not isinstance(validation, dict):
            problems.append(f"{sidecar.name}: no validation block")
            continue
        if validation.get("method") != _METHOD:
            problems.append(
                f"{sidecar.name}: method {validation.get('method')!r} "
                f"!= {_METHOD!r}"
            )
        missing = _REQUIRED - validation.keys()
        if missing:
            problems.append(
                f"{sidecar.name}: validation missing {sorted(missing)}"
            )
        if validation.get("payload_len") != meta.get("payload_len"):
            problems.append(
                f"{sidecar.name}: validation payload_len "
                f"{validation.get('payload_len')!r} "
                f"!= {meta.get('payload_len')!r}"
            )
        if not isinstance(validation.get("attempt"), int) or validation["attempt"] < 1:
            problems.append(
                f"{sidecar.name}: attempt {validation.get('attempt')!r} "
                f"is not a positive integer"
            )
        rssi = validation.get("rx_rssi")
        if not isinstance(rssi, (int, float)) or not math.isfinite(rssi) or not -150 <= rssi <= 0:
            problems.append(f"{sidecar.name}: rx_rssi {rssi!r} out of range")
        snr = validation.get("rx_snr")
        if not isinstance(snr, (int, float)) or not math.isfinite(snr) or not -40 <= snr <= 40:
            problems.append(f"{sidecar.name}: rx_snr {snr!r} out of range")
        atten = validation.get("tx_atten_db")
        if not isinstance(atten, (int, float)) or not math.isfinite(atten) or atten > 0:
            problems.append(f"{sidecar.name}: tx_atten_db {atten!r} invalid")
        try:
            datetime.strptime(str(validation.get("time")), "%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            problems.append(
                f"{sidecar.name}: time {validation.get('time')!r} malformed"
            )
    assert not problems, "\n".join(problems)
