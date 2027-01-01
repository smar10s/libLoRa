"""Score collision captures through the C streaming receiver.

``collision_score.py`` places each packet and scores the Python batch
receiver. This tool keeps those placements and replaces the libLoRa result
with the C streaming receiver's: ``lora_stream_file`` replays each capture
through the streaming detector and decodes every detection. A decode the
tool marks as the same packet found twice is dropped, as the liblora_radio
backends drop it. The output has the same shape, so ``collision_summary.py``
reads it.

The run sidecar supplies the preamble length and sync set; ``--os N``
rescores at N samples per chip (``--os 1`` is one sample per chip).

Usage:
    PYTHONPATH=python python python/tools/collision_score_c.py \\
        --placements docs/data/collisions/2026-12-17 \\
        --out /tmp/c-scored captures/collisions/c1_s7_w4 ...
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))

from collision_score import (decimate_to_os, load_iq, save_iq,  # noqa: E402
                             sync_words_from_meta)

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
TOOL = os.path.join(_REPO, "build", "tools", "lora_stream_file")
HEX = re.compile(r"hex=([0-9A-F]+)")
# A decode the receiver marks as the same packet found twice.
SAME = " same=1"


def tool_args(meta: dict, base: str) -> list[str]:
    """The ``lora_stream_file`` command for a run's sync set."""
    args = [TOOL, "--iq", base]
    words = sync_words_from_meta(meta)
    if words != (0x12,):
        args += ["--sync", ",".join(f"0x{w:02X}" for w in words)]
    return args


def decode(iq: str, meta: dict, tmp: str,
           target_os: int | None = None) -> list[str]:
    """Payloads the C streaming receiver decodes from one capture."""
    base = os.path.join(tmp, os.path.basename(iq))
    fs = meta["fs"]
    bw = meta["bw_khz"] * 1000.0
    if target_os is None:
        if not os.path.exists(base):
            os.symlink(os.path.abspath(iq), base)
        fs_score = fs
    else:
        iq_dec, fs_score = decimate_to_os(load_iq(iq), fs, bw, target_os)
        save_iq(base, iq_dec)
    side = {"sf": meta["sf"], "bw_khz": meta["bw_khz"], "cr": meta["cr"],
            "sample_rate_hz": int(round(fs_score)), "freq_hz": meta["freq_hz"],
            "payload_hex": meta["senders"]["strong"]["payload_hex"],
            "payload_len": meta["payload_len"]}
    with open(base[:-3] + ".json", "w") as f:
        json.dump(side, f)
    out = subprocess.run(tool_args(meta, base), capture_output=True, text=True,
                         check=True).stdout
    return [h for line in out.splitlines() if SAME not in line
            for h in HEX.findall(line)]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--placements", required=True,
                    help="directory of <run>/scored.jsonl with placements")
    ap.add_argument("--out", required=True)
    ap.add_argument("--os", dest="score_os", type=int, default=None,
                    help="rescore at this many samples per chip")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args(argv)
    for run in args.runs:
        name = os.path.basename(os.path.normpath(run))
        with open(os.path.join(run, "run.json")) as f:
            meta = json.load(f)
        with open(os.path.join(run, "trials.jsonl")) as f:
            names = {t["trial"]: t["name"] for t in map(json.loads, f)}
        with open(os.path.join(args.placements, name, "scored.jsonl")) as f:
            rows = [json.loads(x) for x in f]
        hexes = {r: meta["senders"][r]["payload_hex"] for r in meta["senders"]}
        with tempfile.TemporaryDirectory() as tmp, \
                ThreadPoolExecutor(args.workers) as ex:
            got = list(ex.map(
                lambda r: decode(os.path.join(run, names[r["trial"]] + ".iq"),
                                 meta, tmp, args.score_os), rows))
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
        with open(os.path.join(args.out, name, "scored.jsonl"), "w") as f:
            for r, g in zip(rows, got):
                roles = list(r["liblora"])
                r["liblora"] = {k: hexes[k] in g for k in roles}
                r["liblora_count"] = {k: g.count(hexes[k]) for k in roles}
                r["liblora_other"] = [h for h in g if h not in hexes.values()]
                f.write(json.dumps(r) + "\n")
        print(f"{name}: {len(rows)} trials", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
