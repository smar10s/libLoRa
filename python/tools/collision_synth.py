"""Synthesize collision runs in the ``collision_capture.py`` format.

Each trial sums two packets of one config at a chosen placement and level
gap. Each packet gets its own crystal offset, which moves its carrier and
its sample clock together. The run directory matches a hardware run, so
``collision_score.py`` scores both the same way. There is no listener;
the run is marked synthetic.

This is the offline side of the collision baseline. The hardware run
measures what an SX1262 and libLoRa do with real radios. This run varies
what the hardware cannot: carrier offsets across the ±30 ppm range, exact
placements, and gaps beyond the bench's power range.

``--preamble`` and ``--sync`` set the frame head; ``--os`` sets samples per
chip (``--os 1`` synthesizes at one sample per chip instead of 2.5 MSPS).

Usage:
    PYTHONPATH=python python python/tools/collision_synth.py \\
        --out /tmp/syn1 --gap 9 --ppm-strong 2.1 --ppm-weak 2.3 --trials 120
    PYTHONPATH=python python python/tools/collision_synth.py \\
        --out /tmp/syn2 --gap 6 --sf 7 --bw 500000 --preamble 16 --sync 0x2B \\
        --os 1 --trials 120
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from liblora.impair import crystal_offset
from liblora.hw.interop import interop_payload
from liblora.mod import encode
from liblora.hw.rak import effective_preamble, packet_seconds

FREQ_HZ = 915_000_000
FS = 2_500_000
SEED = {"strong": 0x5157, "weak": 0x3EA1}  # as collision_capture.py
LEAD_S = 0.15  # silence before the first packet, as the hardware run
# A unit-amplitude packet at the hardware run's int16 scale (~1,000
# counts at the strong sender's level).
SCALE = 1000.0


def write_iq(path: str, x: np.ndarray) -> None:
    out = np.empty(2 * len(x), dtype=np.int16)
    out[0::2] = np.clip(np.round(x.real), -32768, 32767)
    out[1::2] = np.clip(np.round(x.imag), -32768, 32767)
    out.tofile(path)


def _byte(text: str) -> int:
    try:
        value = int(text, 0)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a byte: {text!r}") from exc
    if not 0 <= value <= 0xFF:
        raise argparse.ArgumentTypeError(f"byte out of range: {text!r}")
    return value


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--sf", type=int, default=7)
    ap.add_argument("--bw", type=int, default=125_000, help="Hz")
    ap.add_argument("--cr", type=int, default=1)
    ap.add_argument("--len", type=int, default=8, dest="plen")
    ap.add_argument("--preamble", type=int, default=8,
                    help="preamble symbols (SX126x raises <12 at SF5/6)")
    ap.add_argument("--sync", "--sync-word", dest="sync_word", type=_byte,
                    default=0x12, help="sync byte (default 0x12)")
    ap.add_argument("--os", type=int, default=None,
                    help="samples per chip (default: 2.5 MSPS); 1 is one "
                         "sample per chip")
    ap.add_argument("--gap", type=float, required=True, help="dB")
    ap.add_argument("--ppm-strong", type=float, default=0.0)
    ap.add_argument("--ppm-weak", type=float, default=0.0)
    ap.add_argument("--snr", type=float, default=25.0,
                    help="weak packet's in-band SNR, dB")
    ap.add_argument("--trials", type=int, default=120)
    ap.add_argument("--span", type=float, default=1.2)
    ap.add_argument("--min", type=float, default=None,
                    help="placement range start, symbols (overrides --span)")
    ap.add_argument("--max", type=float, default=None)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)

    N = 1 << args.sf
    bw = float(args.bw)
    if args.os is not None:
        if args.os < 1:
            ap.error("--os must be at least 1")
        fs = bw * args.os
    else:
        fs = float(FS)
    preamble = effective_preamble(args.sf, args.preamble)
    sps = N * fs / bw
    t_pkt = packet_seconds(args.sf, bw, args.cr, args.plen, preamble)
    payload = {r: interop_payload(args.plen, SEED[r]) for r in SEED}
    ppm = {"strong": args.ppm_strong, "weak": args.ppm_weak}
    amp = {"strong": SCALE, "weak": SCALE * 10 ** (-args.gap / 20)}
    wave = {r: crystal_offset(encode(payload[r], args.sf, bw, cr=args.cr,
                                     fs=fs, preamble_len=preamble,
                                     sync_word=args.sync_word),
                              ppm[r], FREQ_HZ, fs)
            for r in SEED}
    # In-band noise: the band is bw of fs, so the total noise power is
    # fs/bw times the in-band power.
    sigma = amp["weak"] / 10 ** (args.snr / 20) * np.sqrt(fs / bw / 2)

    os.makedirs(args.out, exist_ok=True)
    meta = {
        "sf": args.sf, "bw_khz": int(round(args.bw / 1000)), "cr": args.cr,
        "payload_len": args.plen, "preamble": preamble,
        "sync_word": args.sync_word, "freq_hz": FREQ_HZ,
        "fs": int(round(fs)), "packet_s": t_pkt, "synthetic": True,
        "gap_db": args.gap, "snr_db": args.snr,
        "senders": {r: {"serial": f"SYNTH-{r.upper()}", "ppm": ppm[r],
                        "freq_hz": FREQ_HZ,
                        "payload_hex": payload[r].hex().upper()}
                    for r in SEED},
        "listener": None, "argv": argv,
    }
    with open(os.path.join(args.out, "run.json"), "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    span_sym = args.span * t_pkt * bw / N
    lo = -span_sym if args.min is None else args.min
    hi = span_sym if args.max is None else args.max
    plan = [("solo-strong", 0.0), ("solo-weak", 0.0)]
    plan += [("pair", rng.uniform(lo, hi)) for _ in range(args.trials)]
    plan += [("solo-strong", 0.0), ("solo-weak", 0.0)]
    lead = int(LEAD_S * fs)
    with open(os.path.join(args.out, "trials.jsonl"), "w") as log:
        for i, (kind, place) in enumerate(plan):
            starts = {}
            if kind == "solo-strong":
                starts["strong"] = 0.0
            elif kind == "solo-weak":
                starts["weak"] = 0.0
            else:
                starts = {"strong": max(0.0, -place) * sps,
                          "weak": max(0.0, place) * sps}
            # A sub-sample start: whole samples here, the fraction in the
            # first sample's phase is not needed at os = fs/bw.
            starts = {r: lead + s + rng.uniform(0, fs / bw) for r, s in
                      starts.items()}
            n = int(max(s + len(wave[r]) for r, s in starts.items())) + lead
            x = np.zeros(n, np.complex128)
            for r, s in starts.items():
                a = int(round(s))
                x[a:a + len(wave[r])] += amp[r] * wave[r]
            x += sigma * (nrng.standard_normal(n) + 1j * nrng.standard_normal(n))
            name = f"t{i:04d}_{kind}"
            write_iq(os.path.join(args.out, name + ".iq"), x)
            keyed = {r: (s - lead) / fs for r, s in starts.items()}
            log.write(json.dumps({"trial": i, "name": name, "kind": kind,
                                  "delay_s": place * N / bw,
                                  "keyed_s": keyed, "listener": [],
                                  "true_start_s": {r: s / fs for r, s in
                                                   starts.items()}}) + "\n")
    print(f"wrote {len(plan)} trials to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
