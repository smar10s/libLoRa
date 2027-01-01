# Provenance and Methodology

This document records how libLoRa's implementation and its constants were
derived, and what evidence backs them. It exists so the derivation can be
audited and rerun, not just asserted.

## Summary

libLoRa is an independent implementation of the LoRa PHY. Its behaviour is
established from a hardware capture set this project produced: a RAK11300
(Semtech SX1262) transmits and an ADALM-Pluto software-defined radio
receives. The 204 release vectors are then replayed through the Pluto's
digital-to-analog converter (DAC) and decoded by an SX1262 before
they are accepted. A separate derivation corpus, captured on the same hardware,
is used by committed solvers to recover the coding maps.

The chain is:

1. **Captures** — hardware ground truth.
2. **Solvers** — standalone tools that read raw bins and solve the maps.
3. **Python** — the readable reference and the oracle for the recovered
   behaviour.
4. **C** — the derived artifact, validated against the same vectors, Python's
   contract, and hardware interop.

The Semtech SX1261/2 datasheet is the other source for parameters no capture
observes, such as the time-on-air formula. Published theory supplies the AWGN
bound; see "Signal processing".

The project is released under the **MIT** licence (see `LICENSE`). The licence
covers the source code, documentation, `docs/data`, capture sidecars,
manifests, and published capture and release assets.

## The evidence base

### Release vectors

`captures/passing/` holds the 204 golden-vector sidecars (`.json`), including
every `validation` block. The IQ half (`.iq`, about 4 GB) is published as
release assets of the `captures-v1` release. `scripts/fetch_captures.py`
fetches it.
`captures/MANIFEST.sha256` pins the bytes the sidecars describe.

- **Capture:** a RAK11300 (SX1262) transmits; an ADALM-Pluto running the
  StyxSDR/shesha bitstream receives. 2.5 MSPS, 12-bit, DC-centred IQ.
- **Validation:** each vector is replayed through the Pluto DAC and decoded by
  a real SX1262 receiver. The resulting `validation` block
  (`method: pluto_styx_replay_to_rak`) is recorded in the sidecar. 204/204
  carry one.

### Derivation corpus

A second capture set isolates the coding stages. Most of it is at spreading
factor 7 and 125 kHz bandwidth (SF7/BW125). It is
not replay-validated; its purpose is to expose the maps. The maps are then
pinned by the 204 release vectors and by hardware interop.

| Set | Count | Contents |
|---|---|---|
| header | 16 | lengths `1,2,4,8,16,32,64,128` and `3,5,7,255`; coding rates CR2–CR4 (4/6–4/8) at length 4; one CRC-off case |
| payload | 136 | CRC off; zero baseline, single-bit and single-nibble deltas, `pattern`/`ff`/`ramp`, lengths `1,2,3,4,5,8,16,32`; CR1–CR4 |
| crc | 136 | the payload set again, CRC on |
| crcpoly | 18 | three-byte CRC probes |
| ldro | 120 | 24 each: three native low-data-rate optimization (LDRO) configs and two non-LDRO controls |

The CRC solver checks 169 CRC-on rows: 136 payload, 18 probes, 15 header.
Each sidecar records its measured clock offset (+17.8 to +19.0 ppm).

The extracted symbol bins of the whole corpus ship as
`docs/data/derivation/bins.jsonl` (240 KB). Every solver runs on them with no
hardware and no raw IQ. The raw corpus (about 5.0 GB) is a release asset of the
`captures-v2` release. Its sidecars and `captures/derivation/MANIFEST.sha256`
stay tracked. `scripts/fetch_captures.py --set derivation` fetches and
verifies it. The 255 B goldens also yield the whitening sequence on their own.

## Methodology

For each PHY detail the project follows the same procedure:

1. **Design a capture set** that isolates the detail, such as one-bit payload
   deltas or known header fields.
2. **Solve** the detail from raw symbol bins. A solver searches a candidate
   space and must find exactly one fit.
3. **Implement** it in the Python reference, then the C library.
4. **Validate** it against the 204-vector gate and, for the encoder, against a
   real SX1262 receiver (Pluto TX → RAK RX).

The solvers are the evidence, so they do not import `liblora.common`,
`liblora.mod`, or `liblora.demod`. The bin extractor uses `liblora.acquire`
for acquisition only (detection, frame start, decimation). It dechirps with its
own fold and FFT. Later solvers use only earlier solver output. Shared
helpers live in `python/tools/derivation.py`. `python/tests/test_derivation.py`
runs every solver on the shipped bins and compares each result with the
library.

## What the captures establish

| Detail | Evidence | Pinned by |
|---|---|---|
| Gray map | payload deltas: of three candidate bin maps, only `x ^ (x >> 1)` keeps every one-bit change to one bit per symbol | `derive_block_code.py`; `test_derivation.py` |
| Hamming(4+cr, 4) generator | single-bit deltas in the payload corpus; each CR solved from its own deltas | `derive_block_code.py`; 204-vector gate; C suite |
| Diagonal interleaver | the same deltas; one affine rule out of every candidate fits at widths 5, 7 and 9–12; widths 6 and 8 follow the same rule | `derive_block_code.py`, `derive_ldro.py`; encoder symbol gate |
| Reduced-rate header block | 16 header captures: bit 0 zero and bit 1 parity in 16/16; unique interleaver rule at width 5 | `derive_header_checksum.py`; 204-vector gate |
| Header checksum (12→5 GF(2)) | 16 header captures, rank 13 with a constant term, so fully determined | `derive_header_checksum.py`; 16/16; 204-vector gate |
| CRC-16 convention | one-bit probes give the polynomial columns; zero message gives the initial value; 169 CRC-on captures check it | `derive_crc.py`; 169/169; 204-vector gate |
| Whitening register | raw payload nibbles XOR known payload, 169 captures; the byte-to-byte map is solved and regenerates all 255 bytes | `derive_whitening.py`; `test_whitening_derived_from_capture` (long) |
| LDRO layout | native configs SF11/BW125, SF12/BW125, SF12/BW250, with non-LDRO controls | `derive_ldro.py`; 204-vector gate |
| Symbol count / time on air | observed symbol counts; the SX1261/2 datasheet supplies the formula (Rev 1.2, §6.1.4) | `test_total_symbol_count_known_values` (`python/tests/test_common.py`); `test_total_symbol_count` and `test_tool_time_on_air` (`test/test_demod.c`) |
| Frame geometry, SF5/6 layout | the goldens and the SF5/6 discovery captures | `docs/lora-phy.md#frame-geometry`; "SF5/6 layout" below |
| Sync word | sync-chirp bins and the zero-nibble preamble sweep | `docs/lora-phy.md#sync-word`; `docs/data/phy/sync-word-2026-12-11.json`; `docs/data/phy/sync-word-zero-preamble-2026-12-16.json` |

## Coding-layer derivation

The coding layer is every map between payload bytes and symbol values. A
capture shows only the final symbols. Decoding with the shipped decoder would
be circular, so the corpus isolates each map:

| Capture design | What it isolates |
|---|---|
| CRC-off and CRC-on twins of one payload | the payload chain, then the CRC |
| payloads one bit or one nibble apart | bit order, interleaver, block edges; whitening cancels in the difference |
| headers with known length, CR, CRC flag | the header checksum, the only unknown header field |
| LDRO and non-LDRO configs at one SF | the LDRO layout (the radio cannot force LDRO off) |

The checksum depends only on the twelve known header bits. So header captures
alone cannot also solve the block code; payload data solves that first.

`python/tools/extract_derivation_bins.py` writes the shipped bins. It calls
no coding-layer code. Its first eight bins match the encoder in 16/16 header
captures. Its payload bins match except the final-block filler (D5).

### Bin-to-value map

A one-bit payload change should move one bit per changed symbol. Three maps
were tried on every payload delta, counting symbols that move more than one bit:

| Map | Multi-bit symbols |
|---|---|
| identity | 215 |
| `x ^ (x >> 1)` | **0** |
| prefix XOR (its inverse) | 180 |

So the transmitter Gray-codes each value. Every later solver uses this map.

### Block code

`python/tools/derive_block_code.py` reads zero-baseline and one-nibble deltas.
Nibbles whose deltas start in the same symbol share a block. At SF7 a block
holds seven nibbles over `cr + 4` symbols. The symbols one data bit changes
form its codeword. Codeword bit `r = 0` is transmitted first.

| CR | codeword bits | generator rows (`r` set) | verified deltas |
|---|---|---|---|
| CR1 | 5 | `{0,4} {1,4} {2,4} {3,4}` | 22/22 |
| CR2 | 6 | `{0,4} {1,4,5} {2,4,5} {3,5}` | 22/22 |
| CR3 | 7 | `{0,4,6} {1,4,5,6} {2,4,5} {3,5,6}` | 22/22 |
| CR4 | 8 | `{0,4,6,7} {1,4,5,6} {2,4,5,7} {3,5,6,7}` | 22/22 |

Each CR is solved from its own deltas. CR1 adds one overall parity bit. CR2
and CR3 turn out to be the CR4 rows truncated.

### Interleaver

Each delta gives cells of (codeword `q`, codeword bit `r`, symbol bit `k`).
`n` is the number of codewords per block. The solver tries every affine rule
`k = (a·q + b·r + c) mod n`. A rule survives only if it reproduces every
delta. One rule fits at every CR, over 20–36 distinct cells each:

```
codeword q bit r -> symbol r, integer bit (q - r) mod n
```

The same rule fits the header block (`n = 5`) and every LDRO config
(`n = 9..12`). So the solved widths are 5, 7 and 9–12. Widths 6 and 8 follow
the same rule, and the encoder symbol gate checks it at every SF.

### Header block

`python/tools/derive_header_checksum.py` reads the eight header symbols. It
uses the Gray map and the CR4 code. In 16/16 captures, symbol bit 0 is zero.
Bit 1 is the parity of the five data bits, which sit in bits 2–6. The solver then tries every width-5 interleaver rule. Exactly one decodes every
header to valid CR4 codewords. Under it, the first three nibbles match the
sidecar's length, CR, and CRC flag. That rule is `(q - r) mod 5`. So the
width is the block's codeword count, not the SF.

### Header checksum

The checksum sits in nibbles 3 and 4. The solver fits an affine GF(2) map from the
twelve header bits to the five checksum bits. The captures have rank 13 with a
constant term, so the map is fully determined. The constant is zero. Bit 11
is the length MSB; bit 0 is the CRC flag:

```
chk[0] = 000100101111
chk[1] = 001001010111
chk[2] = 010010011010
chk[3] = 100011100001
chk[4] = 111100000000
```

The map reproduces **16/16** captures.

### CRC-16

The CRC nibbles are sent unwhitened, so the solved code reads them directly.
`python/tools/derive_crc.py` assumes no CRC model. It measures the convention
from three-byte probes:

| Probe | Result | Conclusion |
|---|---|---|
| all-zero message | CRC 0 | initial value 0 (the register is linear) |
| `[m,0,0]`, one bit set | `0x1021`, `0x2042`, … `0x9188` | polynomial `0x1021`, MSB-first; columns are its register shifts |
| `[0,x,0]` | `x<<8` | the second-last byte skips the register, XORed into the high half |
| `[0,0,1]` | 1 | the last byte skips the register, XORed into the low half |

A payload under two bytes contributes the bytes it has. A one-byte payload's
CRC is that byte. The convention reproduces **169/169** CRC-on captures.

### Whitening

`python/tools/derive_whitening.py` XORs raw payload nibbles with the known
payload. All 169 CRC-on captures give agreeing prefixes. The 255-byte header
capture covers every byte. The CRC nibbles match the plaintext CRC, so the CRC
is not whitened. The fitted byte-to-byte map shifts left one bit. It feeds the
parity of bits `0xB8` into bit 0. From seed `0xFF` it regenerates all 255
bytes.

### LDRO

`python/tools/derive_ldro.py` measures each config separately:

| Config | header payload nibbles | reduced layout | data bits | rule |
|---|---|---|---|---|
| SF11/BW125 | 4 | yes | 9 | `(q - r) mod 9` |
| SF12/BW125 | 5 | yes | 10 | `(q - r) mod 10` |
| SF12/BW250 | 5 | yes | 10 | `(q - r) mod 10` |
| SF11/BW250 (control) | 4 | no | 11 | `(q - r) mod 11` |
| SF12/BW500 (control) | 5 | no | 12 | `(q - r) mod 12` |

A nibble whose delta touches only the first eight symbols rides in the header
block. There are `sf - 7` of them. In each native config, payload value bit 0
is zero. Bit 1 is the parity of the `sf - 2` bits above it. The controls fail
this test, which is the flag's effect. At SF12, one-nibble deltas leave two
interleaver rules; the sequential payload leaves one. Deltas span two blocks
at most.

### SF5/6 layout

The SF5/6 frame layout comes from 36 discovery captures. They cover four
SF5/6 configs at BW125 and BW500, with nine payloads each. The sidecars are in
`captures/sf56-discovery/`. The IQ is a release asset of the `captures-v2`
release. Per-capture bins and header decodes are frozen in
`docs/data/phy/sf56-discovery.jsonl`. Each field can be re-derived from the
IQ. The header checksum validates in 36/36 captures and
in all 54 SF5/6 goldens. The layout is in `docs/lora-phy.md#frame-geometry`.

## Signal processing

The receiver's algorithms are this project's own and are documented with
their evidence. Detection, the joint timing and carrier estimate, the read
pin, and clock tracking are in `ARCHITECTURE.md` and `docs/decisions.md`.
Each was tuned against these captures and the synthetic clock gate. Dechirp
and FFT argmax are the textbook demodulator for chirp spread spectrum.

The AWGN sensitivity bound reimplements the non-coherent orthogonal detection
model from published theory; no code is copied. Sources:

- T. Elshabrawy and J. Robert, "Closed-Form Approximation of LoRa Modulation
  BER Performance," *IEEE Communications Letters* 22(9), 1778–1781 (2018).
- O. Afisiadis, M. Cotting, A. Burg, and A. Balatsoukas-Stimming, "On the
  Error Rate of the LoRa Modulation With Interference," *IEEE Transactions on
  Wireless Communications* 19(2), 1292–1304 (2020).

## Limits and non-derivables

- **Final-block filler.** Not a function of the payload; the decoder never
  reads it. The encoder zero-pads; it does not reproduce the SX1262's filler
  (D5).
- **Implicit-header mode.** No five-nibble header; out of the declared
  envelope.
- **SX1262 internal intermediates.** Not observable, so no bit-exact stage gate
  is possible. Interop is the stronger check.
- **Datasheet parameters.** Cited from SX1261/2 Rev 1.2, not derived: time on
  air (§6.1.4), the LDRO recommendation (§6.1.1.4), and preamble length
  (§6.1.1.1). The ±30 ppm crystal figure is §3.4 (Crystal Specifications).
  The drift bound is §4.1.2. The datasheet is not redistributed.
- **Coverage.** The block code and checksum are solved at SF7 only.

## Reproduce

With no hardware, every solver runs on the shipped bins:

```bash
PYTHONPATH=python python python/tools/derive_block_code.py
PYTHONPATH=python python python/tools/derive_header_checksum.py
PYTHONPATH=python python python/tools/derive_crc.py
PYTHONPATH=python python python/tools/derive_ldro.py
PYTHONPATH=python python python/tools/derive_whitening.py
PYTHONPATH=python python -m pytest python/tests/test_derivation.py -q
```

Recapturing the corpus needs the RAK and the Pluto. The RAK must run the
Interop firmware; the capture tool refuses any banner but `INTEROP2`.
Measure the clock offset first with `python/tools/clock_survey.py`:

```bash
CLOCK_PPM=...   # the value clock_survey.py just measured
for SET in header payload crc crcpoly ldro; do
  PYTHONPATH=python python python/tools/capture_derivation.py \
      --clock-ppm "$CLOCK_PPM" --set "$SET"
done
PYTHONPATH=python python python/tools/extract_derivation_bins.py \
    --out docs/data/derivation/bins.jsonl
```

Then run the solvers as above. To re-extract from the published IQ instead,
fetch it first (see "Derivation corpus"). The 204 release vectors and their
sidecars are the ground truth for every gate.

## Dependencies

| Dependency | Licence | Role |
|---|---|---|
| numpy | BSD-3-Clause | signal processing |
| pyserial | BSD-3-Clause | RAK serial control (tools) |
| pytest / pytest-xdist / pytest-timeout | MIT | tests (dev only) |
| shesha ([smar10s/shesha](https://github.com/smar10s/shesha)) | MIT, with GPL-2.0-or-later components: FFTW-linked daemon and Wireshark OUI table | Pluto capture/TX (optional `pluto` extra) |
| styxsdr ([smar10s/styxsdr](https://github.com/smar10s/styxsdr)) | MIT | Styx HAL and bitstream for Pluto |
| FFTW3 (`libfftw3f`) | GPL-2.0-or-later | C FFT backend on Linux/ARM (linked, not vendored) |
| Accelerate/vDSP | Apple SDK framework | C FFT backend on macOS |
| SX126x-Arduino (`LoRaWan-Arduino.h`) | MIT; Semtech revised BSD for parts | RAK11300 firmware build |
| RPI_PICO_TimerInterrupt | MIT | Dependency of SX126x-Arduino |
| RAKwireless `mbed_rp2040` Arduino core | LGPL-2.1-or-later (Arduino core); Apache-2.0 and other licences (bundled mbed OS) | RAK11300 firmware build |

The optional `pluto` extra installs the shesha client from the pinned commit
archive. The `../shesha` and `../styxsdr` checkouts use the same pins:
`shesha` at `2c34a619b917e2b3e6bae23387a9a14606eac18a` and `styxsdr` at
`deb424730370a6163fc21f8d3223760d341dfe87`.

The project source is MIT. Linux builds link FFTW3, so a distributed binary
linked against FFTW3 is subject to FFTW3's GPL-2.0-or-later terms. No prebuilt
binaries are published.

## Patents

LoRa PHY techniques may be covered by patents (e.g. Semtech). Copyright
provenance work does not address patent risk, and MIT grants no patent licence.
Anyone shipping this code should make their own assessment.

## Licensing

libLoRa is released under the **MIT** licence (see `LICENSE`). The MIT licence
covers the source code, documentation, `docs/data`, capture sidecars,
manifests, and published capture and release assets.
