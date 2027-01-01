# LoRa PHY reference

What the SX1262 puts on the air, as this project measured it. This is the
spec the encoder and decoder implement. Each fact names its evidence. Project
choices built on these facts are in `decisions.md`.

Evidence sources:

| Source | Covers |
|---|---|
| `PROVENANCE.md`, "Coding-layer derivation" | Gray map, block code, interleaver, header block, header checksum, CRC, whitening, low-data-rate optimization (LDRO) |
| `docs/data/derivation/bins.jsonl` | The capture bins the coding-layer solvers read |
| `docs/data/phy/sf56-discovery.jsonl` | SF5/6 preamble, frame layout, header, symbol count |
| `docs/data/phy/sync-word-2026-12-11.json` | Sync-word nibble map |
| `docs/data/phy/sync-word-zero-preamble-2026-12-16.json` | Zero-nibble sync bytes against preamble length |
| `docs/data/read-pin/read-pin-2026-12-21.json`, `docs/data/read-pin/pin-margin-2026-12-16.json` | The read pin and read-timing records |
| SX1261/2 datasheet, Rev 1.2 | Preamble advice, LDRO threshold, time on air |

## Symbols and rates

```
Symbol      = one chirp: an up-sweep across BW with a frequency wrap
SF          = spreading factor (5..12); bits per symbol = SF
N           = 2^SF chips per symbol (32 @ SF5, 4096 @ SF12)
Chip rate   = BW, the bandwidth (125/250/500 kHz)
Symbol time = N / BW (0.256 ms @ SF5/BW125, 32.768 ms @ SF12/BW125)
os          = fs / BW, the samples per chip (2.5 MSPS: 20/10/5)
sps         = N * os, samples per symbol
```

The PHY is sample-rate agnostic, but `fs / BW` must be an integer; otherwise
a symbol is not a whole number of samples and would misalign. The library
rejects a non-integer ratio. The canonical captures are 2.5 MSPS, 12-bit,
DC-centred (`decisions.md` D2).

## Modulation

LoRa uses chirp spread spectrum (CSS). The symbol value (0..N-1) sets the
chirp's starting frequency. Gray
coding is applied before chirp modulation, so a receiver maps each bin `x` to
`x ^ (x >> 1)`. Under that map alone, a one-bit payload change moves one bit
per symbol (`PROVENANCE.md`, "Coding-layer derivation": "Bin-to-value map").
Dechirping multiplies the received symbol by a conjugate reference chirp. A
correct symbol becomes a tone at a fixed bin. The FFT argmax recovers the
value.

## FEC

Forward error correction (FEC) turns each nibble into a codeword of `4 + cr`
bits. The coding rate (CR) is `4/(4+cr)`:

| CR | Rate | Parity bits | Minimum distance | The code can | Decoders here |
|---|---|---|---|---|---|
| 1 | 4/5 | 1 (overall parity) | 2 | detect one error | pass the data bits through |
| 2 | 4/6 | 2 | 2 | detect one error | pass the data bits through |
| 3 | 4/7 | 3 | 3 | correct one error | correct one error |
| 4 | 4/8 | 4 | 4 | correct one, detect two | correct one error |

Neither decoder flags a detected error. An uncorrected codeword yields its
received data bits. The payload CRC then rejects the packet. CR2 and CR3 use
the CR4 generator rows, truncated. The rows are solved from single-nibble
delta captures (`PROVENANCE.md`, "Coding-layer derivation": "Block code").

## Interleaving

A diagonal bit shuffle. A block of `n` codewords, each `cr + 4` bits, is
written into `cr + 4` symbols. Codeword `q` bit `r` lands in symbol `r`, at
integer bit `(q - r) mod n`. Bit numbering:

| Index | Counts from |
|---|---|
| Codeword bit `r` | 0 = the first transmitted bit |
| Integer bit | 0 = least significant bit of the symbol's `n`-bit data field |

The data field is the symbol value after the receiver's Gray map. At reduced
rate it also excludes the two low bits (below). `n` is the number of data
bits per symbol:

| Block | `n` |
|---|---|
| Header block, SF7–12 | `sf - 2` (reduced rate) |
| Header block, SF5/6 | `sf` (full rate) |
| Payload block, no LDRO | `sf` |
| Payload block, LDRO (see "LDRO" below) | `sf - 2` |

Every block is self-contained; nothing wraps across a block boundary. The rule
is chosen by a search over all affine rules (`PROVENANCE.md`, "Coding-layer
derivation": "Interleaver").

At reduced rate the transmitted bin is always a multiple of four. The two low
bits appear only after the receiver's Gray map. There, bit 0 is zero. Bit 1 is
the parity of the `sf - 2` data bits above it. A receiver therefore reads the
data as `bin // 4`, then applies the Gray map.

## Frame

SF7–12:

```
[8 preamble up-chirps] [2 sync chirps] [2.25 SFD down-chirps]
[header block, 8 symbols] [payload symbols]
```

SF5/6:

```
[12 preamble up-chirps] [2 sync chirps] [2.25 SFD down-chirps]
[2 value-0 up-chirps] [header block, 8 symbols] [payload symbols]
```

- **Preamble.** Identical symbol-0 up-chirps. The transmitter sets the count.
  The default is eight at SF7–12 and twelve at SF5/6. The SX1261/2 datasheet
  recommends twelve at SF5/6 (Rev 1.2, §6.1.1.1). The test firmware passes
  eight at every SF, and the radio layer raises it to twelve at SF5/6. The
  SF5/6 captures carry twelve: 32 of 36 discovery captures read a clean run
  of twelve. The other four read twelve symbols, but
  a one-bin step breaks the run count (`docs/data/phy/sf56-discovery.jsonl`,
  `preamble_run` and `preamble_bins_rel`).
- **Sync.** Two chirps carrying the sync byte (see "Sync word").
- **SFD.** The start-frame delimiter: two full down-chirps plus a quarter.
  The final quarter is one chip short, so the SFD is 2.25 symbols less one
  chip (see "Frame geometry").
- **SF5/6 prefix.** Two value-0 up-chirps after the SFD (see "SF5/6 prefix").
- **Header block.** Eight symbols carrying the explicit header and the first
  few payload nibbles (see "Header").

### Sync word

Two up-chirps carry the sync byte's nibbles, high nibble first. Each nibble
steps eight bins. Nibbles 8–F are negative: 8 sits 64 bins below zero, and F
sits 8 below. Values wrap at N.

| Byte | Bins |
|---|---|
| 0x12 (private, the default) | 8, 16 |
| 0x2B (Meshtastic) | 16, N − 40 |
| 0x34 (LoRaWAN) | 24, 32 (0 at SF5) |

The wrap makes two bytes alias at SF5 and SF6. At SF5, nibbles `n` and
`n ± 4` send the same chirp. Evidence: SX1262 frames read on the Pluto at SF8,
9 and 12 for 0x2B, 0xB2, 0x8F, 0xF8, 0x7F, 0x9A and 0x34
(`docs/data/phy/sync-word-2026-12-11.json`).

**Zero nibble.** A zero nibble sends bin 0, the same chirp as the preamble.
An SX1262 receives such a frame only at some transmitted preamble lengths:

| TX preamble length mod 8 | Lengths tried | Frames received |
|---|---|---|
| 4 | 4, 12, 20, 28 | 4/4 |
| 3 | 11, 19, 27 | 2–4 of 4 |
| 5 | 5, 13 | 0–1 of 4 |
| 0, 1, 2, 6, 7 | 6–10, 14–17 | 0/4 |

Conditions: SF7/BW500, sync 0x10 and 0x01, four frames per cell. The sweep
covers lengths 4–28; 18 and 21–26 are untested. The receiver's own preamble
setting does not matter. At preamble 12, every SF5–12 cell received at least
3/4. Evidence: `docs/data/phy/sync-word-zero-preamble-2026-12-16.json`.

### SF5/6 prefix

Two fixed value-0 up-chirps sit between the SFD and the header. They do not
depend on the payload. They read bin 0 in all 36 discovery captures
(`docs/data/phy/sf56-discovery.jsonl`, `data_start_bins_raw`). They also read
bin 0 in the 54 SF5/6 goldens. At SF7–12 the same two positions are header
symbols, which carry non-zero values.

## Frame geometry

Distances are measured from the **first** preamble symbol. The preamble is a
run of identical chirps, so an alignment peak can land inside it. A
transmitter may send any number of them; the table below is for the default
length. The SFD sits two symbols past the run's end, whatever its length.

| | SF7–12 | SF5/6 |
|---|---|---|
| Overhead after the preamble | 4.25 symbols | 6.25 symbols |
| Nominal header start | 12.25 symbols | 18.25 symbols |
| Measured header start | 12.25 symbols less one chip | 18.25 symbols less one chip |

The SF5/6 discovery data records 18.20–18.23 symbols. Those are decoder read
positions, not the hardware start. Each sits one read pin before the nominal
start. The pin is 1.4–1.5 chips at os 5–20. One chip is 1/32 symbol at SF5
and 1/64 at SF6. Evidence: `docs/data/phy/sf56-discovery.jsonl`,
`data_offset_symbols` + 2.

**The one-chip offset.** The SX1262 starts its data one chip before the
nominal boundary. Correlating the known preamble, sync, and header segments
of the goldens shows it. The encoder reproduces it by shortening the SFD's
final quarter by one chip.

**The read pin.** The decoder averages the `os` samples in each chip. That
average is centred `(os-1)/(2·os)` chips late. The read pin adds that centre
to the one-chip hardware offset. The decoder starts
reading this far before the nominal start:

```
pin = 1 + (os - 1) / (2 · os) chips
```

It is computed from the unrounded SFD estimate. A fixed 1.5-chip pin is only
the large-`os` limit. At `os = 2` it reads 0.25 chip early. At `os = 10` the
error is about 0.05 chip, so captures at `os = 10` cannot resolve it. Evidence:
`docs/data/read-pin/read-pin-2026-12-21.json` and `docs/data/read-pin/pin-margin-2026-12-16.json`.

**The read fraction.** The data start rarely lands on a sample. Rounding it
costs up to half a sample, which is half a chip at `os = 1`. The decoder reads
every symbol at the unrounded position instead. At `os = 1` the timing
plateau is about one chip wide, so the rounding alone can cross it.

**Timing and carrier offset alias.** A timing offset below one symbol moves
the dechirped bin. It moves an up-chirp's bin and a down-chirp's bin in
opposite directions. A carrier offset moves both the same way. So the decoder
solves timing and carrier offset together, from the preamble and SFD.

A carrier offset can span hundreds of bins. At 915 MHz, 10 ppm is about
9.2 kHz. At SF12/BW125 that is about 300 bins. A plain correlation against
the known chirps assumes zero carrier offset. Under such an offset, the
product's phase turns many times across each symbol. The correlation sum then
cancels to near zero, and the timing peak is lost.

## Header

The explicit header carries 12 bits plus a checksum:

| Field | Bits |
|---|---|
| Payload length | 8 |
| CR | 3 |
| CRC-present | 1 |
| Checksum (see "Header checksum") | 5 |

These are five nibbles: length high, length low, `CR<<1 | CRC`, then the
checksum split as `((n3 & 1) << 4) | n4`. The header block always uses
the CR4 code. Its geometry differs by SF:

| | SF7–12 | SF5/6 |
|---|---|---|
| Data bits per symbol | `sf - 2` | `sf` |
| Bin read | `bin // 4` | `bin` |
| Payload nibbles carried | `k = sf - 7` | `k = sf - 5` (0 at SF5, 1 at SF6) |

The reduced-rate layout cannot work at SF5/6. There `sf - 2` is 3 or 4,
smaller than the five header nibbles. The extra SF6 nibble equals the first
whitened payload nibble. Evidence: `PROVENANCE.md`, "Coding-layer
derivation": "Header block" (16/16 at SF7). At SF5/6 the header decodes in
36/36 discovery captures (`docs/data/phy/sf56-discovery.jsonl`, `header_ok`) and
in the 54 SF5/6 goldens.

## Header checksum

A linear GF(2) map from the 12 header bits to 5 checksum bits. Solved from 16
header captures with known length, CR, and CRC flag; reproduces 16/16. The
rows are in `PROVENANCE.md`, "Coding-layer derivation": "Header checksum".

## Whitening

Each payload byte is XORed with one byte of an 8-bit register's state. The
register starts at `0xFF`. Each step shifts it left by one and feeds the
parity of bits `0xB8` back into bit 0. The CRC nibbles are not whitened.

The sequence is read from captures as the raw payload nibbles XOR the known
payload. 169 CRC-on captures agree on it, and a 255 B capture covers all 255
bytes. Solving the byte-to-byte map from the sequence gives the register,
which regenerates all 255 bytes. Evidence: `PROVENANCE.md`, "Coding-layer
derivation": "Whitening".

## CRC

CRC-16 CCITT: polynomial `0x1021`, initial value 0, MSB first. It runs over
all but the last two payload bytes. The last byte is then XORed into the low
half, and the one before it into the high half. A payload shorter than two
bytes contributes the bytes it has, so a one-byte payload's CRC is that byte.
One expression covers every length. The CRC nibbles are not whitened.
Evidence: `PROVENANCE.md`, "Coding-layer derivation": "CRC-16" (169/169).

## LDRO

Low-data-rate optimization trades data rate for timing tolerance. The
captures carry it at exactly three configs in scope: SF11/BW125, SF12/BW125,
SF12/BW250. Each has a symbol time of at least 16.38 ms. The datasheet
recommends LDRO at that threshold (Rev 1.2, §6.1.1.4). There is no LDRO at
SF5/6.

Under LDRO, each payload symbol carries `sf - 2` data bits, read as
`bin // 4`. This is the same reduced-rate layout the SF7–12 header always
uses. The interleaver modulus is `sf - 2`. Evidence: `PROVENANCE.md`,
"Coding-layer derivation": "LDRO" (the three native configs plus two
controls). Forced LDRO is a diagnostic supported at SF7–12; requesting it at
SF5/6 is rejected. The automatic receiver tries the alternate LDRO model only
at SF11–12, with the predicted model first.

## Final-block filler

The SX1262 fills the unused codewords of the final interleave block with
non-zero values. They are not a function of the payload and not a whitening
continuation. The first filler nibbles are `0xd, 0x6` for `sf7_bw125_cr1`
(5 real codewords of 7) but `0x7` for `sf9_bw125_cr1`. A decoder never reads
them. This encoder zero-pads instead (`decisions.md` D5).

## Time on air

The total symbol count (eight header symbols plus payload) follows the
SX1261/2 formula (Rev 1.2, §6.1.4):

```
num   = 8 * payload_len - 4 * sf + C + 16 * has_crc
den   = 4 * (sf - 2)   under LDRO, else 4 * sf
total = 8 + ceil(num / den) * (cr + 4)
```

`C` is 28 at SF7–12 and 20 at SF5/6. In the SF5/6 discovery captures, the
energy ends at the formula count or one symbol later, never earlier. Seven
of 36 captures end at the formula count. The other 29 end one symbol later
(`docs/data/phy/sf56-discovery.jsonl`).

`lora_total_symbol_count()` and `total_symbol_count()` implement this. Both
are gated against the encoder's symbol stream and the golden captures.

## Scope

SF5/6 are SX126x-only. The datasheet states that SX1261/2 SF6 is not
compatible with SX1276 SF6 (Rev 1.2, §6.1.1.1). Claims in this repository are
SX126x.

The supported bandwidths are 125, 250 and 500 kHz. A receiver is configured
for one SF/BW/CR; it does not scan configurations.

## What is not modelled

The SX1262's internal intermediates are not observable, so there is no
bit-exact stage gate. The encoder is validated by real-silicon interop.
Implicit-header mode is out of scope.
