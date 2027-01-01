# Performance

The published numbers for libLoRa: how well it receives, where it stops
receiving, and what it costs on the Pluto.

Python is the readable oracle. It has no speed target. C is the shipped
artifact, and it carries the real-time budgets (D6). Numbers are for the C
library unless a row names the Python decoder.

Each number states its conditions and cites its raw data where a file
exists. *Characterization* sections show where the receiver breaks.
*Verification* sections show whether it meets a budget. Gate definitions are
in `docs/validation.md#gates`. The rig is in `docs/validation.md#hardware-rig`.
Measurement rules are in `docs/validation.md#measurement-rules`.
Abbreviations and terms are defined under Definitions, below the summary.

## Summary

| Quantity | Value | Conditions | Source |
|---|---|---|---|
| Sensitivity, SF7 | −7.2 dB in-band SNR | 10% PER, BW125, 32 B, CR1, C decoder, 2026-12-28 | `docs/data/sensitivity/c-bw125-32b.json` |
| Sensitivity, SF12 | −21.5 dB in-band SNR | 10% PER, BW125, 32 B, CR1, C decoder, 2026-12-28 | `docs/data/sensitivity/c-bw125-32b.json` |
| Loss against the detection bound | 0.3–0.9 dB | CR1, SF5–12, 32 B and 255 B, BW125, C decoder, 2026-12-28 | `docs/data/sensitivity/c-bw125-*.json` |
| C against Python, 10% point | max \|Δ\| 0.57 dB | CR1, 38 configs, same seed and trials | `docs/data/sensitivity/c-*.json` |
| Carrier offset tolerance | ≥ 5/16 of BW | PER ≤ 10% at the 10% point + 3 dB, SF5–12, Python decoder, 2026-12-10 | no data file |
| Crystal offset coverage | 7,786 / 7,800 decoded | ±30 ppm, SF7/11/12, all BW, 32/255 B, Python decoder, 2026-12-21 | `docs/data/tolerance/clock-coverage-2026-12-21.json` |
| Drift tolerance | 1.5–2.0× the datasheet bound | 32 B, five configs, Python decoder, 2026-12-10 | no data file |
| False alarms on Pluto noise, SF7, 10, 12 | 2 detections in 1.5 h, none decoded | Shipped radio path, LO off the carrier, all three BW, 600 s per config, 2.5 MSPS, gain 12 dB, 2026-12-28 | `docs/data/noise/shipped-path-noise-2026-12-28.json` |
| False alarms on Pluto noise, SF5/6 | 4,841 detections in 1 h, none decoded | Shipped radio path, LO off the carrier, all three BW, 600 s per config, 2.5 MSPS, gain 12 dB, 2026-12-29 | `docs/data/noise/shipped-path-noise-2026-12-29.json` |
| Covered preamble, weak packet | 250 / 251 (SX1262: 115) | C receiver as of 2026-12-28, SF7/BW125, 8 B, on-air pairs recorded 2026-12-17 | `docs/data/collisions/2026-12-17/` |
| Detector real time, worst config | 0.824× | SF12/BW500, 255 B, one Pluto core, 2026-12-29 | `docs/data/bench/stream-bench-255b-2026-12-29.txt` |
| Receive load at U*, SF12/BW500 32 B | 125.2% busy, 0 dropped | two Pluto cores, shipped path, 2026-12-28 | `docs/data/load-gate/sf12-bw500-32b-2026-12-28.json` |
| Receive load at U*, SF12/BW500 255 B | 102.4% busy, 0 dropped | two Pluto cores, shipped path, 2026-12-28 | `docs/data/load-gate/sf12-bw500-255b-2026-12-28.json` |
| Soak, RAK → Pluto | 1,522 / 1,522 decoded | 4 h, all 96 configs, 32 and 255 B, shipped radio path, 2027-01-01 | `docs/data/soak/` |
| Soak, Pluto → RAK | 1,536 / 1,536 decoded | Same run; 0 transport failures | `docs/data/soak/` |
| Pluto TX modulator rate | 6.2 MS/s | Cortex-A9, DAC at 2.5 MS/s, 2026-12-27 | no data file |
| Peak receiver memory | 136 MB | SF12/BW500/CR1, 255 B, live decode, 2026-12-29 | `docs/data/load-gate/peak-memory-sf12-bw500-255b-2026-12-29.json` |
| Receive latency | ~10 s after the packet ends | SF12/BW125, 32 B | follows from window sizing |

## Definitions

| Term | Meaning |
|---|---|
| SF, BW, CR | Spreading factor, bandwidth, coding rate. CR1–CR4 are the rates 4/5–4/8. |
| LO | Local oscillator: the radio's tuned centre frequency. |
| os | Samples per chip. |
| LDRO | Low-data-rate optimization: two fewer data bits per payload symbol. |
| RAK | A RAK11300 board, which carries an SX1262. Boards are named by USB serial suffix. |
| AWGN | Additive white Gaussian noise. |
| In-band SNR | Signal power over noise power inside the signal bandwidth. |
| Es/N0 | Per-symbol SNR: in-band SNR + 10·log10(2^SF). |
| Decoded | Exact payload recovered, with the payload CRC passing. |
| PER | Packet error rate: the fraction of trials not decoded. |
| rt | Detector wall time over capture duration. Real time needs rt ≤ 1. |
| ToA | Time on air, from the SX1261/2 datasheet formula (Rev 1.2, §6.1.4). |
| duty | min(1, ToA / decode wall time). |
| U* | 1/(2e) ≈ 18.4%, the pure-ALOHA goodput peak. The decoder must keep up at this load. |
| busy | Process CPU ticks over wall time. Two cores allow up to 200%. |
| backlog | Ring samples written but not yet consumed, shown in seconds at 2.5 MSPS. |
| Crystal offset sign | Positive ppm means the transmitter runs fast. Its carrier rises and its packet shortens. |

Noise in synthetic sweeps is generated wideband at the sample rate. It is
scaled so its in-band power hits the target. The 10% point therefore does not
depend on the sample rate.

## Sensitivity (characterization)

Synthetic AWGN at 2.5 MSPS, 100 trials per SNR point, random payloads, seed
42, 1 dB grid. The C decoder runs in `tools/lora_sensitivity` on the host,
with no clock offset; its sweeps were measured 2026-12-28 (BW125) and
2026-12-29 (BW250/500). The Python parity sweeps were refreshed 2026-12-28.
Each 10% point is interpolated between the two grid points that bracket it.
The rule is the one in `python/tools/sensitivity_summary.py`.

*Bound* is the non-coherent orthogonal detection bound from T. Elshabrawy and
J. Robert, "Closed-Form Approximation of LoRa Modulation BER Performance,"
*IEEE Communications Letters* 22(9), 1778–1781 (2018), and O. Afisiadis,
M. Cotting, A. Burg, and A. Balatsoukas-Stimming, "On the Error Rate of the
LoRa Modulation With Interference," *IEEE Transactions on Wireless
Communications* 19(2), 1292–1304 (2020). `python/liblora/theory.py`
reimplements this model; no code from the papers is copied. *SX1262* is the
SX1261/2 datasheet Rev 1.2, Table 6-1, "Typical LoRa Demodulator SNR". That
table states no PER or payload length, so treat it as a reference point.

### BW125, CR1

In-band SNR at 10% PER, in dB. Loss is measured minus bound.

| SF | SX1262 | 32 B measured | 32 B bound | 32 B loss | 255 B measured | 255 B bound | 255 B loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 | −2.5 | −1.9 | −2.5 | 0.6 | −1.0 | −1.6 | 0.6 |
| 6 | −5.0 | −5.0 | −5.3 | 0.3 | −4.0 | −4.4 | 0.4 |
| 7 | −7.5 | −7.2 | −8.1 | 0.9 | −6.6 | −7.3 | 0.6 |
| 8 | −10.0 | −10.5 | −10.9 | 0.4 | −9.5 | −10.1 | 0.6 |
| 9 | −12.5 | −13.1 | −13.8 | 0.6 | −12.2 | −12.9 | 0.7 |
| 10 | −15.0 | −15.9 | −16.6 | 0.7 | −15.1 | −15.8 | 0.7 |
| 11 | −17.5 | −18.6 | −19.4 | 0.7 | −18.1 | −18.6 | 0.5 |
| 12 | −20.0 | −21.5 | −22.2 | 0.7 | −21.0 | −21.4 | 0.4 |

| Payload | CR1 loss | CR4 loss | Source |
|---|---|---|---|
| 32 B | 0.3–0.9 dB (mean 0.6) | 0.6–1.2 dB (mean 0.9) | `docs/data/sensitivity/c-bw125-32b.json` |
| 255 B | 0.4–0.7 dB (mean 0.6) | 0.6–0.9 dB (mean 0.7) | `docs/data/sensitivity/c-bw125-255b.json` |

### BW250 and BW500, CR1

In-band SNR at 10% PER, in dB, C decoder.

| SF | 32 B, BW250 | 32 B, BW500 | 255 B, BW250 | 255 B, BW500 |
|---|---:|---:|---:|---:|
| 5 | −2.1 | −2.1 | −1.0 | −1.0 |
| 6 | −4.7 | −4.8 | −3.7 | −4.1 |
| 7 | −7.3 | −7.8 | −6.7 | −6.9 |
| 8 | −10.5 | −10.9 | −9.3 | −9.6 |
| 9 | −13.2 | −13.3 | −12.2 | −12.4 |
| 10 | −16.1 | −16.1 | −15.2 | −15.2 |
| 11 | −18.7 | −19.1 | −18.1 | −18.1 |
| 12 | −21.6 | −22.1 | −21.1 | −21.1 |

At 32 B these sit within 0.6 dB of BW125; BW500 at SF7 and SF12 is lowest,
0.5–0.6 dB below. Their loss against the bound is 0.05–0.8 dB at 32 B and
0.3–0.8 dB at 255 B. Sources:
`docs/data/sensitivity/c-bw250-32b.json`, `docs/data/sensitivity/c-bw500-32b.json`,
`docs/data/sensitivity/c-bw250-255b.json`, `docs/data/sensitivity/c-bw500-255b.json`.

### C against Python

The Python decoder ran each of these configs with the same seed and trials.
Its sweeps are the parity reference. They were measured 2026-12-10 (BW125),
2026-12-14 (BW250/500, 32 B) and 2026-12-21 (BW250/500, 255 B), then
refreshed 2026-12-28 with the folded header alias.

C minus Python 10% point, in dB. Negative means C needs less SNR.

| SF | BW125, 32 B, CR1 | BW125, 32 B, CR4 | BW125, 255 B, CR1 | BW125, 255 B, CR4 |
|---|---:|---:|---:|---:|
| 5 | −0.21 | −0.09 | −0.09 | +0.05 |
| 6 | 0.00 | +0.02 | −0.57 | +0.03 |
| 7 | +0.21 | −0.13 | −0.05 | +0.07 |
| 8 | −0.12 | +0.12 | −0.15 | +0.02 |
| 9 | −0.05 | −0.01 | +0.07 | +0.02 |
| 10 | +0.17 | −0.03 | +0.08 | −0.07 |
| 11 | +0.45 | −0.09 | −0.11 | −0.05 |
| 12 | +0.24 | −0.06 | +0.02 | −0.04 |

| SF | 32 B, BW250 | 32 B, BW500 | 255 B, BW250 | 255 B, BW500 |
|---|---:|---:|---:|---:|
| 5 | −0.20 | −0.31 | — | — |
| 6 | +0.00 | +0.24 | — | — |
| 7 | +0.43 | −0.02 | −0.19 | +0.12 |
| 8 | −0.34 | −0.39 | — | — |
| 9 | +0.05 | +0.26 | — | — |
| 10 | +0.06 | +0.03 | — | — |
| 11 | +0.10 | −0.21 | +0.05 | +0.06 |
| 12 | −0.03 | −0.45 | −0.41 | −0.03 |

The Python 255 B reference at BW250/500 covers SF7, 11 and 12 only.

| Set | Configs | Max \|Δ\| | Where |
|---|---:|---:|---|
| CR1, all BW and payloads | 38 | 0.57 dB | BW125, 255 B, SF6; C ahead |
| CR4, 32 B | 8 | 0.13 dB | BW125, SF7; C ahead |
| CR4, 255 B | 8 | 0.07 dB | BW125, SF7 and SF10 |

Sources: each `docs/data/sensitivity/c-*.json` holds the C rows, its 10%
points and the matching Python point. The Python sweeps are
`docs/data/sensitivity/bw125-32b.json`, `docs/data/sensitivity/bw125-255b.json`,
`docs/data/sensitivity/bw250-32b.json`, `docs/data/sensitivity/bw500-32b.json`,
`docs/data/sensitivity/bw250-255b.json` and `docs/data/sensitivity/bw500-255b.json`.

### Reading the tables

- **CR1 loss is flat across SF.** It is a fixed front-end penalty in dB.
- **At 32 B, from SF8 up, the decoder is ahead of the datasheet.** The
  margin is 0.5–1.5 dB. SF6 is level. SF5 needs 0.6 dB more, SF7 0.3 dB.
- **At 255 B it is ahead from SF10 up.** At SF5–9 it needs 0.3–1.5 dB more.
- **C and Python agree at CR1.** No CR1 point differs by more than 0.57 dB.
  On average C needs 0.03 dB less.
- **C and Python agree at CR4.** The largest gap is 0.13 dB at 32 B, where
  C is ahead. At 255 B the largest gap is 0.07 dB.
- **At 32 B the CR4 loss is not the interleaver.** The block model already
  fails a block on two symbol errors; evaluating the diagonal interleaver
  exactly shifts the CR4 bound by under 0.1 dB, slightly in CR4's favour.
  The bound omits detection and the front end, and CR4's 10% point sits about
  1.2 dB below CR1's, where those weigh more. The CR4–CR1 gap is also
  comparable to the C–Python spread on CR1 (up to 0.57 dB). CR1 is the
  cleaner comparison to the bound.
- **Two Python trials returned a wrong payload with a passing CRC**
  (SF6/BW500/CR1 32 B at −7 dB; SF7/BW500/CR1 32 B at −8 dB). Both count as
  errors in PER. The C tool counts exact decodes only.
- **The samples are filtered exactly once.** A second anti-alias pass costs
  about 0.1 dB at SF7.

## Tolerance (characterization)

Synthetic, 2.5 MSPS, Python decoder. Each sweep runs 3 dB above the Python
decoder's 10% point (`docs/data/sensitivity/bw*.json`). Measured 2026-12-10
unless stated.

### Carrier offset

PER stays at or below 10% out to **5/16 of BW** at every SF. It crosses 10%
between 5/16 and 7/16. Conditions: SF5–12, 32 B, CR1, BW125, 100 trials per
point. FERR_L is the datasheet's carrier-error spec. It allows ±25% of BW
(SX1261/2 Rev 1.2, Table 3-8). No data file.

### Sample clock, correction off

This is the raw physical plateau, not the shipped path. Largest offset with
PER ≤ 10%, 255 B, CR1, BW125:

| SF | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|
| ppm | 15 | 10 | 5 | 2 | 2 | <2 | 5 | 2 |

SF11/12 tolerate more because LDRO drops two bits per symbol. Each symbol
then tolerates a 4× larger bin error. Real crystals reach tens of ppm. The
receiver therefore predicts the clock ratio from the carrier offset (D8). No
data file.

### Crystal offset, ±30 ppm

The receiver predicts the clock ratio, resamples, and decodes once. On
failure it retries at zero offset (D8).

Conditions: SF7/11/12 × BW125/250/500 × 32/255 B, CR1. Offsets −30, 0 and
+30 ppm. SNR is each config's Python 10% point + 3 dB. 100 paired trials
per point, plus a 400-trial confirmation at SF11/BW125. Measured 2026-12-21.

| Result | Value |
|---|---|
| Decoded | 7,786 / 7,800 paired trials |
| Wrong payloads | 0 |
| Configs with any miss | SF11/BW125 only |
| SF11/BW125, 32 B | 12 / 1,000 missed at ±30 ppm; 0 / 500 at 0 ppm |
| SF11/BW125, 255 B | 2 / 1,000 missed at ±30 ppm; 0 / 500 at 0 ppm |
| Longest packet, SF12/BW125/255 B | 100 / 100 at each offset |
| Decode attempts per miss | 2 (predicted, then zero) |

Source: `docs/data/tolerance/clock-coverage-2026-12-21.json`. Golden captures shifted to
±30 ppm absolute decode 40 / 40 at streaming os 2, 4 and 5, each in at most
two attempts (`docs/data/tolerance/clock-shifted-2026-12-16.json`).

### Streaming read margin at high offset

SF12/BW125/CR2 255 B at +19.1 to +19.5 ppm, 60 captures, streamed at os=4.
The Python and C streaming decoders decoded 60/60; worst symbol margin was
0.073 bin and no wrong bin occurred. This rechecks the corner where an
earlier capture missed 1 of 20 at +19 ppm; that miss did not reproduce.
In each capture row, `wrong_bins_total: 3` counts out-of-scope final
interleaved padding symbols, and in-scope `wrong_bins` is 0. The top-level
`python_os4` summary reports `wrong_bins_max: 0`.
Measured 2026-12-29. Sources:
`docs/data/read-pin/read-margin-2026-12-29.json` and
`docs/data/clock/clock-offset-2026-12-29.jsonl`.

### The clock-correction choice (D8)

The C decoder, `lora_sensitivity --mode ab` on a profile build. SF12/BW125/CR1,
48 paired trials at −21 dB in-band SNR. Every arm decodes the same detection
window with the same measured clock prior. Measured 2026-12-28.

| Arm | +25 ppm, 255 B | −25 ppm, 255 B | +25 ppm, 32 B |
|---|---|---|---|
| No correction | 0/48 | 0/48 | 0/48 |
| Prior fused into the dechirp reads (the C method) | 44/48 | 43/48 | 40/48 |
| Window resample + mapped coarse lock (the Python method) | 45/48 | 42/48 | 43/48 |
| Window resample + re-detect | 40/48 | 41/48 | 40/48 |
| True-clock resample + re-detect | 40/48 | 41/48 | 40/48 |

Source: `docs/data/tolerance/d8-ab-2026-12-28.txt`. A carrier-only control
(20 kHz, exact clock) decoded 24/24 with no correction. It decoded 0/24 on
every corrected arm. That control was measured 2026-11-08, with no data file.
It is why the zero retry is mandatory.

### Frame timing (D7, D11)

Over-the-air SX1262 packets, decoded by the Python receiver. No data file.

| Case | Result |
|---|---|
| One sample per chip, read rounded to a whole sample | 0/6 |
| One sample per chip, read carries the sub-sample fraction | 6/6 |
| One sample per chip, fraction folded into the carrier correction | 0/6 |
| Preamble 16, fixed SFD search range, first detection | 0/5 |
| Preamble 16, SFD found from the end of the preamble run | 5/5 |

The same rule, run end first, was checked at the noise edge. Ending every run
at the frame head decoded 0 of 1,000 clean SF7 packets at the 10% PER point.
The shipped rule decoded 898.

### Drift

The datasheet limits total drift over a packet to BW/(3·2^SF). With LDRO
the limit is 16 times that. `drift_sweep.py` bisects the largest linear
drift that still decodes. 32 B, three seeds:

| Config | Datasheet bound | Measured edge |
|---|---:|---:|
| SF7/BW125, no LDRO | 326 Hz | 1.50–1.53× |
| SF12/BW500, no LDRO | 41 Hz | 1.81–1.84× |
| SF11/BW125, LDRO | 326 Hz | 1.91–1.94× |
| SF12/BW125, LDRO | 163 Hz | 1.97–2.00× |
| SF12/BW250, LDRO | 326 Hz | 1.97–2.00× |

The drift tracker runs only on the retry (D9). A clean packet does not pay
for it. A frame that fails every attempt costs up to six CRC tests at SF ≥ 11
(9.2e-5 false-accept exposure). At SF < 11 it costs two (3.05e-5). Both are
under the 1e-4 target (D10). No data file.

## False alarms and false accepts (characterization)

### Detector rule

The streaming detector dechirps one slot per symbol. A preamble fires when
6 of the last 8 slots fall in one three-bin window. The window may centre on
any bin within one of an observed slot bin. A preamble whose peak splits
across two bins then still collects all eight votes. A five-bin window would
also catch it. It raised synthetic false alarms fourfold at SF7/BW250 (no data
file). A second trigger finds a frame whose preamble is covered (D12).

SF5 and SF6 have only 32 and 64 bins. Noise meets the vote far more often
there. Every detection still has to pass the sync word, the header checksum
and the CRC (D10).

### Hardware noise, shipped path

`lora_radio_probe rx --keep-going` on the Pluto, with no transmitter keyed.
The LO sits max(200 kHz, 0.6 × BW) off the carrier, the shipped default.
2.5 MSPS, gain 12 dB, 600 s per config. Measured 2026-12-28 (SF7/10/12) and
2026-12-29 (SF5/6).

Detections in 600 s. No detection decoded. No overrun or drop occurred.

| SF | BW125 | BW250 | BW500 |
|---|---:|---:|---:|
| 5 | 674 | 1,369 | 2,711 |
| 6 | 6 | 26 | 55 |
| 7 | 0 | 1 | 1 |
| 10 | 0 | 0 | 0 |
| 12 | 0 | 0 | 0 |

Total: 4,843 detections in 9,000 s, 0 decoded. Sources:
`docs/data/noise/shipped-path-noise-2026-12-28.json` and
`docs/data/noise/shipped-path-noise-2026-12-29.json`.

### Hardware noise, replayed at SF5 and SF6

Recorded Pluto noise was also replayed through the C streaming detector.
2.5 MSPS, 12-bit, gain 12 dB, about 600 s per BW. BW125 had the LO 200 kHz
off the carrier. BW250 and BW500 had the LO on the carrier. Every detection
went to the decoder. Measured 2026-12-21. The rates agree with the
shipped-path run above.

Detections per hour. No detection decoded, and none passed the CRC.

| SF | BW125 | BW250 | BW500 |
|---|---:|---:|---:|
| 5 | 4,340 | 8,553 | 15,953 |
| 6 | 72 | 156 | 378 |

Source: `docs/data/noise/hardware-noise-2026-12-21.json`. It also holds
SF7, 10 and 12. A preamble-only baseline from 2026-12-16 agrees within event
counts (`docs/data/noise/hardware-noise-2026-12-16.json`).

### False-accept cost by stage

A false accept on noise is too rare to observe directly. The measurable
quantity is the rate of payload-CRC tests. Each test collides with
probability 1/65536. Expected false accepts per hour are therefore CRC
tests per hour / 65536.

Conditions: `lora_stream_file --noise` on a profile build. Synthetic uniform
noise at 2.5 MSPS. Each cell is four seeded 1 h runs. Measured 2026-12-15.
No CRC-clean false accept was observed. No data file.

SF5/BW500, the worst config. 16,396 detections/h and 29,442 sync checks/h:

| Accepted sync set | Sync pass/h | Header pass/h | CRC tests/h (32 B / 255 B) | Expected accepts/h (32 B / 255 B) | Accepts/h, CRC off (255 B) |
|---|---:|---:|---:|---:|---:|
| `0x12` | 663 | 8.0 | 0.75 / 3.50 | 1.1e-5 / 5.3e-5 | 4.5 |
| `0x12,0x34,0x2B` | 2,076 | 32.0 | 3.75 / 15.0 | 5.7e-5 / 2.3e-4 | 17 |
| all 256 | 11,828 | 198.8 | 23.5 / 101.3 | 3.6e-4 / 1.5e-3 | 98 |

The 32 B column trims the window to the expected payload. The 255 B column
is a full window. About half of passing headers announce no CRC. With CRC
off, every such header is accepted (D10). That is the real exposure on a
noisy channel.

At SF7 (255 B window, BW125/250/500) noise gave 1.5–8 detections/h. The
all-256 set passed 36 of 75 sync checks; the 1- and 3-byte sets passed none.
No header passed in 12 h per set. Scaling by the SF5 stage fractions gives
under 1e-6 expected false accepts per hour at SF7.

## Covered preambles (characterization)

A strong packet's tail can cover the start of a weak packet's preamble. The
receiver then finds the weak packet by its frame head (D12).

Conditions: SF7/BW125, CR1, 8 B payload, 8-symbol preamble, sync 0x12,
915 MHz. Two RAK senders (`…8653`, `…8A4B`) key one packet each at a
random offset. RAK `…0B53` listens; its SX1262 decodes are the baseline. The
Pluto records each trial at 2.5 MSPS. The C streaming receiver as of
2026-12-28 decodes the capture at os 4. In the 2026-12-17 set, the median
level gap per run ran from −0.4 to 19.2 dB.

The summary tool sorts each pair into an overlap region by the weak packet's
start. Region `C` is the case counted here: the strong packet's tail covers
only the weak packet's preamble. In symbols, the weak start lies 27.25 to
35.25 after the strong start.

| Run set | Pairs in case | Weak: SX1262 | Weak: libLoRa C | Strong: SX1262 | Strong: libLoRa C |
|---|---:|---:|---:|---:|---:|
| Nine runs, 2026-12-17 | 251 | 115 | **250** | 251 | 248 |
| Five fresh runs, 2026-12-18 | 194 | 100 | **194** | 194 | 194 |

No wrong payload decoded, and no packet decoded twice. Sources:
`docs/data/collisions/2026-12-17/` and
`docs/data/collisions/2026-12-18/`. Each run directory holds its run
configuration and the C receiver's scoring. To recount:
`PYTHONPATH=python python python/tools/collision_summary.py docs/data/collisions/2026-12-17/*/`.
This case is its `C` column.

## Receive cost on the Pluto (verification)

Target: Pluto Cortex-A9, two cores, shesha daemon stopped. The shipped path
is `lora_radio_probe rx`, driven by `python/tools/busy_duty.py`. Packets come
from RAK `…0B53` over the air. The receive stream is 2.5 MSPS.

### U* load gate

Load 18.4% (U*), unpinned decode worker. 32 B runs use 12 × 5 s windows.
255 B runs use 8 × 10.5 s windows, so each window spans a packet period.

| Config | Payload | Idle busy | Loaded busy (range) | Backlog peak | Dropped / overruns | Sent → decoded | Source |
|---|---|---:|---|---:|---|---|---|
| SF12/BW500/CR1 | 32 B | 87.2% | 125.2% (121.7–133.3) | 0.24 s | 0 / 0 | 27 → 27 | `load-gate/sf12-bw500-32b-2026-12-28.json` |
| SF12/BW500/CR1 | 255 B | 87.2% | 102.4% (102.1–102.7) | 0.22 s | 0 / 0 | 9 → 9 | `load-gate/sf12-bw500-255b-2026-12-28.json` |
| SF11/BW500/CR1 | 32 B | 85.0% | 119.6% (116.3–125.1) | 0.08 s | 0 / 0 | 53 → 53 | `load-gate/sf11-bw500-32b-2026-12-28.json` |
| SF12/BW250/CR1 | 32 B | 48.5% | 60.3% (59.5–61.4) | 0.18 s | 0 / 0 | 13 → 13 | `load-gate/sf12-bw250-32b-2026-12-28.json` |

Pass rule: the backlog oscillates without trending, nothing is dropped, and
every sent packet decodes. All four rows pass. Measured 2026-12-28.

The four are the worst corners: SF12/BW500/CR1 has the lowest decode duty
(53.7%) and highest detector cost, SF11/BW500/CR1 is second-lowest duty
(55.2%), and SF12/BW250/CR1 is the BW250 high-SF point. The 96-config
`lora_bench` sweep shows every other config has higher duty and no higher
detector load, so the gate covers the binding corners rather than all 96
configs.

Sources are in `docs/data/load-gate/`. Clock surveys against RAK `…0B53`
bracket the runs. The Pluto read +1.018 ppm before them and +0.788 ppm after
(`docs/data/clock/clock-start-2026-12-28.jsonl`,
`docs/data/clock/clock-mid-2026-12-28.jsonl`).

How to read the busy figures:

- **The detector holds one core.** Idle busy is detector work on live noise.
  At SF12/BW500 it is about 87%.
- **Idle detector cost is accepted.** The probe's LO offset is nonzero, so
  the zero-offset channel pass-through does not fire. Lowering the detector
  cost further needs a channel-rotation or detector slot-path change, deferred.
- **The decode worker uses the second core.** At SF12/BW500 it adds about 38
  points at 32 B and about 15 points at 255 B.
- **Short packets bind.** A 32 B packet at SF12/BW500 lasts 0.41 s. Decode
  cost is mostly fixed per packet, so the shortest frames cost the most per
  second of air.
- **Decoding on the detector's core does not keep up.** With both on one core,
  SF12/BW500 32 B at U* saturated the core at 99.8% busy. All 27 packets
  decoded with zero drops, but the backlog peaked at 30,768,320 samples
  (12.3 s) and took 83.7 s to drain after traffic stopped (2026-12-29,
  `docs/data/load-gate/one-core-sf12-bw500-32b-2026-12-29.json`; clock
  surveys bracket it in `docs/data/clock/clock-start-2026-12-29.jsonl` and
  `docs/data/clock/clock-end-2026-12-29.jsonl`). This is why the decoder runs
  on a worker (D6).
- **The detector alone stays bounded at U*.** With decoding skipped, busy was
  95.6% at 32 B and 89.6% at 255 B. The backlog did not trend (2026-12-21,
  `docs/data/load-gate/detector-only-sf12-bw500-2026-12-21.json`).

### Detector real time

`lora_stream_bench --all`, one Pluto core, 96 configs, 2.5 MSPS, synthetic
packets. This bench omits the backend's DMA reads and its channel rotation.
Channel rotation is the digital mix from the LO offset to the channel. The
shipped-path idle busy above includes them. Measured 2026-12-29.

| Payload | Detected | Real time | rt geomean | rt max (SF12/BW500) |
|---|---|---:|---:|---:|
| 32 B | 96/96 | 96/96 | 0.326× | 0.771× |
| 255 B | 96/96 | 96/96 | 0.352× | 0.824× |

Source: `docs/data/bench/stream-bench-32b-2026-12-29.txt` and
`docs/data/bench/stream-bench-255b-2026-12-29.txt`.

### Window decode cost

`lora_bench` decodes one supplied detection on one Pluto core. It is an
offline batch figure, not a D6 gate. Synthetic frames, with no crystal
offset. Each capture is the frame plus 20 symbols of trailing slack. The logs
do not record the SNR. Measured 2026-12-28.

| Case | Result |
|---|---|
| SF12/BW500/CR1, one sample per chip, 8 B, 20-symbol tail | 182 ms (two runs: 182.2, 182.6) against 248 ms on air; capture 412 ms |
| All 32 SF/CR at BW500, one sample per chip, 8 B, 20-symbol tail | 32/32 decoded; every decode within its time on air |
| All 96 configs, 2.5 MSPS, 32 B | 96/96 decoded; duty geomean 83.7%, min 53.7% (SF12/BW500/CR1) |

Time on air is the datasheet formula. Sources:
`docs/data/bench/decode-sf12-bw500-8b-2026-12-28.txt`,
`docs/data/bench/decode-bw500-os1-8b-2026-12-28.txt` and
`docs/data/bench/decode-all-32b-2026-12-28.txt`. These logs also print a
detector rt. That column times the batch detector, not the streaming one.
It is not a D6 figure; the streaming detector is in the table above.

### Latency, memory and transmit rate

| Quantity | Value | Conditions | Source |
|---|---|---|---|
| Receive latency | ~10 s after the packet ends | SF12/BW125, 32 B | follows from window sizing |
| Peak resident memory | 136 MB (`VmHWM`, 136,040 kB; Linux peak resident memory) | SF12/BW500/CR1, 255 B, live decode, 2026-12-29 | `docs/data/load-gate/peak-memory-sf12-bw500-255b-2026-12-29.json` |
| TX modulator rate | 6.2 MS/s; the DAC takes 2.5 MS/s | Cortex-A9, 2026-12-27 | no data file |

The latency follows from the streaming design. The payload length is unknown
at detection. Each window is held for the longest frame at the configured CR,
plus 64 symbols, before it is decoded.

The modulator must outrun the DAC. A slower feed drains the TX prefill and
corrupts any frame longer than about 2.5 s.

### Design points the numbers depend on

- **Channel rotation uses a periodic table.** The LO offset over the sample
  rate is rational, so the phase repeats. Maximum error is 5.7e-9.
- **Streaming decimates to os 4–5.** At SF12/BW125 with os 10 the ring would
  need 268 MB.
- **LO offset is max(200 kHz, 0.6 × BW).** BW500 then needs an analog filter
  of at least 1.5 MHz.
- **The 32-bit ARM build uses a fixed-point interpolated read with NEON.**
  Every other build uses the double-precision read.

## Soak (verification)

`python/tools/soak.py`, 4 h, all 96 SF/BW/CR configs, 32 B and 255 B, both
directions. The shipped radio path is `lora_radio_probe` on the Pluto. RAK
`…0B53` is the far end, over the air at 915 MHz. RAK → Pluto tests the
streaming receiver. Pluto → RAK tests the encoder and TX path. Measured
2027-01-01, on the squashed pre-publish tree (`2212fa7`).

| Direction | Attempts | Decoded | Radio misses | Transport failures |
|---|---:|---:|---:|---:|
| RAK → Pluto | 1,522 | 1,522 | 0 | 0 |
| Pluto → RAK | 1,536 | 1,536 | 0 | 0 |

Pluto → RAK ran eight full cycles of the 192 cases. The 4 h deadline cut
RAK → Pluto after 178 cases of its eighth cycle, so 14 cases in that block
were not run. Every attempted case decoded.

| Check | Value |
|---|---|
| Preamble measured equals preamble sent | 1,522 / 1,522 (8 symbols; 12 at SF5/6) |
| SNR reported by the Pluto | 12.1 to 26.8 dB |
| SNR reported by the RAK | 4 to 17 dB |
| Carrier offset measured by the Pluto | +222.7 to +1308.8 Hz |
| Pluto RF chip temperature | 36.0 to 41.2 °C |
| Clock survey before and after | +1.458 ppm, +0.523 ppm |

Sources: `docs/data/soak/soak-2027-01-01.summary.json` holds per-config
counts. `docs/data/soak/soak-2027-01-01.meta.json` holds the probe binary
hash and run settings. `docs/data/soak/soak-2027-01-01.stats.json` holds the
checks above, derived from the 2.9 MB raw log. The clock surveys are
`docs/data/clock/clock-start-2027-01-01.jsonl` and
`docs/data/clock/clock-end-2027-01-01.jsonl`. The earlier 2026-12-28 run is
kept in `docs/data/soak/`.

## Reproduce

Host sweeps (Python decoder; several hours on 7 workers):

```bash
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=python
python python/tools/sensitivity_sweep.py --sf 5,6,7,8,9,10,11,12 --cr 1,4 \
    --plen 32 --bw 125 --trials 100 --workers 7 --json /tmp/awgn-125-32.json
python python/tools/sensitivity_summary.py /tmp/awgn-125-32.json
python python/tools/cfo_sweep.py --workers 6
python python/tools/sfo_sweep.py --workers 6
python python/tools/drift_sweep.py --sf 12 --bw 125
python python/tools/clock_offset_sweep.py --sf 12 --bw 125 --plen 255 \
    --ppm -30,0,30 --snr -17.8 --trials 100
```

`cfo_sweep.py` and `sfo_sweep.py` hold their own 10% points. Update them when
the Python sensitivity numbers move.

C sensitivity, one config per run, on the host:

```bash
build/tools/lora_sensitivity --sf 7 --cr 1 --plen 32 --bw 125 \
    --trials 100 --seed 42 --json > c-bw125-32b-sf7-cr1.json
```

The D8 comparison needs the profile build below:

```bash
build-profile/tools/lora_sensitivity --mode ab --sf 12 --cr 1 --bw 125 \
    --plen 255 --trials 48 --snr-lo -21 --snr-hi -21 --clock-ppm 25
```

Shipped-path noise, on the Pluto, one config per run:
`lora_radio_probe rx --keep-going` with no transmitter keyed.

False alarms and stage counts (host, profile build):

```bash
cmake -S . -B build-profile -DCMAKE_BUILD_TYPE=Release -DLIBLORA_PROFILE=ON
cmake --build build-profile --parallel
build-profile/tools/lora_stream_file --noise 3600 --sf 5 --bw 500 \
    --decode-noise --plen 255 --sync any --seed 0x1111
```

Covered preambles (RAK senders and listener plus Pluto):
`python/tools/collision_capture.py` records a run. `collision_score_c.py`
scores it through the C streaming receiver. `collision_summary.py` tabulates
it by overlap region. `collision_synth.py` builds synthetic runs.

On target, run `scripts/build_arm.sh` first. `deploy_arm.sh` needs `sshpass`.
It stops the shesha daemon and does not restart it. Restart it afterwards
with `cd ../shesha && make run`.

```bash
scripts/deploy_arm.sh --bw 500 --fs 500000 --plen 8 --trim 16
scripts/deploy_arm.sh --all --plen 32
BENCH_BIN=build-arm/tools/lora_stream_bench scripts/deploy_arm.sh --all --plen 32
BENCH_BIN=build-arm/tools/lora_stream_bench scripts/deploy_arm.sh --all --plen 255
```

U* load gate and soak (RAK + Pluto; calibrate the clock first):

```bash
export PYTHONPATH=python RAK_SERIAL=0B53
python python/tools/clock_survey.py --rak 0B53 --rounds 3 --gap 5
python python/tools/busy_duty.py --sf 12 --bw 500000 --cr 1 \
    --plens 32 --loads 18.4 --windows 12 --log /tmp/u-star-32.json
python python/tools/busy_duty.py --sf 12 --bw 500000 --cr 1 \
    --plens 255 --loads 18.4 --windows 8 --log /tmp/u-star-255.json
# Same form for --sf 11 --bw 500000 and --sf 12 --bw 250000 (32 B).
python python/tools/busy_duty.py --plens 32,255 --loads 18.4,100 \
    --windows 4 --detector-only --log /tmp/detector-only.json
python python/tools/soak.py --hours 4 --plens 32,255 --log /tmp/soak.jsonl
```
