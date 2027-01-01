# Architecture

This file is the receiver design reference. `docs/decisions.md` holds the
binding choices and the rejected approaches; this file does not repeat them.
`docs/performance.md` holds the measurements. When this file and the code
disagree, this file is the target, and one of them has a bug.

## 1. Purpose

A complete, independent LoRa PHY implementation. It encodes and decodes all
spreading factors (SF5–SF12), bandwidths (BW: 125/250/500 kHz), coding rates
(CR: 4/5–4/8), and payload sizes (1–255 bytes). CR1–CR4 name the rates
4/5, 4/6, 4/7 and 4/8.

There are two artifacts with different goals:

- **Python (`python/liblora/`) — reference and oracle.** Readable, correct,
  friendly. It has no real-time target. It defines behaviour.
- **C (`src/`, `include/`) — the derived artifact for the Pluto.**
  Performance comes first. The streaming path has two budgets (D6). The
  detector must run in real time. The decoder may buffer. It must keep up on
  average at 18.4% channel use (U*), the peak useful load of an ALOHA
  channel.

The two share only the golden vectors and the validation gates. No code is
shared or called across languages.

The budgets target the Pluto's two-core Zynq-7010. The Pluto backend runs the
detector on one core and the decoder on the other. An inline fallback on one
core must satisfy `rt + U*/duty ≤ 1`. Here `rt` is the detector's real-time
ratio and `duty` the decoder's speed against time on air
(`docs/performance.md#definitions`). The core library spawns no threads. The
decode worker lives in the radio layer (`src/radio_worker.c`).

**Product framing.** The product is the streaming link through the radio API
(`include/liblora_radio/radio.h`): receive and transmit on the Pluto.
`examples/radio_rx.c` and `tools/lora_radio_probe.c` are its callers. Batch
decode (`lora_decode_iq`) serves capture files and validation. A batch
limitation matters only if it changes the streaming path. The D6 budgets
apply to the streaming path only.

## 2. Specification envelope

| Parameter | Range |
|---|---|
| SF | 5–12 |
| BW | 125, 250, 500 kHz |
| CR | 4/5, 4/6, 4/7, 4/8 |
| Payload | 1–255 bytes |

The full grid is 8 × 3 × 4 × 255 = 24,480 configurations. Validation is
tiered. Every SF×BW×CR runs at 32 B and at 255 B (96 × 2 = 192 vectors).
Length 1 and 2 controls and impairment sweeps add to that.

The receiver assumes a **coherent, on-channel radio**. Its clock offset is
constant over the packet. A *zero retry* is a second decode attempt at zero
clock offset. It covers a carrier-only detune. A
per-symbol carrier tracker on the retry path recovers time-varying drift
(D9). Sample-clock drift within a packet is not tracked.

## 3. Receiver pipeline

```
IQ ──► front end ──► detector ──► frame acquisition ──► clock
        (rate,          (preamble)     (SFD, CFO,        (once)
         decimate)                      timing)            │
                                                             ▼
payload ◄── symbol decode ◄── symbol extraction ◄───────────┘
           (FEC, header,      (dechirp, FFT,
            whitening, CRC)    interpolated read)
```

Terms used below:

| Term | Meaning |
|---|---|
| SFD | Start-frame delimiter: the 2.25 down-chirps after the sync word |
| CFO | Carrier frequency offset between transmitter and receiver |
| os | Oversampling: samples per chip |
| Slot | One symbol-length window the detector dechirps |
| Quorum | The detector's vote: 6 of the last 8 slots on one bin |
| Coarse lock | The detector's rough sample position for the frame |
| Fold | Averaging the `os` samples of each chip into one value |
| Read pin | The fixed offset, in chips, where each symbol read starts |
| LDRO | Low-data-rate optimization: two fewer bits per payload symbol |
| MIC | Message integrity code, an upper-layer authentication tag |
| PER | Packet error rate |
| RAK | A RAK11300 board, which carries an SX1262 |
| p05 | The 5th percentile |

| Stage | Contract | State |
|---|---|---|
| Front end | Sample rate is an integer multiple of BW. Input is DC-centred baseband. Integer decimation targets `os ≈ 8` (batch) or `os ≈ 4` (streaming), with an anti-alias FIR. | frozen |
| Detector | Payload-independent. Runs over every sample in real time. Emits candidate windows plus a carrier hint. A false lock triggers only a bounded decode. | implemented |
| Sync word | Decodes the two sync chirps. Matches the caller's accepted set and reports the byte. | implemented |
| Frame acquisition | Solves timing and carrier offset together, from the preamble and SFD. A plain matched filter is not used; it cancels out under a large carrier offset. Constant cost. | frozen |
| Frame geometry | SX1262 one-chip-early data start. Read pin `1 + (os-1)/(2*os)` chips (`docs/lora-phy.md#frame-geometry`). | hardware-calibrated |
| Clock | Estimates the sample-clock offset **once** per packet. Resamples the window and maps the coarse lock. No clock ladder. | implemented (D8) |
| Symbol extraction | Dechirp, fold, FFT, argmax, at zero residual after the resample. | implemented |
| Symbol decode | Gray, deinterleave, Hamming, dewhiten, explicit header, CRC. Symbol values only. | frozen |
| Acceptance | Sync word, header checksum, CRC. Predicted ratio, then zero retry. No vote quorum. | implemented (D8) |

The streaming receivers decode the detection they already have. The batch
entry point detects, then decodes each candidate. It does not re-run the
detector on an extracted window (D8). It returns every decoded packet in time
order. The batch detector caps candidates per longest-packet span.

## 4. Streaming path

**Receive latency.** At detection the payload length is unknown. So the
detector holds each window for the longest frame at the configured CR. A
64-symbol tail follows, for the clock resample (`src/acquire_stream.c`). The
ring itself is sized for the longest frame at CR 4/8. A detection is released
only once its whole window has arrived. So a short packet decodes as late as
a long one.

**Transmit.** The Pluto backend modulates a frame in chunks into a DMA ring
ahead of the DAC (`src/radio_pluto_hw.c`, `src/mod.c`). The modulator must
outpace the DAC. A feed that falls too far behind has already corrupted the
frame on air. The transmit then stops and reports an error.

**Known limit.** The inline one-core decode fallback does not keep up at
SF12/BW500 under U* (`docs/performance.md`). With both inline, one core
saturated at 99.8% busy and the backlog grew to 12.3 s, measured 2026-12-29.
So `rt + U*/duty ≤ 1` is not shown for the fallback. Other limits are in
`README.md#caveats`.

## 5. Acquisition and clock

The receiver **detects robustly, measures the frame geometry, estimates the
clock once, and decodes once.** There is no clock ladder and no vote.

### 5.1 Detector

A real LoRa receiver integrates the preamble and compares a noise-normalized
statistic to a threshold. This one uses a windowed **6/8** bin majority over
eight preamble slots. Batch and streaming share the rule. Their energy floors
differ:

| Path | Floor |
|---|---|
| Batch | Half the capture's smallest slot magnitude (`python/liblora/acquire.py`, `src/acquire_preamble.c`). It drops only near-empty slots, such as exact silence. |
| Streaming | Half the lowest peak among the last 80 slots, after calibration (`src/acquire_stream.c`). It follows a weak packet after a strong one. |

Streaming calibration takes the first 80 slots. Those slots then replay
through the window, so a packet during calibration is not lost. Frame heads
confirmed during calibration wait for the replay. A head near a replayed
preamble run is dropped.

The majority evaluates a three-bin window, centred at an observed bin ±1. So
a preamble split across two bins two apart still reaches the quorum.

The preamble path accepts any preamble length (D11). After a detection, both
detectors hold while the quorum stays on the run's bin. The streaming detector
then holds 12 more slots, over the sync word, SFD and header. One preamble of
8 to 64 symbols gives one detection. The frame-head path reserves 9 symbols
before sync 1; a longer preamble found that way is reported as 9.

**Frame-head path.** A louder packet can cover a preamble. That packet is
then found by its frame head instead (D12). A frame head is an accepted sync
byte's two chirps plus the SFD. Both detectors emit a candidate one symbol
before a confirmed head.

| Step | Rule |
|---|---|
| Trigger | The SFD's two down-chirps land on one bin, within one. Each has a peak-to-mean power ratio of at least 8. A real down-chirp scores 18–82. |
| Confirm | The sync peak and the SFD peak give the chip offset and carrier. The four head symbols are dechirped on that grid. Each symbol scores its expected peak over its mean power. A symbol under 4 rejects the hypothesis. The four scores must total 24. |
| Bounds | The decoder looks only when the quorum fails. It looks inside its window, at most 16 symbols past the detection. The scan is in time only; it widens no grid (D7). It adds no decode attempt (D8) and no CRC test (D10). |
| One per packet | A head within three symbols of a preamble run's end belongs to that run. Of neighbouring triggers, only the best head within four symbols is kept. |

The trigger costs one extra down-chirp dechirp per slot
(`src/acquire_frame_head.c`). In streaming it runs only after a recent slot
held a prominent up-chirp peak, so noise mostly skips it. The path runs only
while the accepted sync set holds at most four distinct chirp pairs. A wider
set is preamble-only. The per-slot cost is the same on a payload as on
noise. So it grows with air time, not with payload length (D6).

The streaming detector confirms a trigger five slots after it fires. The
confirm reads the last eight slots, which are already dechirped. The detector
holds the best head until it has seen a nearby preamble run. Two decodes that
end within one symbol are the same packet. The caller keeps the first. This
happens when a short false preamble run decodes the next packet.

**Sync word.** The decoder matches the two sync chirps (±2 bins) against the
caller's accepted bytes. The default is the private byte 0x12, at bins 8/16.
A byte outside the set is rejected before any payload work. Accepting all 256
bytes accepts any network. The bin map is in `docs/lora-phy.md#frame`.

The accepted set does not change the per-candidate false-accept rate (§5.4).
It changes how many noise candidates reach the header and CRC. With CRC
required, even all 256 bytes stay near 1e-3 false accepts per hour, so no cap
is needed. With `allow_crc_off` there is no CRC filter. Header-valid noise is
then accepted, several to about a hundred times per hour. Keep the set small,
or leave CRC required, on a noisy channel. Numbers are in
`docs/performance.md#false-alarms-and-false-accepts-characterization`.

### 5.2 Frame geometry

The decoder walks the preamble run from the detection. It scans for the SFD
just past the run's end, so no preamble length is assumed (D11). It counts
the preamble back from the SFD and reports it.

The joint solve reads the SFD offset from a folded bin difference. So it
knows the offset only to half a symbol. The decoder scores the eight-symbol
header block at the solve and at its two half-symbol aliases. It keeps the
sharpest, and the carrier offset follows. Under interference two SFD
positions can score equally. The eight-symbol header block breaks the tie.
This runs once per attempt, before any CRC, so it adds no CRC tests.

The solve is exact only when its windows hold whole symbols. The SFD scan
moves in eighth-symbol steps. Its first estimate can be biased by up to most
of a chip. A second solve from that estimate removes the bias.

The carrier comes from the largest group of chirps that agree within half a
bin. Candidates are the seven preamble chirps before the sync word. Each sync
chirp is also a candidate, after subtracting its expected value for each
accepted byte (D12). The group picks the frame, so a covering packet does not
capture it. The estimate uses the best source present. Two agreeing early
preamble chirps rank first. The last preamble chirp is next. The sync chirps
are last.

The read pin is a measured constant, not a search axis (D7). It is
calibrated on hardware captures (D3). The data start's sample fraction
carries into every symbol read. Any integer
oversampling decodes, including one sample per chip. The decoder reports the
measured preamble, the data start and the packet's end.

### 5.3 Clock

On a coherent radio one crystal drives both the LO and the ADC. So the
measured carrier offset predicts the sample-clock ratio. The decoder:

1. predicts the ratio once, from the window's carrier offset;
2. reads the window in the corrected timebase;
3. maps the frame position it already measured into that timebase;
4. solves the frame and extracts symbols there;
5. decodes once at zero residual.

Python resamples the window. C folds the ratio into its dechirp reads
instead, so it never holds a second full window; at SF12/BW500 that copy
exceeded the Pluto's memory.

On failure it retries at zero offset. That covers a carrier-only detune,
which predicts a clock ratio that is not there. A candidate gets at most two
decode attempts. There is no ppm ladder, no vote, and no second detector
scan.

D8 allows either form. The comparison is in
`docs/performance.md#tolerance-characterization`.

A per-symbol tracker on the retry path recovers a time-varying carrier (D9).
An example is a long high-SF packet under thermal drift. At SF11/12 it
removes the payload bins the ramp has crossed.

### 5.4 Acceptance

A 16-bit CRC is a probabilistic check, not an identity. Acceptance is the
frame's own validation: sync word, header checksum, CRC. A shredded packet
passes sync and header but fails its payload, so it costs more tests:

| Case | CRC tests | False-accept exposure |
|---|---|---|
| Clean | 1 | 1.5e-5 |
| Shredded, SF < 11 | 2 | 3.05e-5 |
| Shredded, SF ≥ 11 | up to six | 9.2e-5 |

At SF ≥ 11 both LDRO models are tried on three passes: the predicted ratio,
the zero retry, and the tracked pass. The tracked pass runs inside the second
attempt (D9). The rates are analytic, at 1/65536 per
test. `python/tests/test_crc_exposure.py` counts the tests on the current
path. The predicted LDRO model is tried first (D10).

The target is **≤1e-4 false accepts per candidate reaching the payload CRC**.
The accepted sync set changes the candidate rate, not this exposure (§5.1).
CRC is not authentication. A raw-PHY application needing `<1e-5` must add an
upper-layer MIC.

### 5.5 Measured margins

Two measurements bound the design beyond the gates (§6). The first is on
hardware; the second is synthetic.

**Hardware-noise false alarms.** The Pluto recorded receiver noise at
2.5 MSPS / 12-bit, gain 12 dB, for about 600 s per bandwidth. BW125 had the
LO 200 kHz off the carrier. BW250 and BW500 had the LO on the carrier. The C
streaming detector then replayed each recording, frame-head path on.
Detections per hour:

| BW | SF5 | SF6 | SF7 | SF10, SF12 |
|---|---|---|---|---|
| 125 | 4,340 | 72 | 0 | 0 |
| 250 | 8,553 | 156 | 0 | 0 |
| 500 | 15,953 | 378 | 12 | 0 |

No detection decoded or passed CRC. The totals match a preamble-only
baseline, so the frame-head path adds no measurable excess. Data:
`docs/data/noise/hardware-noise-2026-12-21.json`.

**Clock coverage.** A synthetic sweep shifted the crystal offset. CR1,
SF7/11/12 × BW125/250/500 × 32/255 B ran at the
measured 10% PER point + 3 dB, at −30, 0 and +30 ppm. It decoded
5,396/5,400. An SF11/BW125 confirmation decoded 2,390/2,400. All 14 misses
were SF11/BW125, and no wrong payload decoded. The longest packet,
SF12/BW125/255 B, decoded 100/100 at each offset. Data:
`docs/data/tolerance/clock-coverage-2026-12-21.json`.

## 6. Validation ladder

Commands are in `docs/validation.md#gates`. A rung is complete only on real
evidence, never on intent.

| Rung | What it checks | Gate |
|---|---|---|
| 0 | 204/204 golden vectors, each with an SX1262 `validation` block | complete; evidence rule (§7) |
| 1 | Python short vectors: payload, CRC, encoder symbols | `test_vectors.py -m "not long"` |
| 1-long | Python 255 B vectors | `test_vectors.py -m long` |
| 1-clock | Matched crystal offsets ±30 ppm, ≤2 decodes; carrier-only | `test_clock_offset.py` |
| 2 | Python interop: Pluto TX → RAK RX and RAK TX → Pluto RX, all 96 configurations | `HWSWEEP=all test_interop_hw.py -m hardware` |
| 4 | C decoder vs the same vectors; streaming detector real time; decoder keeps up at `U*` | `ctest`; `lora_stream_bench --all` on the Pluto; `busy_duty.py` at `U*` |
| 5 | C encoder interop | `interop_encoder_c.py` |
| 6 | Impairment envelopes (AWGN, CFO, timing) | not gated |
| D | Detection-only sensitivity, batch and streaming | not gated |
| A | Acquisition vs a true-clock oracle at ±25 ppm | not gated |

The hardware false-alarm rate and clock coverage are measured (§5.5), not
gated.

## 7. Invariants

- Sample rate is an integer multiple of BW; `fs/bw` is the oversampling
  ratio. The canonical captures are 2.5 MSPS / 12-bit / DC-centred.
- All 204 goldens share one TX/RX clock pair. They gate the packet format,
  not the clock range. The clock range is gated synthetically.
- Frame geometry is calibrated on hardware captures. Synthetic frames
  validate an estimator's floor, not the hardware pin (D3).
- A `validation` block is hardware evidence. Never hand-edit, fabricate, or
  delete one.
- For a PHY change, absent hardware is a failure, not a skip.
- SX1262 internals are not observable, so there is no bit-exact stage gate.
  Real-silicon interop validates the encoder.

## 8. Hardware and capture

The Pluto runs a Styx bitstream plus the shesha daemon, not stock firmware.
Stock libiio breaks long LoRa packets (`docs/decisions.md` D1). The 2.5 MSPS
/ 12-bit canonical rate fits USB2 and divides every BW (D2). A RAK11300
(SX1262) is the ground truth for captures and the encoder gate. The rig is
described in `docs/validation.md#hardware-rig`.

## 9. Document map

| Document | Holds |
|---|---|
| `README.md` | What this is, quickstart, known limits |
| `ARCHITECTURE.md` | This file: the receiver design |
| `PROVENANCE.md` | Derivation methodology and data provenance |
| `docs/decisions.md` | Binding choices and rejected approaches (D1…) |
| `docs/lora-phy.md` | The PHY as measured |
| `docs/performance.md` | Sensitivity, tolerance, false alarms, receive cost |
| `docs/validation.md` | Gates, coverage, rig, and measurement rules |
| `docs/data/` | Raw data the docs cite |
