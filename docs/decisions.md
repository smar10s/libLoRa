# libLoRa Decisions

Choices that constrain future work. An entry is a choice a reasonable engineer
could have made differently. If the hardware or the protocol would have forced
the answer anyway, it is not a decision. It belongs somewhere else:

| Content | Home |
|---|---|
| How LoRa or the SX1262 behaves | `docs/lora-phy.md`, with its evidence |
| A bug that must not come back | A regression test, plus a comment where it lived |
| A measurement or method lesson | `docs/validation.md#measurement-rules` |
| Current numbers | `docs/performance.md` |
| A library API contract | The public header comment |

Each entry states **Decision** (what we will and won't do) and **Rationale**
(why). Two fields are optional. **Enforced by** names the gate or test that
fails if the choice is broken; write "convention only" if none does.
**Rejected** lists alternatives already tried and why they failed. A short
choice can be one paragraph.

Entries are not a log. Revise an entry in place; do not add "append" sections,
amendment trails, run counts, or links to plans. When a choice is replaced,
rewrite the entry or supersede it with a new one. Numbers are stable IDs.
Deleted entries are removed, not tombstoned.

Protocol facts are cited by section, e.g. `docs/lora-phy.md#ldro`, not by
number. `scripts/check_decision_refs.py` checks both kinds of reference.

---

## D1: Capture and TX use the shesha path, not stock libiio

**Decision:** All Pluto capture and TX go through the shesha daemon on base
Styx firmware. Python reaches it through `pluto.capture()` and
`tx.transmit()`, using the optional `shesha.client` package. Do not
reintroduce libiio, `iiod`, or `pyadi-iio`.

**Rationale:** The stock Xilinx AXI-DMA cannot stream a LoRa packet cleanly.
Cyclic mode loops one descriptor, whose 23-bit length field caps the buffer at
about 8 MB. Non-cyclic mode chains descriptors, but the gaps between pushes
break preamble sync. So long packets (SF11/12, 255 B) could be neither sent
nor captured. Shesha streams from a 32 MB DDR ring with no gaps. The AD9363
ASIC decimator sets the rate; there is no fabric FIR. Details are in the shesha repository
(https://github.com/smar10s/shesha).

**Enforced by:** convention only. The hardware interop gate exercises the
shesha path but would not notice a second path.

---

## D2: The golden set is 2.5 MSPS / 12-bit, and every file is hardware-validated

**Decision:** The canonical golden set is captured at 2.5 MSPS, 12-bit. Any
capture rate must be an exact point on the programmable lattice. It must also
be an integer multiple of every bandwidth in scope. A sidecar's
`sample_rate_hz` is the hardware readback, never the request;
`requested_sample_rate_hz` is informational. Each golden carries a
`validation` block from a real SX1262 decode of that exact file, never
hand-edited.

**Rationale:** The decoder needs a whole number of samples per chip. At
2.1 MSPS and BW125 that ratio is 16.8, which misaligns every symbol. 2.5 MSPS
gives 20/10/5 for BW125/250/500. At 12 bits it is 7.5 MB/s, well inside the
daemon's ~20–25 MB/s USB2 budget; 4.0 MSPS (12 MB/s) is marginal. Achievable
rates form a discrete lattice (4.0, 3.5, 3.0, 2.5, 2.1 MSPS) that is not
transitive, and 2.1 is the floor. A requested rate is not a measured
one. Every duration derived from it inherits the error.

**Enforced by:** `test_capture_records_readback_rate_not_requested`. The
encoder and decoder reject a non-integer `fs / bw`
(`test_modulate_rejects_fractional_os`). The `validation` block rule is
enforced by `test_every_golden_has_hardware_validation`.

---

## D3: Hardware is the oracle; a shared assumption needs independent evidence

**Decision:** When the encoder and decoder share an assumption, their agreement
proves nothing about it. Settle it with evidence that does not share it. That
means a hardware capture, a hardware decode, or a committed solver run over
captures. When synthetic and hardware results disagree, hardware wins. In
practice:

- Calibrate frame geometry (preamble anchor, data start, read pin) on hardware
  captures. A synthetic frame from our own encoder cannot calibrate it.
- Use synthetic frames only to check an estimator's noise floor, bias, sign,
  and relative behaviour. Re-validate them when encoder geometry changes.
- Cover every branch keyed on payload length with golden vectors on both sides
  of the boundary.
- Prefer a symbol-level gate to a payload gate when the encoder is in question.
  FEC can correct a shared error before the assertion sees it.
- Treat a decoder search result as a vote, not a measurement. Measure a
  physical quantity directly; for example, take SFO from the preamble's
  residual slope.
- Report an estimator's own noise floor alongside any spread across vectors.
  An unexplained spread is an instrument hypothesis until a hardware control
  rules it out.

**Rationale:** Two bugs passed every gate this way. The sub-2-byte CRC was a
shared encoder/decoder guess that no vector spanned, and hardware disagreed.
The one-chip data-start error hid because the read pin had been calibrated on
synthetic frames from the same encoder. A residual search grid absorbed the
difference. Both surfaced only against hardware. Likewise, the 204 goldens
share one TX/RX clock pair. They gate the packet format, not the clock range,
which needs its own gate.

**Enforced by:** the golden vectors (including the len 1/2 set), the encoder
symbol gate (`test_encode_symbols_match_capture`, C `test_symbols`), and
hardware interop. The synthetic controls are `test_synthetic_geometry.py` and
`test_frame_timing_estimator.py`. Where to calibrate is convention.

**Rejected:** Treating a synthetic frame as geometry evidence; it shares the
model under test. Accepting "per-packet physical scatter" inferred from a
decode vote.

---

## D4: The coding layer is derived from captures by committed solvers

**Decision:** Every coding-layer map is recovered from the capture corpus by a
committed solver. The maps are the Gray map, Hamming, interleaving, header
block, header checksum, CRC, whitening, and LDRO layout. A solver searches a
candidate space and must find exactly one fit. Solvers do not import the
coding modules. The SX1261/2 datasheet is cited only for parameters no
capture can observe. No other implementation is a source or a cross-check. A
map with no solver is an unverified constant.

**Rationale:** The goldens pin end-to-end behaviour but not the maps between
stages. A corpus designed to isolate each stage lets each map be solved rather
than inherited. That makes the provenance claim checkable (`PROVENANCE.md`).
It also catches real errors. A 64-byte whitening table once left longer
payloads un-whitened. A solver over an underdetermined header model satisfied
our own decoder but not the hardware. The spec is `docs/lora-phy.md`; the
derivation is in `PROVENANCE.md`.

**Enforced by:** `test_derivation.py`, which runs every solver on the shipped
bins and compares each result with the library.
`test_whitening_derived_from_capture` (marker `long`) repeats the whitening
solve on the 255 B goldens.

---

## D5: The final interleave block is don't-care

**Decision:** The encoder zero-pads the final interleave block. It does not
reproduce the SX1262's filler codewords. No gate requires the final block to
match a capture, and a final-block mismatch is not a bug.

**Rationale:** The SX1262's filler is not a function of the payload
(`docs/lora-phy.md#final-block-filler`). A decoder reads only `payload_len`
bytes' worth of nibbles, so it never reads the filler. Zero-padding is
equivalent everywhere it matters.

**Enforced by:** the symbol gates (Python and C) exclude the final block by
design. Interop proves the RAK decodes zero-padded frames.

**Rejected:** Deriving the filler from a whitening continuation. The observed
nibbles do not fit one.

---

## D6: The receiver is two budgets — a real-time detector and a bufferable decoder

**Decision:** The receiver's two performance budgets apply to the **streaming**
receive path — the product path: the radio API
(`include/liblora_radio/radio.h`), as the Pluto backend runs it. Batch decode
(`lora_decode_iq`), capture-file replay, and offline benchmarks are validation
and measurement support; they have no real-time or duty budget.

The budgets target the Pluto's Zynq-7010. A host is assumed to outperform
it, so no host minimum is stated.

On the streaming path a **detector** runs over every sample and must keep up
with the capture rate under traffic at the target channel utilization; that
is a hard gate. A **decoder** runs once per detection. It is gated on average
throughput at that utilization, `U* = 1/(2e) ≈ 18.4%`, the pure-ALOHA goodput
peak. It is not gated per packet. The detector emits candidate windows; the
decoder is a pure function of one window. Python and C share this split,
though Python has no real-time target.

The two budgets add on any core they share. The Pluto backend gives each its
own core: the detector on one, the decoder on the other. Running both inline
on one core requires `rt + U* / duty ≤ 1`, with `rt` measured under traffic.
The core library spawns no threads; a host that embeds it places the two
budgets itself.

Do not add detector work that scales with payload length or decoder search
width. A false detection may trigger only a bounded decode. Duty measured on
a capture known to hold a packet is a decoder metric, not receiver
capability.

**Rationale:** LoRaWAN is pure ALOHA. Goodput peaks near 18.4%, so a channel
packed back to back is not a useful state. Packets are long relative to the
capture rate, so buffering turns a per-packet deadline into an average
throughput limit. The detector has no such escape: it must beat real time or
the ring overruns. Batch work is offline: it has no capture ring to overrun
and no packet deadline, so charging the streaming budgets to it would gate an
offline convenience path.

**Enforced by:** `test_split.py` (the detector does no FEC and is
payload-independent) and the C split round-trip test. The budgets themselves
are measured on the streaming path by `lora_stream_bench` (detector real
time) and the shipped-path load gate at `U*` (`busy_duty.py`), not gated in
CI. `lora_bench` is an offline batch benchmark.

**Rejected:** 100% per-packet duty; it conflates the two budgets. A single
combined duty metric; it cannot tell a slow decoder from a detector that
misses real time. Gating each budget alone on a shared core; together they
allowed up to two cores' work on one, and the backlog grew at `U*` on the
Pluto at SF12/BW500 (`docs/performance.md`).

---

## D7: Acquisition measures the frame; it does not search for it

**Decision:** Acquisition estimates symbol timing and carrier offset jointly,
from the preamble, the sync chirps and the SFD. It then resolves the payload
with one integer payload-bin rotation. The fractional carrier residual is
estimated, not searched; the decode path tests zero residual. Frame geometry
is a measured constant of the frame model (`docs/lora-phy.md#frame-geometry`),
not a search axis. A geometry error is fixed in the model, never absorbed by
widening a grid. The wide fractional grid is a measurement control only.

The joint solve knows the SFD offset only to half a symbol. The decoder
resolves that alias by scoring the eight-symbol header block at the solve and
its two half-symbol aliases, and keeping the sharpest. This is a measurement
of the frame, not a search: it runs before any CRC and adds no decode
attempt.

Frame timing is carried into every symbol read at the estimate's own
resolution. It is not rounded to the input sample grid. At one sample per
chip that rounding alone costs up to half a chip, which is the edge of the
timing plateau. The read pin is unchanged; it is applied before the fraction
is taken, not after.

A new estimator is checked against the current decoder over every golden
before it lands. A pin or geometry change must clear every golden and hold
the low-SNR margin. D3 says where to calibrate.

**Rationale:** Timing, integer carrier offset, and payload rotation alias into
one degree of freedom. Searching them as a product
multiplies cost and false-accept chances without adding coverage. Timing alone
cannot separate timing from carrier offset. A matched filter that assumes zero
offset cancels under the hundreds of bins of offset the captures carry. Twice,
a search hid a model error. The residual grid absorbed the one-chip data-start
offset. Later a −0.75-bin entry absorbed a read-pin error at low
oversampling. With each fixed in the frame model, every golden and the
±30 ppm clock gate pass at a single zero residual.

Over-the-air captures at one sample per chip show it. A rounded read missed
packets that decode at two samples per chip. Carrying the fraction into the
read recovered them, with no search. Folding the fraction into the carrier
correction did not. At one sample per chip, a delayed chirp is not a pure
tone shift.

**Enforced by:** neither decoder has a timing span or rotation grid. A clean
packet costs one CRC test (`test_crc_exposure.py`). The goldens and the clock
gate run at zero residual. A one-sample-per-chip receive test runs in
Python and C over those captures (`python/tests/test_one_sps.py`,
`test_acquire_one_sps`). The `alias` capture under a BW125 sender must decode
at every sample shift in both, which is only true when the alias is resolved
from the header block; the resolution adds no CRC test.

**Rejected:** A wide integer fallback "for safety"; it aliases timing and
rotation. A rotation grid beyond `{0}`; it aliases the timing offset.
Re-centring the pin on clean-decode coverage alone; it passes the goldens but
fails the low-SNR margin. A fractional ladder that masks a geometry error.

---

## D8: Predict the sample-clock ratio once; at most two decode attempts

**Decision:** The detector runs on unmodified samples and emits a candidate
window (D6). On a coherent radio one crystal drives both the LO and the ADC,
so the measured carrier offset predicts the sample-clock ratio. The decoder
predicts that ratio once. It maps the frame position it already measured
into the corrected timebase. It does not re-run the detector or widen any
grid. Each attempt solves the frame there and decodes once at zero residual.
Python resamples the window; C folds the ratio into its reads, which saves
the second window's memory. On failure it retries once at zero clock offset. Each attempt may test both LDRO
models (D10).

A streaming receiver decodes the detection it already has. It does not call
the batch detect-then-decode entry on the window. A consistently implemented
fused dechirp read is an acceptable alternative to resampling. Whole-input
per-hypothesis resampling is a measurement arm only.

The envelope is a coherent, on-channel radio with a constant offset over the
packet. A carrier-only offset (LO detune) is outside it but is covered by the
zero retry. Time-varying drift is handled by the carrier tracker (D9).

**Rationale:** A paired A/B on one detection window and one measured prior
compared the options. A consistent fused read equalled the true-clock arm.
Re-detecting after the resample lost; mapping the coarse lock was at least as
good and needs no second scan. A carrier-only control fails on every corrected
arm and passes with no correction, so the zero retry is required. Measurements
are in `docs/performance.md`.

**Enforced by:** `test_clock_offset.py` asserts at most two decode attempts
per candidate at ±30 ppm and keeps the carrier-only case. The C mirror,
`test_acquire`, checks decoding at each offset. It does not count attempts;
the C limit holds by construction. A gate that accepted four probes would pass one; keep the
limit at two.

**Rejected:** A blind per-hypothesis ppm ladder with a two-vote quorum. It
searches a property of one bench and costs packets. Re-detecting after the
window resample; it adds a scan without gain.

---

## D9: A per-symbol carrier tracker covers drift, on the retry path only

**Decision:** At SF11 and SF12, when the ordinary decode fails, the receiver
runs a per-symbol carrier tracker. It measures the residual slope from the dechirped symbols,
splitting each symbol at the chirp wrap. It removes the integer payload bins
the ramp has crossed, up to 8 bins. It rejects a noisy or carrier-only
sequence. It runs on the zero-offset attempt only. The constant-offset path
(D8) stays first, so a clean packet never pays for it.

**Rationale:** The SX1261/2 datasheet (Rev 1.2, §4.1.2) allows a total drift of
`BW / (3 · 2^SF)` over a packet, and 16 times that with LDRO. A preamble-only
estimate reaches about 0.75× of the LDRO bound, because the packet's tail
crosses a payload-bin boundary. The tracker reaches the full bound for every
supported config (1.91–2.00× for the LDRO configs at 32 B). It adds no search
axis: the residual is measured, and CRC is still the only acceptance. A
shredded frame costs up to six CRC tests (9.2e-5, under the 1e-4 target).

**Enforced by:** `test_linear_drift_within_envelope` and the C "drift bound
(tracker)" test. The two-attempt limit (D8) still holds. Python and C share
the gate, not the code.

**Rejected:** Tracking every symbol by default; it charges the clean path for a
failure case. A wide drift-slope search; it adds a search axis and a
false-lock surface. Re-estimating mid-packet from decoded payload symbols; it
is fragile when the tail is already wrong.

---

## D10: Accept on sync word, header checksum, and CRC; CRC-off only by opt-in

**Decision:** A frame is accepted on three checks at the single estimated
clock: sync word, 5-bit header checksum, and payload CRC. There is no
multi-vote quorum. A CRC is required by default, so a header announcing no CRC
is rejected. With the caller's explicit opt-in, such a frame is returned with
`has_crc = false` and is never reported as CRC-OK. At SF ≥ 11 the decoder
first tries the LDRO setting the SX1262 rule predicts for `(sf, bw)`. The
other setting is a fallback for a transmitter that breaks the rule; keep it
unless every supported transmitter is shown to follow the rule.

The accepted sync set may be any subset of the 256 bytes; no cap applies to
frames that require a CRC. Set size changes how many noise candidates reach
the header and CRC, not the per-candidate CRC exposure. Expected false accepts
per hour equal payload-CRC tests per hour divided by 65536. With
`allow_crc_off`, no CRC filter remains: header-valid frames are accepted on
the header checksum alone, so keep the accepted set small or leave CRC
required on a noisy channel.

**Rationale:** The header checksum rejects a plausible-looking misaligned
header. Alone, though, it admits on the order of 10² false frames per hour on
SF5/BW500 noise. The payload CRC is the last false-positive filter, but it is
not authentication. The target is ≤ 1e-4 false accepts per candidate reaching
the CRC (`ARCHITECTURE.md` §5.4). Trying the predicted LDRO setting first
saves a CRC test on every clean LDRO packet. It also closes a path where the
wrong model collides first.

**Enforced by:** `test_sync.py` (wrong sync word rejected),
`test_crc_off_is_opt_in`, `test_crc_exposure.py` (CRC tests per candidate),
and `test_decode_tries_the_predicted_ldro_model_first`.

**Rejected:** Two-vote acceptance; it patched over a many-hypothesis search.

---

## D11: The preamble length is measured, not assumed

**Decision:** The receiver measures each packet's preamble from its run of
up-chirps. The detector holds while the run keeps its quorum, so one preamble
gives one detection at any length. The decoder looks for the SFD just past
the run's end. When the run misses the quorum, it ends at the packet's frame
head instead (see D12). No stage counts a default length, and no caller
supplies one.

**Rationale:** An SX126x sends whatever preamble it is asked for, and
deployments vary: Meshtastic uses 16. A receiver watching many configs
cannot know the length ahead of time. A fixed 8-slot hold fires twice on a
16-symbol preamble and about seven times on 64. A fixed SFD search range
misses the SFD of a 16-symbol preamble. Over-the-air captures at preamble 16
missed from their first detection with a fixed range. They decode once the
SFD is found from the run. The quorum's end comes first because it holds at
lower SNR. Ending every run at the frame head lost nearly every packet near
the noise edge.

**Enforced by:** one detection per packet at preamble lengths 8, 12, 16 and
64, in batch and streaming. The preamble-16 captures decode from their first
detection. A covered preamble decodes from an outside detection
(`test_frame_head`, in Python and C).

**Rejected:** A caller-supplied length; it is wrong for a mixed scene. A
wider fixed SFD range; it only moves the limit. Ending every run at the
frame head; it fails near the noise edge.

---

## D12: A preamble another packet covers is found by its frame head

**Decision:** The detector emits a candidate from a preamble that holds its
quorum, or from a confirmed frame head. A frame head is an accepted sync
byte's two chirps and the SFD, scored together on one measured grid. A frame
head near a preamble run's end is that run's packet, and gives no second
candidate. The decoder's carrier estimate keeps the largest group of agreeing
chirps. Its value comes from the preamble chirps when enough agree: two
early ones, or the one just before the sync word. So a louder packet over the rest of the preamble does not move it. A
group of sync chirps alone sets its own value. The decoder looks for a frame
head only when the run misses the quorum, only inside its window, and keeps
the first head past the detection. That look is a bounded scan in time, not a wider timing, carrier or
rotation grid (D7). It adds no decode attempt (D8) and no CRC test (D10). The
frame path costs the same per slot on a payload as on noise, so its cost grows
with air time, not with payload length or decoder search width (D6).

The frame path runs only for an accepted set of at most four distinct sync
chirp pairs. The uncapped set of D10 applies to the preamble path alone. Its
cost grows with each pair. A wider set, such as all 256 bytes, is
preamble-only. Private, LoRaWAN and Meshtastic
together need three pairs.

Two decodes whose ends lie within a symbol are one packet; the caller drops
the second. A false short preamble run can decode the next packet, which that
packet's frame head then decodes again.

**Rationale:** In a collision the frame head survives when the preamble does
not. A looser preamble rule costs at least ten times the noise rate, and top-3
agreement about 200 times at SF7. On hardware, a weak packet whose preamble
another covers decoded far more often than on the SX1262; counts are in
`docs/performance.md`. The SX1262 needs four clean preamble symbols; this
needs one. White noise gave no
frame-head candidate in an hour at SF5, SF7 and SF12, so the frame path adds no
measurable noise rate. The sync chirps help choose the frame, and set the
carrier only when no preamble chirp agrees. At SF5 and one sample per chip
they read up to 0.7 bins off the preamble. All 256 bytes gave no noise
candidate either, but cost far more CPU.

**Enforced by:** `test_frame_detector.py` (case C decodes both packets once
each, at 0 and ±30 ppm per packet; no frame heads in noise; off above four
pairs), `test_frame_head.py`, `test_sfd_solve.py`, and every vector and clock
gate. The C mirror is `test_frame_head` (batch and streaming; noise detections
identical with the path on and off; the same-packet rule).

**Rejected:** A caller-supplied preamble bin with a guided estimator;
it failed on clean single packets. Top-k preamble
agreement; it multiplies the noise rate. Letting the sync chirps set the
carrier value; it broke two SF5 one-sample-per-chip captures.
