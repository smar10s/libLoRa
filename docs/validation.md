# Validation

How libLoRa's correctness is established, what each gate covers, and the rig
the hardware gates run on. Hardware is the oracle (`docs/decisions.md` D3). A
claim is true when an SX1262 or a capture from one agrees. Agreement between
two of the project's own models is not enough.

Abbreviations: SF, BW and CR are spreading factor, bandwidth and coding rate.
LO is the local oscillator, the radio's tuned centre frequency. A RAK is a
RAK11300 board, which carries an SX1262. A golden is a reference capture an
SX1262 has decoded on replay. U* is the 18.4% channel load the decoder must
sustain (`docs/performance.md#definitions`).

## Gates

A gate is a command that fails loudly. An absent capture, board, or binary is
a failure, not a skip. Python is 3.12 or newer, run from the repository root
inside the `.venv` from the README quickstart.

The golden IQ is a release asset. Fetch and verify it once per checkout:

```bash
python scripts/fetch_captures.py           # 204 goldens, about 4 GB
python scripts/fetch_captures.py --short   # 108 short vectors only
```

The short golden gate runs with either fetch; the 255 B gate needs the full 204.

### Offline

| Gate | Checks | Command |
|---|---|---|
| Session gate | References, fast Python tests, C build and suite | `python scripts/session_gate.py` |
| Python goldens, short | Payload, CRC, and encoder symbols for 108 captures | `PYTHONPATH=python python -m pytest python/tests/test_vectors.py -m "not long" -n auto` |
| Python goldens, 255 B | The same for 96 captures | `PYTHONPATH=python python -m pytest python/tests/test_vectors.py -m long -n 4` |
| Clock gate | Exact payload across a ±30 ppm crystal offset, in at most two decodes | `PYTHONPATH=python python -m pytest python/tests/test_clock_offset.py` |
| Python suite | Everything above plus unit tests | `PYTHONPATH=python python -m pytest python/tests --no-hardware` |
| C suite | The goldens and the one-sample-per-chip captures through the batch receiver; the goldens through the shipped receive engine; the loopback radio API; encoder symbols; units | `ctest --test-dir build --output-on-failure` |
| C, sanitizers | The C suite under the address and undefined-behaviour sanitizers | see below |
| C, threads | The C suite under the thread sanitizer | see below |
| C, 32-bit ARM | The C suite as Pluto code, under emulation (about 25 min) | `scripts/test_arm.sh -j 8` |
| Derivation | Every coding map re-solved from captured bins | `PYTHONPATH=python python -m pytest python/tests/test_derivation.py` |
| References | Every decision, section, and path a document cites exists | `python scripts/check_decision_refs.py` |

Each 255 B worker holds about 300 MB of IQ, so cap the workers with `-n 4`.

Configure the C build in a fresh directory:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

The sanitizer builds each use their own directory:

```bash
cmake -S . -B build-asan -DLIBLORA_SANITIZERS=ON
cmake --build build-asan --parallel
ctest --test-dir build-asan --output-on-failure

cmake -S . -B build-tsan -DLIBLORA_TSAN=ON
cmake --build build-tsan --parallel
ctest --test-dir build-tsan --output-on-failure
```

`scripts/test_arm.sh` needs Docker and the `styx-firmware` image. The image is
built once from the shesha checkout:

```bash
cd ../shesha
docker build -t styx-firmware -f ./firmware/platforms/styx/firmware/docker/Dockerfile \
    ./firmware/platforms/styx/firmware/docker/
```

The FFT backend is vDSP on macOS and FFTW3 elsewhere. Do not add `-n` to a
pytest run that collects hardware tests; they need one process.

### Hardware

These need the rig below. Run them one process at a time.

| Gate | Checks | Command |
|---|---|---|
| Clock survey | The Pluto's crystal against the RAK; must be within ±30 ppm | `PYTHONPATH=python python python/tools/clock_survey.py --rak 0B53 --rounds 3 --gap 5` |
| Python interop | Python encoder to RAK, and RAK to Python decoder, over shesha, all 96 configs | `HWSWEEP=all PYTHONPATH=python python -m pytest python/tests/test_interop_hw.py -m hardware` |
| C encoder interop | C encoder on the host, sent through shesha, decoded by the RAK | `PYTHONPATH=python python python/tools/interop_encoder_c.py all` |
| C decoder interop | RAK to the C batch decoder on the host, over shesha | `PYTHONPATH=python python python/tools/interop_decoder_c.py all` |
| Radio test | The shipped radio API on the Pluto, both directions, RX after TX, a 14 s frame | `PYTHONPATH=python python -m pytest python/tests/test_radio_hw.py -m hardware` |
| Soak | Every config, both directions, on the shipped radio path | `PYTHONPATH=python python python/tools/soak.py --hours 4` |
| Load gate | Detector real time and decode backlog at the channel load U* | `PYTHONPATH=python python python/tools/busy_duty.py ...` (`docs/performance.md`) |

Without `HWSWEEP=all`, the Python interop runs a representative subset. Two
variables select 255 B payloads:

| Variable | Used by |
|---|---|
| `HWPLEN=255` | `test_interop_hw.py` |
| `PLEN=255` | The `interop_*.py` tools |

One soak cycle (`--cycles 1`) is the all-config gate for the shipped path.
`--preamble 16` checks that the receiver measures a longer preamble.

The C interop tools run `build/tools/lora_tx` and `build/tools/lora_rx`. Those
build only when the shesha C client is at `../shesha/client/c`.
`LORA_TX_BIN` and `LORA_RX_BIN` point the tools at other binaries.

The ARM tools for the Pluto gates are built with `scripts/build_arm.sh`. It
needs Docker and the `styx-firmware` image from the shesha checkout.

### Evidence rule

The `validation` block in each golden sidecar records a real replay of that
exact file to an SX1262. It is never hand-edited, invented, or removed. A
change to the decoder, encoder, or radio path merges only with its gate green
and hardware evidence recorded.

## Coverage

What tests each path, and why a cell is empty.

| Path | Runs on | Offline | Hardware |
|---|---|---|---|
| Python batch receive (oracle) | host | 204 goldens; one-sample-per-chip captures (`test_one_sps.py`); clock gate | Python interop |
| Python transmit | host | encoder symbols vs goldens | Python interop |
| C batch receive | host | 204 goldens; one-sample-per-chip captures (`test_acquire_one_sps`) | C decoder interop |
| C batch receive | Pluto | the same, under ARM emulation | none (1) |
| C streaming detector | host | synthetic streams (`test_stream`, `test_stream_window`, `test_detector`, `test_frame_head`) | none (2) |
| Radio receive engine | host | 204 goldens (`test_radio_goldens`, `test_radio_goldens_long`); worker, pump and channel units (`test_radio_worker`, `test_radio_pump`, `test_radio_channel`) | none (2) |
| Radio API, loopback | host | device, channel and lane contract (`test_radio`) | none (2) |
| C streaming receive, radio API | Pluto | the above, under ARM emulation | radio test, soak (gate), load gate |
| C transmit | host | modulator, encoder symbols | C encoder interop |
| C transmit, radio API | Pluto | modulator under ARM emulation | radio test, soak (gate) |

1. No shipped caller runs the batch receiver on the Pluto. The emulated suite
   covers its code. The streaming path that ships is gated by the radio test
   and the soak.
2. The host has no radio backend except the loopback, which synthesizes its
   own frames. The golden test drives the same receive engine the Pluto uses.

Some things only hardware shows:

| Behaviour | Why it needs hardware | Gate |
|---|---|---|
| DMA timing and ring overruns | Emulation has no direct memory access (DMA) engine | load gate, soak |
| Transmit pacing against the DAC | Only the real digital-to-analog converter (DAC) drains at its rate | radio test (14 s frame), soak |
| Over-the-air decode by an SX1262 | The SX1262 is the oracle | every hardware gate |
| Detector false alarms on real noise | Receiver noise is not white | `docs/performance.md` |

Not covered by any gate: range, ambient temperature, many crystals at once,
and collisions beyond the cases in `docs/performance.md`. README lists the
limits.

## Hardware rig

```
  RAK11300 (SX1262)  ── over air, ~30 cm ──  ADALM-Pluto
```

No cables or external attenuators. Both Pluto ports and the RAK have
antennas. The RAK at 22 dBm decodes without extra gain. Set the Pluto's TX
power 10–20 dB below full scale, or the SX1262 saturates. The host tools and
the on-device probe both default to 20 dB of TX attenuation.

The lab has three RAK11300s, with USB serial suffixes `0B53`, `8653` and
`8A4B`. Most gates use one board, `0B53`. The collision runs use two senders
(`8653`, `8A4B`) and one listener (`0B53`).

### Pluto

The Pluto runs a Styx bitstream and the shesha daemon
([smar10s/shesha](https://github.com/smar10s/shesha)), not stock ADI firmware.
Styx is a custom Pluto FPGA image plus a hardware abstraction layer (HAL).
shesha is a streaming daemon that runs on it. Stock firmware's DMA path cannot
carry the long frames (D1). Host capture and transmit go through shesha's
client. The on-device tools talk to the radio directly through the Styx HAL.
They stop the daemon while they run.

Stock ADI firmware and libiio was not used. Its TX descriptor limit and
inter-buffer gaps break long LoRa packets. Receive is less demanding: batch
decode, and 2.5 MSPS RX over USB2/libiio on a host, or the C library on-device
with libiio, should work but are untested. The repository's tools do not
provide either path.

- **Rate.** 2.5 MSPS, 12-bit. Every bandwidth divides it, and the radio's own
  decimator produces it exactly (D2).
- **Deploy.** From the shesha checkout: `make deploy && make run`. A power
  cycle removes the daemon; deploy again.
- **CPU1.** The second Cortex-A9 core must be online; the decode worker runs
  there. `fw_setenv maxcpus 2` sets the boot variable that enables it. Reboot
  after setting it.
- **Memory.** `/tmp` is a small tmpfs (120 MB on the lab unit). The 255 B
  SF12/BW500 receiver peaks at 136 MB resident (`docs/performance.md`). Clear
  `/tmp` before a long run.
- **Frequency.** Goldens are centred on the channel. Replay at Pluto LO equal
  to the sidecar's `freq_hz`.
- **Retune transient.** Any LO write makes the radio's DC tracker settle.
  Discard at least 150 ms before measuring a tone. The margin is empirical.
  Its record, from an unpublished tool, is
  `docs/data/phy/retune-dc-transient-2026-12-16.json`.
- **SSH.** About one login in sixty is refused at random. The harnesses
  retry setup and count a refused case as transport, not radio.
- **Transmit drain.** shesha acknowledges an IQ stream before it emits it.
  A transmit waits for the daemon to report no active stream before it ends.

### RAK11300

A RAK11300 (SX1262 on RP2040) on a RAK19007 base. Tools select it by USB
serial: `RAK_SERIAL=0B53` picks the board that recorded the goldens, and
`RAK_PORT` names a device path. A sole attached board is used without either;
with several attached, the golden `0B53` board is preferred.

Flashing needs `arduino-cli`, the RAKwireless RP2040 core
(`rakwireless:mbed_rp2040`, 0.0.7 tested), and the SX126x-Arduino library
(2.0.32 tested; it pulls RPI_PICO_TimerInterrupt). The board index URL is in
`arduino-cli.yaml`. Install the library
with `arduino-cli lib install SX126x-Arduino`. The board name is
`rakwireless:mbed_rp2040:WisCoreRAK11300Board`. Flash the Interop sketch from
inside `firmware/`:

```bash
cd firmware
make flash SKETCH=Interop PORT=/dev/cu.usbmodemXXXX
```

It boots in receive and prints `READY INTEROP2`. The harnesses refuse any
other banner. If the board stops answering serial, reflash it.

| Command | Effect |
|---|---|
| `SF=5..12`, `BW=0..2`, `CR=1..4` | Spreading factor; 125/250/500 kHz; coding rate |
| `CRC=0\|1`, `PRE=N`, `SYNC=0xNN` | Payload CRC; preamble (12 minimum at SF5/6); sync byte |
| `LDRO=1`, `FREQ=N`, `PWR=-9..22` | Force LDRO on (a diagnostic; the Python harness allows it at SF7-12 only); frequency in Hz; TX power in dBm |
| `PAYLOAD=HEX`, `TX` | Set the payload; send one packet |
| `CW=1..60` | Unmodulated carrier for N seconds |
| `STATUS`, `IDENT` | Print the configuration; print the banner |

A receive prints `RX <len> <rssi> <snr> <t_us> <hex>`. A CRC failure prints
`RXERR CRC ...` and a header failure `RXERR HDR <t_us>`.

The SX1262 needs about 1.5 s after a bandwidth change before it receives on
the new setting. It also cannot receive for about 1.5 s after its own
transmit.

### Clock

All goldens came from one TX/RX pair, so they cover one crystal offset. Run the
clock survey before and after a hardware session and record both. The SX1261/2
datasheet (Rev 1.2, §3.4) expects ±30 ppm; above that, the rig is out of
specification. A Pluto whose clock is corrected does not cancel a golden's
capture offset. An SF12/BW500 replay may then fail; the file stays valid.

## Measurement rules

Each rule guards against a known measurement error.

### What to measure

- **Measure the path that ships.** A budget is timed on the entry point a real
  caller uses. Name the entry point and the buffer source. When a bench and
  the shipped path disagree, profile the shipped path's stages first.
- **Test every target the code compiles for.** Code under an architecture
  guard runs only where that guard holds. The 32-bit ARM suite exists for it.
- **A transmitter must outpace its DAC.** Short frames fit in the prefill and
  hide a slow modulator. Test the longest frame at the slowest setting.
- **One rig is one test point.** More vectors from the same TX/RX pair add no
  coverage on what the pair holds fixed. Sweep that axis synthetically. Move
  the carrier and sample clock together, as one crystal does.
- **Long packets discriminate timing.** Clock drift accumulates over a frame.
  A short packet decodes across a much wider read-timing band, so only 255 B
  packets prove a timing constant.
- **Measure in the domain the decoder reads.** Instrument the signal after
  every resample and decimation. Report a continuous margin, not only pass or
  fail; near a rounding edge pass/fail is a coin flip.

### Synthetic versus captured

- A synthetic frame is right for an estimator's own noise floor and for
  relative behaviour.
- Absolute frame geometry is calibrated on captures. A synthetic frame shares
  the encoder's model and can hide a geometry error.
- Decode cost on synthetic IQ matches captures only with a matched crystal
  offset, matched noise, and a frame-length window.
- Report the estimator's own floor beside any spread across captures. Do not
  read that spread as physical scatter.

### Statistics

- **Report several runs.** Run-to-run spread on the Pluto is about 4%. One
  run claiming a change under 10% is noise.
- **A CRC pass is probabilistic.** Record the false-accept exposure with any
  acceptance change (`ARCHITECTURE.md` §5.4). Do not add a vote to cover a
  search; make the right hypothesis first.
- **A generator's period caps a noise run.** Past the period the events
  repeat. Use a long-period generator, record the seed, and sum independent
  runs.
- **An environmental cause needs an A/B.** Vary only the suspected factor and
  report both pass rates. A plausible mechanism is not evidence.
- **A timeout is not a verified failure.** Report it as a timeout.

### On the Cortex-A9

- **Stay in `float` on the hot path.** The A9's double-precision unit is
  scalar only; NEON cannot vectorize a `double` loop.
- **Keep runtime `%` and `/` out of per-sample loops.** The A9 has no integer
  divide, so each becomes a library call of 30–40 cycles.
- **Profile before vectorizing.** A short reduction pays for lane management;
  a strided gather can cost more than it saves.
- **Track an argmax index in the loop.** Re-deriving it from the value can pick
  a different bin when the compiler fuses the arithmetic differently.
- **Factor phase into short tables or recurrences.** A large phase argument
  loses precision before the sine is taken. Per-chip tables and re-anchored
  recurrences are both faster and more accurate.

## Reproducing results

Every published number in `docs/performance.md` names its conditions and,
where a data file exists, cites it in `docs/data/`. The derivation in
`PROVENANCE.md` reproduces from `docs/data/derivation/bins.jsonl` alone. The
extra capture sets are release assets: the derivation corpus, the SF5/6
discovery set, and a 2.5 MSPS BW250 set used for the os=2 investigation.

```bash
python scripts/fetch_captures.py --set derivation
python scripts/fetch_captures.py --set all     # every set, about 18 GB
```
