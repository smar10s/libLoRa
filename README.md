# libLoRa

An independent LoRa PHY in Python and C, with a focus on the ADALM-Pluto SDR.

Most of the code is LLM produced. Independent means independent of any other implementation: behaviour comes from this project's hardware captures and the Semtech SX1261/2 datasheet. Every coding map ships with its solver and symbol bins.

## Features

- Python reference for high-level work and prototyping; optimized C library for real-time use on Zynq-7010 SDRs (cross-built for Cortex-A9 with NEON/FFTW3; Accelerate/vDSP on macOS).
- SF5–SF12, BW 125/250/500 kHz, CR 4/5–4/8, 1–255-byte payloads.
- Transmit and receive on the Pluto: encoder, modulator, and streaming radio API for both directions. Both directions pass the 4 h all-config soak against an SX1262 (`docs/performance.md#soak-verification`).
- Split Pluto path: signal-rate detector on one core, decoder on the second. Worst `os=1` window decode is below time on air (SF12/BW500, 8 B: 182 ms vs 248 ms).
- At 2.5 MSPS the decoder is gated at the 18.4% pure-ALOHA goodput peak (U*); individual decodes can still exceed time on air. See `docs/performance.md`.
- AWGN sensitivity within 1 dB of the theoretical bound, SF5–SF12 (10% PER, CR1, 32/255 B).
- Validated captures, coding-map solvers, and documentation for other LoRa work.

## Caveats

- Narrower bandwidths, implicit-header mode, and scanning across configurations are not supported (`docs/lora-phy.md#scope`).
- The receiver expects a coherent, on-channel signal with a constant sample-clock offset per packet; carrier drift is tracked on retry, sample-clock drift is not (`ARCHITECTURE.md` §2).
- Payload length is unknown at detection, so a window waits for the longest frame at the configured CR; a 32 B SF12/BW125 packet reports about 10 s after it ends (`ARCHITECTURE.md` §4).
- A corrupted payload with valid sync and header still passes the CRC with probability up to 9.2e-5, and this layer has no authentication (`ARCHITECTURE.md` §5.4).
- Sensitivity is synthetic AWGN, not range; ambient temperature, multi-crystal hardware, and collisions beyond the covered-preamble case are unmeasured (`docs/validation.md`).
- SF5/6 are SX126x-only; SX1276 compatibility is not claimed (`docs/lora-phy.md#scope`).

## Requirements and install

Python needs 3.12+ and numpy. C needs a C17 compiler, CMake 3.20+, and an FFT backend: Accelerate/vDSP on macOS, single-precision FFTW3 (`libfftw3f`; `libfftw3-dev` on Debian/Ubuntu, GPL-2.0-or-later) elsewhere. The PHY runs on raw IQ with no hardware or daemon dependency. The Pluto helpers need the `pluto` extra (`shesha` client and `pyserial`); RAK helpers need `pyserial`. Dependency licences are listed in `PROVENANCE.md`.

The Pluto streaming path requires the [styx](https://github.com/smar10s/styxsdr) bitstream (custom FPGA image and HAL) and the [shesha](https://github.com/smar10s/shesha) daemon; the `radio_rx`/`radio_tx` examples run on the Styx HAL with the daemon stopped. This setup is the main entry barrier, and the tools here do not provide another path: stock ADI firmware and libiio cannot reliably transmit long LoRa packets, because its TX descriptor limit and inter-buffer gaps break preamble sync. Receive is less demanding, and stock libiio should work for capture and decode (untested). If you only want to decode or monitor LoRa, Python or a C compiler is enough. See [Pluto build](#pluto-build) and [`docs/validation.md#pluto`](https://github.com/smar10s/libLoRa/blob/main/docs/validation.md#pluto).

Python and C, from the repo root:

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e "python[dev]"           # add ,pluto for Pluto and RAK helpers
python scripts/fetch_captures.py       # golden IQ, about 4 GB
PYTHONPATH=python python -m pytest python/tests --no-hardware

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
python scripts/session_gate.py         # fast offline Python and C snapshot
```

## C API

| Header | CMake target | Use |
|---|---|---|
| `include/liblora/liblora.h` | `lora_phy` | Encode, modulate, detect, and decode; batch and streaming |
| `include/liblora_radio/radio.h` | `lora_radio` | Streaming transmit and receive on a radio front end |

`lora_radio` links `lora_phy` itself. To use the library from another CMake project:

```cmake
set(LIBLORA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LIBLORA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LIBLORA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory(libLoRa)
target_link_libraries(my_app PRIVATE lora_radio)   # or lora_phy
```

`lora_decode_iq` decodes a buffer of IQ, such as a capture file; the streaming detector takes IQ in chunks and returns detection windows to decode. The sample rate must be a whole multiple of the bandwidth; on the Pluto the channel stream rate must also divide the device rate. The radio API splits a front end into a device, RX channels (PHY settings, centre offset, stream rate), and TX lanes (scheduled frames). Keep a channel off the LO so the radio's DC offset falls outside the LoRa band. The loopback backend runs the radio API on the host without hardware (`lora_radio_loopback_open`, `lora_radio_loopback_advance`); the Pluto backend drives one half-duplex channel through the Styx HAL. The public headers state the full ownership and threading contracts.

### Pluto build

The Pluto cross-build and hardware workflow use two optional sibling checkouts:

| Checkout | Provides |
|---|---|
| `../shesha` ([smar10s/shesha](https://github.com/smar10s/shesha)) | The `styx-firmware` Docker image, the on-device daemon, and the host C client |
| `../styxsdr` ([smar10s/styxsdr](https://github.com/smar10s/styxsdr)) | The Styx HAL source, under its `firmware` directory |

Clone both at the commits recorded in `PROVENANCE.md`. The sibling paths are defaults: override them with `LIBLORA_SHESHA_CLIENT_DIR` and `LIBLORA_STYX_HAL_DIR` for CMake, or `LIBLORA_STYXSDR_DIR` and `LIBLORA_DOCKER_IMAGE` for `scripts/build_arm.sh`. The core Python and C builds need neither checkout. The host interop tools `lora_tx` and `lora_rx` need the shesha C client; the Pluto backend needs the Styx HAL. The `pluto` extra installs the shesha Python client from the same pinned shesha commit.

Build the `styx-firmware` Docker image once as described in [shesha](https://github.com/smar10s/shesha) (its `make` assumes the image exists); `scripts/build_arm.sh` then cross-builds into `build-arm/`. Without `../styxsdr`, the Pluto backend builds as unavailable. Without `../shesha/client/c`, `lora_tx` and `lora_rx` are not built. The Pluto's second core (CPU1) must be online for two-core decode. Without it, decoding on the detector's core does not keep up at SF12/BW500 under U* (`docs/performance.md`).

## Examples

Python, decode a golden capture:

```python
from liblora.acquire import demodulate
from liblora.io import load_vector

iq, meta = load_vector("captures/passing/sf7_bw125_cr1.iq")
for pkt in demodulate(iq, sf=meta["sf"], bw=meta["bw_khz"] * 1000,
                      fs=meta["sample_rate_hz"], rf_hz=meta["freq_hz"]):
    print(pkt.payload.hex(), pkt.snr_db, pkt.rssi_db)
```

Python, encode and decode a synthetic frame:

```python
from liblora.acquire import demodulate
from liblora.mod import encode

wave = encode(b"hello", sf=7, bw=125_000, cr=1)
pkt = demodulate(wave, sf=7, bw=125_000, fs=2_500_000,
                 rf_hz=915_000_000)[0]
assert pkt.payload == b"hello"
```

C, decode a capture file (link `lora_phy`):

```c
#include "liblora/liblora.h"
#include <stdio.h>
#include <stdlib.h>

#define FS 2500000u
#define RF_HZ 915000000u

int main(int argc, char **argv) {
    if (argc != 2) return 2;

    /* Load interleaved int16 I/Q from a capture file. */
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 1;
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t n = (size_t)bytes / 4;          /* interleaved int16 I/Q */
    int16_t *raw = malloc((size_t)bytes);
    float *re = malloc(n * sizeof *re), *im = malloc(n * sizeof *im);
    if (!raw || !re || !im) return 1;
    if (fread(raw, 1, (size_t)bytes, f) != (size_t)bytes) return 1;
    fclose(f);
    for (size_t i = 0; i < n; i++) {
        re[i] = raw[2 * i];
        im[i] = raw[2 * i + 1];
    }

    /* SF7, 125 kHz, CR 4/5; packets come back in time order. */
    lora_params_t phy = lora_params(7, 125000, 1);
    lora_decode_result_t out[4];
    int count = lora_decode_iq(re, im, n, &phy, FS, RF_HZ, out, 4);
    for (int i = 0; i < count; i++) {
        printf("len=%zu snr=%.1f dB cfo=%.0f Hz payload=",
               out[i].payload_len, (double)out[i].snr_db,
               (double)out[i].freq_offset_hz);
        for (size_t j = 0; j < out[i].payload_len; j++)
            printf("%02X", out[i].payload[j]);
        printf("\n");
    }
    lora_thread_cache_release();
    free(raw); free(re); free(im);
    return count < 0;                      /* negative is an error */
}
```

C, streaming detect and decode (link `lora_phy`):

```c
#include "liblora/liblora.h"
#include <stdio.h>
#include <stdlib.h>

#define FS 2500000u
#define RF_HZ 915000000u

int main(void) {
    const uint8_t sf = 7, cr = 1;
    const uint32_t bw = 125000;
    const lora_params_t phy = lora_params(sf, bw, cr);

    /* Build a synthetic "hello" frame. */
    uint16_t syms[LORA_SYMBOLS_MAX];
    size_t nsym = 0;
    const uint8_t payload[] = "hello";
    if (lora_encode_symbols(payload, sizeof payload - 1, &phy, syms,
                            LORA_SYMBOLS_MAX, &nsym) != LORA_OK)
        return 1;

    /* Silence to calibrate, the frame, then enough silence for the
     * detector's worst-case window (longest frame at the configured CR). */
    const size_t sps = (size_t)(1u << sf) * (FS / bw);
    const size_t max_syms = lora_total_symbol_count(sf, cr, LORA_PAYLOAD_MAX,
                                                    true, lora_ldro(&phy));
    const size_t pre = 100 * sps;
    const size_t total = pre + (8 + max_syms + 16 + 64 + 10) * sps;
    float *re = calloc(total, sizeof *re);
    float *im = calloc(total, sizeof *im);
    size_t n = 0;
    if (!re || !im
        || lora_modulate(syms, nsym, &phy, FS, re + pre, im + pre,
                         total - pre, &n) != LORA_OK)
        return 1;

    /* Push IQ in chunks; each detection yields a window to decode. */
    lora_stream_detect_t *sd = lora_stream_detect_new(&phy, FS, 0);
    const size_t cap = lora_stream_detect_max_window(sd);
    float *wr = malloc(cap * sizeof *wr);
    float *wi = malloc(cap * sizeof *wi);
    if (!sd || !wr || !wi)
        return 1;

    for (size_t off = 0; off < total; off += 4096) {
        size_t chunk = total - off < 4096 ? total - off : 4096;
        lora_stream_detect_push(sd, re + off, im + off, chunk);
        lora_detection_t det;
        while (lora_stream_detect_pop(sd, &det) == 1) {
            int w = lora_stream_detect_window(sd, &det, wr, wi);
            if (w < 0) continue;
            lora_detection_t win = det;    /* indices into this buffer */
            win.window_start = 0;
            win.window_end = (uint64_t)w;
            win.coarse -= det.window_start;
            lora_decode_result_t out;
            if (lora_decode_window(wr, wi, (size_t)w, &win, &phy,
                                   lora_stream_detect_fs(sd), RF_HZ,
                                   &out) == LORA_OK)
                printf("decoded %zu bytes: %.*s\n", out.payload_len,
                       (int)out.payload_len, (const char *)out.payload);
        }
    }
    lora_stream_detect_free(sd);
    lora_thread_cache_release();
    free(re); free(im); free(wr); free(wi);
    return 0;
}
```

C, radio API loopback round-trip (link `lora_radio`):

```c
#include "liblora/liblora.h"
#include "liblora_radio/radio.h"
#include <stdio.h>

#define FS 2500000u

int main(void) {
    /* Loopback device: 2.5 MSPS, 915 MHz LO, no hardware. */
    const lora_radio_device_config_t dcfg = {
        .sample_rate_hz = FS,
        .lo_hz = 915000000u,
        .analog_bw_hz = 1500000,
        .rx_gain_db = 12.0f,
        .tx_power_dbm = -10.0f,
    };
    lora_radio_device_t *dev = lora_radio_loopback_open(&dcfg, NULL);
    if (!dev) return 1;

    /* One RX channel: SF7, 125 kHz, CR 4/5, 500 kSPS stream.
     * Loopback has no DC offset, so the channel stays at the LO. */
    const lora_radio_channel_config_t ccfg = {
        .phy = lora_params(7, 125000, 1),
        .stream_rate_hz = 500000,
    };
    lora_radio_rx_t *rx = NULL;
    if (lora_radio_rx_open(dev, &ccfg, &rx) != 0) return 1;

    /* Queue one 5-byte frame, then advance the virtual clock by 2 s. */
    const uint8_t msg[] = "hello";
    const lora_radio_tx_request_t req = {
        .phy = ccfg.phy,
        .payload = msg,
        .payload_len = sizeof msg - 1,
    };
    if (lora_radio_tx_frame(dev, &req) != 0) return 1;
    if (lora_radio_loopback_advance(dev, 2u * FS) != 0) return 1;

    lora_radio_rx_event_t ev;
    if (lora_radio_rx_wait(dev, 1000, &ev) == 1)
        printf("got %zu bytes, snr %.1f dB\n", ev.payload_len,
               (double)ev.snr_db);

    lora_radio_rx_close(rx);
    lora_radio_close(dev);
    lora_thread_cache_release();
    return 0;
}
```

`examples/radio_rx.c` and `examples/radio_tx.c` are the Pluto counterparts. Build them with `scripts/build_arm.sh`, copy `build-arm/examples/{radio_rx,radio_tx}` to the Pluto, stop the shesha daemon (`killall shesha-daemon`), and run. `radio_rx` takes `[SF BW_KHZ CR [FREQ_HZ [SYNC|any]]]`; `radio_tx` sends one 32 B test frame at SF7, 125 kHz, CR 4/5 and 915 MHz. Restart the daemon with `cd ../shesha && make run`.

## Captures

`scripts/fetch_captures.py` fetches the golden set by default, and the `captures-v2` sets with `--set`, into `captures/`; it verifies each fetched IQ against its tracked `MANIFEST.sha256`. Each golden capture has a sidecar in `captures/passing/`; its `validation` block records a real replay to an SX1262 with the decoded payload length, RSSI, and SNR, and is hardware evidence that is never hand-edited. The `captures-v3` collision archives are downloaded from GitHub as shown below. The small `captures/one-sps/` set is tracked in git.

Hardware captures recorded with an ADALM-Pluto software-defined radio are split across three releases. All use 2.5 MSPS, 12-bit IQ, DC-centred, in int16 interleaved little-endian format.

| Release | Set | Size | Contents |
| --- | --- | ---: | --- |
| `captures-v1` | Golden vectors | ~4.0 GB | 204 SX1262-validated packets |
| `captures-v2` | `derivation` | ~5.0 GB | 426 coding-layer derivation captures |
| | `sf56-discovery` | ~0.36 GB | 36 SF5/6 frame-layout captures |
| | `os2-bw250` | ~8.8 GB | 48 BW250 captures for the os=2 investigation |
| `captures-v3` | `collisions` | ~9.4 GB | 22 collision runs, 2,140 IQ files |

- **Golden vectors.** SF5–SF12, BW 125/250/500 kHz, CR 1–4 (4/5–4/8);
  payloads 96 × 32 B, 96 × 255 B, 6 × 1 B, 6 × 2 B. Every capture was replayed
  through the Pluto DAC and decoded by an SX1262 (a LoRa transceiver on a
  RAK11300 module). Files are `<sf>_bw<bw>_cr<cr>.{iq,json}` for 32 B,
  `…_len{N}.{iq,json}` otherwise.
- **Other sets.** Assets are named `<set>__<path>`, with `/` replaced by `__`.
  Nine `os2-bw250` noise entries alias one 600 MB capture, so their released
  bytes repeat. The `captures-v2` release contains IQ files only.
- **Collision captures.** Two RAK11300 senders transmit at a chosen delay
  while a third listens, and the Pluto records the air. Runs cover varied
  overlap timings and power offsets, near-equal packets, and five configs
  (baseline, preamble 16, sync 0x2B, BW500, SF12/BW125). Each run is a
  `collisions__<run>.tar` (or `collisions__2026-12-20-ext__<config>.tar`)
  unpacking under `captures/collisions/`. The SF12 run is split into two parts
  for the 2 GiB asset limit. Archives hold IQ, sidecars, config, and scores;
  `collisions__metadata.tar` holds logs and rescoring records.

`SHA256SUMS-captures-v1` and `SHA256SUMS-captures-v3` accompany `captures-v1`
and `captures-v3`.

```sh
gh release download captures-v1 -R smar10s/libLoRa
gh release download captures-v2 -R smar10s/libLoRa
gh release download captures-v3 -R smar10s/libLoRa
shasum -a 256 -c SHA256SUMS-captures-v1
shasum -a 256 -c SHA256SUMS-captures-v3
```

## Provenance and citation

`PROVENANCE.md` records the derivation chain and data provenance; the symbol bins ship in `docs/data/` so the solvers can be re-run.

## License

MIT — see `LICENSE`. The MIT licence covers the source code, documentation, `docs/data`, capture sidecars, manifests, and published capture and release assets.
