# libLoRa

A LoRa PHY - coming soon.

## Golden vectors

204 hardware-captured LoRa packets, each with its JSON metadata sidecar.

- **Source:** ADALM-Pluto, 2.5 MSPS, 12-bit IQ, DC-centred.
  Format: int16 interleaved little-endian, left-justified ×16.
- **Coverage:** SF5–SF12, BW 125/250/500 kHz, CR 1–4 (4/5–4/8).
  Payloads: 96 × 32 B, 96 × 255 B, 6 × 1 B, 6 × 2 B.
- **Validated:** every capture was replayed through the Pluto DAC and decoded
  by an SX1262 (RAK11300). The exact payload, RSSI, and SNR are recorded in
  the `validation` block of each `.json`.
- **Files:** `<sf>_bw<bw>_cr<cr>.{iq,json}` for 32 B,
  `…_len{N}.{iq,json}` otherwise.

Download from the [captures release](https://github.com/smar10s/libLoRa/releases/tag/captures-v1)
or with the GitHub CLI:

```sh
gh release download captures-v1 -R smar10s/libLoRa
```

Checksums are published as `SHA256SUMS` alongside the assets.

## Additional capture sets

Three further sets from the same Pluto capture rig are published in the
[captures-v2 release](https://github.com/smar10s/libLoRa/releases/tag/captures-v2):

| Set | Captures | Size | Contents |
| --- | ---: | ---: | --- |
| `derivation` | 426 | ~4.6 GB | Coding-layer derivation corpus |
| `sf56-discovery` | 36 | ~341 MB | SF5/6 frame-layout discovery |
| `os2-bw250` | 48 | ~8.2 GB | os=2 investigation captures at BW 250 kHz |

- **Format:** same Pluto capture format as the golden vectors.
- **Files:** assets are named `<set>__<path>` with `/` in the relative path
  replaced by `__`, e.g. `derivation__sf11_bw125_cr1_len8_crc0_base.iq`.
- **Size note:** nine `os2-bw250` noise entries alias one 600 MB noise
  capture, so the released assets repeat those bytes.
- **Metadata and checksums:** JSON sidecars and a per-set `MANIFEST.sha256`
  are tracked with the source captures in the project repository.

```sh
gh release download captures-v2 -R smar10s/libLoRa
```
