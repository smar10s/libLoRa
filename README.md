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
