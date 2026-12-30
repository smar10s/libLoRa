# libLoRa

A LoRa PHY - coming soon.

## Captures

Hardware captures recorded with an ADALM-Pluto software-defined radio are
split across three releases. All use 2.5 MSPS, 12-bit IQ, DC-centred, in
int16 interleaved little-endian format.

| Release | Set | Size | Contents |
| --- | --- | ---: | --- |
| `captures-v1` | Golden vectors | ~4 GB | 204 SX1262-validated packets |
| `captures-v2` | `derivation` | ~4.6 GB | 426 coding-layer derivation captures |
| | `sf56-discovery` | ~341 MB | 36 SF5/6 frame-layout captures |
| | `os2-bw250` | ~8.2 GB | 48 os=2 investigation captures at BW 250 kHz |
| `captures-v3` | `collisions` | ~8.9 GB | 22 collision runs, 2,140 IQ files |

- **Golden vectors.** SF5–SF12, BW 125/250/500 kHz, CR 1–4 (4/5–4/8);
  payloads 96 × 32 B, 96 × 255 B, 6 × 1 B, 6 × 2 B. Every capture was replayed
  through the Pluto DAC and decoded by an SX1262 (a LoRa transceiver on a
  RAK11300 module). The payload, RSSI, and SNR are in the `validation` block
  of each `.json` file. Files are
  `<sf>_bw<bw>_cr<cr>.{iq,json}` for 32 B, `…_len{N}.{iq,json}` otherwise.
- **Other sets.** Assets are named `<set>__<path>`, with `/` replaced by `__`.
  Nine `os2-bw250` noise entries alias one 600 MB capture, so their released
  bytes repeat. The `captures-v2` release contains IQ files only.
- **Collision captures.** Two RAK11300 senders transmit at a chosen delay
  while a third listens, and the Pluto records the air. Runs cover varied
  overlap timings and power offsets, near-equal packets, and five extended
  configs (preamble 16, sync 0x2B, BW500, SF12/BW125). Each run is a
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
