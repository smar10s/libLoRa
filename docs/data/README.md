# Data

Raw results behind the published numbers. Each file is cited by at least one
document, by path or by its directory. Dates in names label the measurement
batch; timestamps inside the files are authoritative.

Some files are records from analysis tools and local captures that are not
published. The repository does not contain those scripts or IQ files, so
these files are provenance records and cannot be reproduced from the
repository alone. Unpublished tools named in the records include
`search_basis.py`, `collect_pkts.py`, `pin_margin.py`, and `retune_probe`.
Unpublished capture families include `noise_bw*.iq` and `pkt_*.iq`. The
records keep those tool and file names as provenance.

| Directory | Holds | Cited by |
|---|---|---|
| `sensitivity/` | AWGN (additive white Gaussian noise) packet-error sweeps per bandwidth and payload. `c-*` files are the C decoder; the others are the Python parity reference | `docs/performance.md` |
| `tolerance/` | Crystal-offset coverage; golden captures shifted to ±30 ppm; the D8 clock-correction comparison | `docs/performance.md`, `ARCHITECTURE.md` |
| `noise/` | Detector events on Pluto receiver noise: live through the shipped path, and replayed | `docs/performance.md`, `ARCHITECTURE.md` |
| `load-gate/` | Shipped-path receive load at U*, peak memory; one-core and detector-only runs | `docs/performance.md` |
| `clock/` | Clock surveys of the Pluto against a RAK around the hardware runs | `docs/performance.md` |
| `soak/` | The 4 h shipped-path soaks: per-config counts, run metadata, derived checks | `docs/performance.md` |
| `bench/` | On-device detector and decode benchmarks | `docs/performance.md` |
| `collisions/` | Two-sender covered-preamble runs: run configuration and C scoring | `docs/performance.md` |
| `read-pin/` | Read-timing records from unpublished analysis tools | `docs/lora-phy.md`, `docs/performance.md` |
| `phy/` | Sync-word and SF5/6 layout measurements; the retune transient | `docs/lora-phy.md`, `PROVENANCE.md`, `docs/validation.md` |
| `derivation/` | Symbol bins every coding-layer solver runs on | `PROVENANCE.md`, `docs/lora-phy.md`, `docs/validation.md` |

U* is the 18.4% channel load the decoder must sustain
(`docs/performance.md#definitions`).

The `load-gate/` load sweeps are written by `python/tools/busy_duty.py`.
`load-gate/peak-memory-*.json` records `VmHWM` sampled from `/proc/<pid>/status`
around `lora_radio_probe rx` runs. `collisions/` recounts with
`python/tools/collision_summary.py`. The derivation solvers read
`derivation/bins.jsonl` by default.

In each capture row of `read-pin/read-margin-2026-12-29.json`,
`wrong_bins_total: 3` counts out-of-scope final interleaved padding symbols,
and in-scope `wrong_bins` is 0. The top-level `python_os4` summary reports
`wrong_bins_max: 0`.

Each `sensitivity/c-*.json` holds three parts. `results` is the rows
`tools/lora_sensitivity --json` emitted. `summary` is the 10% PER point per
config. It uses the interpolation in `python/tools/sensitivity_summary.py`.
It also carries the matching Python point.

The soak's raw log is 2.6–2.9 MB and is not kept here. `soak/*.stats.json`
holds the figures derived from it.
