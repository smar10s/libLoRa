"""LoRa CSS PHY core — dechirped symbol values to payload bytes.

The chain is the measured inverse (``PROVENANCE.md``): de-Gray,
deinterleave, Hamming decode, dewhiten, header parse, CRC check.  It operates
on symbol values (bins), not IQ samples, so it is the layer a C or hardware
port mirrors directly; acquisition is in :mod:`liblora.acquire`.
"""

from __future__ import annotations

import numpy as np

from liblora.common import (
    WHITENING,
    bits_msb,
    gray_decode,
    hamming_encode,
    header_checksum,
    int_msb,
    payload_crc,
    total_symbol_count,
)

# Public surface: the symbol-value decode entry point is the cross-language
# contract.  The `_`-prefixed stage helpers are implementation detail that the
# Python tests exercise directly.
__all__ = ["decode_symbol_bins"]


# ---------------------------------------------------------------------------
# FEC: deinterleave and Hamming decode
# ---------------------------------------------------------------------------

def _deinterleave(symbols: list[int], sf: int, cr: int) -> list[int]:
    """Diagonal deinterleaver, the inverse of the measured block rule.

    Input: (cr+4) symbols.  Output: sf codewords.  Symbol ``s`` bit ``j`` came
    from codeword ``(s - j - 1) mod sf`` at bit ``s``.
    """
    codeword_bits = cr + 4
    inter = [bits_msb(s, sf) for s in symbols[:codeword_bits]]
    deinter = [[0] * codeword_bits for _ in range(sf)]
    for i in range(codeword_bits):
        for j in range(sf):
            deinter[(i - j - 1) % sf][i] = inter[i][j]
    return [int_msb(row) for row in deinter]


_HAMMING_TABLES: dict[int, dict[int, int]] = {}


def _hamming_table(cr: int) -> dict[int, int]:
    table = _HAMMING_TABLES.get(cr)
    if table is None:
        table = {hamming_encode(n, cr): n for n in range(16)}
        _HAMMING_TABLES[cr] = table
    return table


def _hamming_decode(cw: int, cr: int) -> int:
    """Decode one Hamming(4+cr, 4) codeword to a 4-bit nibble.

    The codeword table is built from the measured generator.  CR3 and CR4
    correct one bit; CR4 additionally leaves a two-bit error uncorrected (the
    overall parity stays even), and the payload CRC rejects it.
    """
    codeword_bits = cr + 4
    table = _hamming_table(cr)
    best = min(table, key=lambda code: (cw ^ code).bit_count())
    if cr >= 3 and (cw ^ best).bit_count() <= 1:
        return table[best]
    bits = bits_msb(cw, codeword_bits)
    return int_msb([bits[3], bits[2], bits[1], bits[0]])


def _dewhiten(nibbles: list[int], payload_len: int) -> list[int]:
    """Dewhiten nibble stream into byte values (docs/lora-phy.md#whitening)."""
    out = []
    for i in range(0, len(nibbles) - 1, 2):
        byte_idx = i // 2
        lo, hi = nibbles[i], nibbles[i + 1]
        if byte_idx < payload_len and byte_idx < len(WHITENING):
            lo ^= WHITENING[byte_idx] & 0x0F
            hi ^= (WHITENING[byte_idx] >> 4) & 0x0F
        out.append((hi << 4) | lo)
    return out


# ---------------------------------------------------------------------------
# Header decode
# ---------------------------------------------------------------------------

def _decode_header_nibbles(bins: list[int], sf: int) -> list[int]:
    """The header block's decoded nibbles, header payload nibbles included.

    SF7-12 use the reduced-rate block (``sf - 2`` data bits, ``bin // 4``).
    SF5/6 use a full-rate block (``sf`` data bits, raw bins).  Both are Hamming
    CR4/8.
    """
    if sf <= 6:
        header_bits = sf
        values = [gray_decode(int(b) % (1 << header_bits)) for b in bins[:8]]
    else:
        header_bits = sf - 2
        header_size = 1 << header_bits
        reduced = [(b // 4) % header_size for b in bins[:8]]
        values = [gray_decode(r) for r in reduced]
    cws = _deinterleave(values, header_bits, 4)
    return [_hamming_decode(cw, 4) for cw in cws]


def _decode_header(bins: list[int], sf: int) -> dict | None:
    """Decode the 8-symbol LoRa header block.

    Returns dict with payload_len, cr, has_crc, or None if invalid.
    """
    nibs = _decode_header_nibbles(bins, sf)

    payload_len = (nibs[0] << 4) | nibs[1]
    cr = (nibs[2] >> 1) & 7
    has_crc = bool(nibs[2] & 1)

    # The checksum is the general guard against a plausible-looking bad
    # header.  It does not replace the payload CRC (ARCHITECTURE.md §5.4).
    h = (payload_len << 4) | (nibs[2] & 0x0F)
    rx_check = ((nibs[3] & 1) << 4) | nibs[4]
    if rx_check != header_checksum(h):
        return None

    if not (0 < payload_len <= 255 and 1 <= cr <= 4):
        return None

    return {"payload_len": payload_len, "cr": cr, "has_crc": has_crc}


# ---------------------------------------------------------------------------
# Data decode
# ---------------------------------------------------------------------------

def _decode_data(
    bins: list[int],
    sf: int,
    cr: int,
    payload_len: int,
    has_crc: bool,
    header_bins: list[int] | None = None,
    ldro: bool = False,
) -> dict | None:
    """Decode payload data symbols.

    The payload nibble stream is the ``k = sf - 7`` payload nibbles carried by
    the header block (Hamming CR4) followed by the data blocks at the payload
    CR.  Each block is interleaved independently: ``data_bits`` codewords of
    ``cr + 4`` bits into ``cr + 4`` symbols, with ``data_bits = sf`` (or ``sf - 2``
    under LDRO).  With LDRO each symbol carries ``sf - 2`` data bits, read as
    ``bin // 4`` (discovery, "LDRO").
    """
    data_bits = sf - 2 if ldro else sf
    N = 1 << sf
    mask = (1 << data_bits) - 1

    nibbles: list[int] = []
    if header_bins is not None:
        nibbles.extend(_decode_header_nibbles(header_bins, sf)[5:])

    if ldro:
        values = [gray_decode((s % N) // 4 & mask) for s in bins]
    else:
        values = [gray_decode(s) for s in bins]

    codeword_bits = cr + 4
    for blk in range(0, len(values) - codeword_bits + 1, codeword_bits):
        cws = _deinterleave(values[blk:blk + codeword_bits], data_bits, cr)
        nibbles.extend(_hamming_decode(cw, cr) for cw in cws)

    n_payload_nibs = payload_len * 2
    n_crc_nibs = 4 if has_crc else 0
    total_nibs = n_payload_nibs + n_crc_nibs

    if len(nibbles) < total_nibs:
        return None

    data_bytes = _dewhiten(nibbles[:total_nibs], payload_len)
    payload = bytes(data_bytes[:payload_len])
    result: dict = {"payload": payload}

    if has_crc:
        crc_rx = data_bytes[payload_len] | (data_bytes[payload_len + 1] << 8)
        result["crc_ok"] = bool(crc_rx == payload_crc(payload))

    return result


# ---------------------------------------------------------------------------
# Symbol-value decode entry point
# ---------------------------------------------------------------------------

def _decode_payload(
    bins: list[int], sf: int, hdr: dict, *, ldro: bool = False
) -> dict | None:
    """Decode payload symbols using an already-decoded explicit header."""
    n_total = total_symbol_count(
        sf, hdr["cr"], hdr["payload_len"], hdr["has_crc"], ldro=ldro
    )
    if len(bins) < n_total:
        return None
    result = _decode_data(
        list(bins[8:n_total]), sf, hdr["cr"], hdr["payload_len"], hdr["has_crc"],
        header_bins=list(bins[:8]), ldro=ldro,
    )
    if result is None:
        return None
    result.update(hdr)
    result["ldro"] = ldro
    return result


def decode_symbol_bins(
    bins: list[int], sf: int, *, ldro: bool = False
) -> dict | None:
    """Decode a full dechirped symbol-value stream (header + payload).

    The cross-language contract in symbol space: ``bins`` are the raw
    dechirped symbol values for the whole packet, with any global integer
    residual already applied.  The payload CR comes from the explicit header.

    Returns the decoded-payload dict or ``None`` if the header is invalid or
    the stream is too short.  ``crc_ok`` is present only when the header says
    a CRC is carried.

    Raises:
        ValueError: if ``sf`` is outside 5..12, ``ldro`` is not a boolean, or
            forced LDRO is requested at SF5/6 where the decoder does not
            support it.
    """
    if (not isinstance(sf, (int, np.integer)) or isinstance(sf, bool)
            or not 5 <= int(sf) <= 12):
        raise ValueError(f"sf must be an integer in 5..12, got {sf!r}")
    if not isinstance(ldro, bool):
        raise ValueError(f"ldro must be a boolean, got {ldro!r}")
    if ldro and sf <= 6:
        raise ValueError(f"LDRO is supported at SF7-12 (not SF5/6), got SF{sf}")
    if len(bins) < 8:
        return None
    hdr = _decode_header(list(bins[:8]), sf)
    if hdr is None:
        return None
    return _decode_payload(bins, sf, hdr, ldro=ldro)
