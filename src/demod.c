/* demod.c -- LoRa CSS decoder: dechirped symbol values -> payload bytes.
 *
 * The inverse of mod.c: raw symbol values (FFT argmax bins) are de-Grayed,
 * diagonally deinterleaved, Hamming-decoded, dewhitened, and the explicit
 * header parsed and CRC-checked.  The maps are solved from captures
 * (PROVENANCE.md, "Coding-layer derivation").  This is the symbol-space
 * cross-language contract (liblora/demod.py); acquisition (preamble detection,
 * CFO/SFO/timing alignment) is a separate layer.
 *
 * Shares the primitives in common.c with the encoder.
 */

#include "liblora/demod.h"

#include "hamming.h"

#ifdef LIBLORA_PROFILE
#include "profile_internal.h"
#endif

#include <string.h>

enum {
    MAX_CODEPTS = LORA_SF_MAX,
    /* Worst-case decoded nibbles: the header block contributes sf-7, and the
     * data blocks data_bits per block (with a final padded block).  SF7/CR4/255 B
     * is the largest at ~523; round up with margin. */
    MAX_NIBBLES = 640,
};

/* MSB-first bit ``j`` (0 = most significant) of an ``sf``-bit value. */
static inline int bit_at(uint16_t v, int sf, int j) {
    return (int)((v >> (sf - 1 - j)) & 1u);
}

/* Diagonal deinterleaver: (cr+4) symbols of ``sf`` bits -> ``sf`` codewords of
 * (cr+4) bits.  The measured inverse of the encoder's block rule
 * (PROVENANCE.md, "Interleaver"). */
static void deinterleave(const uint16_t *symbols, int sf, int cr, uint16_t *out) {
    const int codeword_bits = cr + 4;
    uint16_t rows[MAX_CODEPTS] = {0};
    for (int i = 0; i < codeword_bits; i++) {
        for (int j = 0; j < sf; j++) {
            const int row = ((i - j - 1) % sf + sf) % sf;
            rows[row] = (uint16_t)((rows[row] << 1) | (uint16_t)bit_at(symbols[i], sf, j));
        }
    }
    for (int k = 0; k < sf; k++)
        out[k] = rows[k];
}

/* Dewhiten ``n_nib`` nibbles into bytes (low nibble first).  Whitening
 * covers the payload bytes only, not the CRC nibbles. */
static size_t dewhiten(const uint8_t *nibbles, size_t n_nib, uint8_t payload_len,
                       uint8_t *out) {
    size_t n = 0;
    uint8_t w = LORA_WHITENING_SEED;
    for (size_t i = 0; i + 1 < n_nib; i += 2) {
        uint8_t b = (uint8_t)((nibbles[i + 1] << 4) | nibbles[i]);
        if (i / 2 < payload_len) {
            b ^= w;
            w = lora_whitening_next(w);
        }
        out[n++] = b;
    }
    return n;
}

/* Decode the eight-symbol header block into ``*out`` and its codewords.
 * SF7-12 use the reduced-rate block (sf - 2 data bits, bin / 4); SF5/6 use a
 * full-rate block (sf data bits, raw bins).  Both are CR4/8.  The first five
 * codewords carry the header; the rest carry the first payload nibbles.
 * Returns the block's codeword count, or -1 on a failed checksum or field. */
static int decode_header_block(const uint16_t *bins, uint8_t sf,
                               lora_header_t *out, uint16_t cws[MAX_CODEPTS]) {
    const int header_bits = (sf <= 6) ? sf : sf - 2;
    const uint32_t header_size = 1u << header_bits;
    uint16_t values[MAX_CODEPTS];
    if (sf <= 6) {
        for (int i = 0; i < 8; i++)
            values[i] = lora_gray_decode((uint16_t)(bins[i] % header_size));
    } else {
        for (int i = 0; i < 8; i++)
            values[i] = lora_gray_decode((uint16_t)((bins[i] / 4u) % header_size));
    }

    deinterleave(values, header_bits, 4, cws);
    uint8_t nib[5];
    for (int i = 0; i < 5; i++)
        nib[i] = lora_hamming_decode(cws[i], 4);

    const uint8_t payload_len = (uint8_t)((nib[0] << 4) | nib[1]);
    const uint8_t cr = (uint8_t)((nib[2] >> 1) & 7u);
    const bool has_crc = (nib[2] & 1u) != 0;

    const uint16_t h = (uint16_t)(((uint16_t)payload_len << 4) | (nib[2] & 0x0Fu));
    const uint8_t rx_check = (uint8_t)(((nib[3] & 1u) << 4) | nib[4]);
    if (rx_check != lora_header_checksum(h))
        return -1;
    if (payload_len < LORA_PAYLOAD_MIN)
        return -1;
    if (cr < LORA_CR_MIN || cr > LORA_CR_MAX)
        return -1;

    out->payload_len = payload_len;
    out->cr = cr;
    out->has_crc = has_crc;
    return header_bits;
}

int lora_decode_header(const uint16_t *bins, size_t n_bins, uint8_t sf,
                       lora_header_t *out) {
    if (!bins || !out || sf < LORA_SF_MIN || sf > LORA_SF_MAX || n_bins < 8)
        return LORA_ERR_INVAL;
    uint16_t cws[MAX_CODEPTS];
    return decode_header_block(bins, sf, out, cws) < 0 ? LORA_NO_DECODE
                                                       : LORA_OK;
}

int lora_decode_symbols(const uint16_t *bins, size_t n_bins, uint8_t sf,
                        uint8_t cr, bool ldro, lora_decode_result_t *out) {
    if (!bins || !out || sf < LORA_SF_MIN || sf > LORA_SF_MAX || n_bins < 8
        || cr > LORA_CR_MAX || (ldro && sf <= 6))
        return LORA_ERR_INVAL;

    lora_header_t hdr;
    uint16_t hcws[MAX_CODEPTS];
    const int header_bits = decode_header_block(bins, sf, &hdr, hcws);
    if (header_bits < 0)
        return LORA_NO_DECODE;

    /* Both are in range: the caller's by the check above, the header's by
     * its decode. */
    const uint8_t cr_use = (cr != 0) ? cr : hdr.cr;

    const size_t n_total =
        lora_total_symbol_count(sf, cr_use, hdr.payload_len, hdr.has_crc, ldro);
    if (n_total == 0 || n_bins < n_total)
        return LORA_NO_DECODE; /* the header asks for more symbols than given */

    /* LDRO exists only at SF7-12; the check above rejects it at SF5/6. */
    const bool use_ldro = ldro;
    const int data_bits = use_ldro ? sf - 2 : sf;
    const uint32_t N = 1u << sf;
    const uint32_t mask = (1u << data_bits) - 1u;

    uint8_t nibbles[MAX_NIBBLES];
    size_t n_nib = 0;

    /* The header block carries the first payload nibbles: sf - 7 at SF7-12
     * (reduced rate) and sf - 5 at SF5/6 (full rate). */
    for (int i = 5; i < header_bits; i++)
        nibbles[n_nib++] = lora_hamming_decode(hcws[i], 4);

    const size_t n_data = n_total - 8;
    /* LDRO at SF7 inflates the count to the frame maximum, as SF5 does. */
    uint16_t values[LORA_SYMBOLS_MAX];
    for (size_t i = 0; i < n_data; i++) {
        uint32_t s = (uint32_t)bins[8 + i] % N;
        if (use_ldro)
            s = (s / 4u) & mask;
        values[i] = lora_gray_decode((uint16_t)s);
    }

    const int codeword_bits = cr_use + 4;
    for (size_t blk = 0; blk + (size_t)codeword_bits <= n_data; blk += (size_t)codeword_bits) {
        uint16_t cws[MAX_CODEPTS];
        deinterleave(&values[blk], data_bits, cr_use, cws);
        for (int i = 0; i < data_bits; i++)
            nibbles[n_nib++] = lora_hamming_decode(cws[i], cr_use);
    }

    const size_t total_nibs = (size_t)hdr.payload_len * 2 + (hdr.has_crc ? 4 : 0);
    if (n_nib < total_nibs)
        return LORA_NO_DECODE;

    uint8_t bytes[LORA_PAYLOAD_MAX + 2];
    const size_t n_bytes = dewhiten(nibbles, total_nibs, hdr.payload_len, bytes);
    const size_t need = hdr.payload_len + (hdr.has_crc ? 2 : 0);
    if (n_bytes < need)
        return LORA_NO_DECODE;

    memset(out, 0, sizeof(*out));
    out->payload_len = hdr.payload_len;
    out->cr = cr_use;
    out->has_crc = hdr.has_crc;
    out->ldro = use_ldro;
    memcpy(out->payload, bytes, hdr.payload_len);
    if (hdr.has_crc) {
        const uint16_t crc_rx =
            (uint16_t)(bytes[hdr.payload_len] | (bytes[hdr.payload_len + 1] << 8));
#ifdef LIBLORA_PROFILE
        lora__profile_note_crc_test();
#endif
        out->crc_ok = (crc_rx == lora_payload_crc(out->payload, hdr.payload_len));
    }
    return LORA_OK;
}
