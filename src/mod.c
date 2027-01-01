/* mod.c -- LoRa CSS encoder: payload bytes -> symbols -> complex waveform.
 *
 * The inverse of the decoder's symbol-value chain (liblora/demod.py): payload
 * bytes are whitened, CRC'd, Hamming encoded, diagonally interleaved,
 * Gray-mapped and placed on chirps, framed by the configured preamble, the two
 * sync chirps and the 2.25-symbol down-chirp SFD.  The final quarter chirp is
 * one chip shorter than a quarter symbol: the SX1262 starts its data one chip
 * earlier, measured against the golden captures.
 *
 * The coding maps are solved from captures: the block code, interleaver,
 * header layout, checksum, CRC, whitening, and LDRO layout are recorded in
 * PROVENANCE.md, "Coding-layer derivation".  This file shares the primitives in
 * common.c with the rest of the library.  The header block is block-local
 * (docs/lora-phy.md#header).  D5 makes the final interleave block zero-padded (the SX1262's
 * filler is don't-care).
 */

#include "liblora/mod.h"

#include "hamming.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>

#define LORA_PI 3.14159265358979323846

enum {
    HEADER_CR    = 4,
    MAX_NIBBLES  = 5 + 2 * LORA_PAYLOAD_MAX + 4,
    MAX_CODEPTS  = 5 + 2 * LORA_PAYLOAD_MAX + 4,
    MAX_SF       = 12,
};

/* One diagonal-interleaved symbol block.
 *
 * The rule is measured (PROVENANCE.md, "Interleaver"):
 * ``data_bits`` codewords of ``codeword_bits`` bits are written diagonally, so symbol
 * ``s`` bit ``j`` is codeword ``(s - j - 1) mod data_bits`` bit ``s``.  At reduced
 * rate (the header block, and every block under LDRO) symbols carry ``data_bits =
 * sf - 2`` data bits; an overall-parity bit is appended and the whole value is
 * shifted up by two, matching the SX1262's reduced-rate symbol layout. */
static void interleave_block(const uint16_t *codewords, int data_bits, int codeword_bits,
                             int sf, bool add_parity, uint16_t *out) {
    for (int s = 0; s < codeword_bits; s++) {
        int bits[MAX_SF] = {0};
        for (int j = 0; j < data_bits; j++) {
            int c = ((s - j - 1) % data_bits + data_bits) % data_bits;
            bits[j] = (int)((codewords[c] >> (codeword_bits - 1 - s)) & 1u);
        }
        if (add_parity) {
            int p = 0;
            for (int j = 0; j < data_bits; j++)
                p ^= bits[j];
            bits[data_bits] = p;
        }
        uint16_t val = 0;
        for (int b = 0; b < sf; b++)
            val = (uint16_t)((val << 1) | (uint16_t)bits[b]);
        out[s] = lora_gray_encode(val);
    }
}

int lora_encode_symbols(const uint8_t *payload, size_t payload_len,
                        const lora_params_t *params,
                        uint16_t *symbols, size_t symbol_cap,
                        size_t *n_symbols) {
    if (lora_params_valid(params) != 0)
        return LORA_ERR_INVAL;
    if (!payload || payload_len < LORA_PAYLOAD_MIN
        || payload_len > LORA_PAYLOAD_MAX)
        return LORA_ERR_INVAL;
    if (!symbols || !n_symbols)
        return LORA_ERR_INVAL;

    const int sf = params->sf;
    const int cr = params->cr;
    const bool ldro = lora_ldro(params);

    uint8_t nibbles[MAX_NIBBLES];
    int n_nib = 0;

    /* Five explicit-header nibbles: payload length (2), CR+CRC flag (1),
     * checksum (2). */
    const uint16_t h12 = (uint16_t)(((uint16_t)payload_len << 4)
                                    | (uint16_t)((cr << 1)
                                                 | (params->has_crc ? 1 : 0)));
    const uint8_t chk = lora_header_checksum(h12);
    nibbles[n_nib++] = (uint8_t)((payload_len >> 4) & 0xF);
    nibbles[n_nib++] = (uint8_t)(payload_len & 0xF);
    nibbles[n_nib++] = (uint8_t)((cr << 1) | (params->has_crc ? 1 : 0));
    nibbles[n_nib++] = (uint8_t)((chk >> 4) & 0xF);
    nibbles[n_nib++] = (uint8_t)(chk & 0xF);

    /* Whitened payload nibbles, low nibble first; CRC nibbles are not
     * whitened. */
    uint8_t w = LORA_WHITENING_SEED;
    for (size_t i = 0; i < payload_len; i++) {
        const uint8_t x = (uint8_t)(payload[i] ^ w);
        w = lora_whitening_next(w);
        nibbles[n_nib++] = (uint8_t)(x & 0xF);
        nibbles[n_nib++] = (uint8_t)((x >> 4) & 0xF);
    }
    if (params->has_crc) {
        const uint16_t crc = lora_payload_crc(payload, payload_len);
        nibbles[n_nib++] = (uint8_t)(crc & 0xF);
        nibbles[n_nib++] = (uint8_t)((crc >> 4) & 0xF);
        nibbles[n_nib++] = (uint8_t)((crc >> 8) & 0xF);
        nibbles[n_nib++] = (uint8_t)((crc >> 12) & 0xF);
    }

    /* The header block carries the first k payload nibbles: k = sf - 7 at
     * SF7-12 (reduced rate) and k = sf - 5 at SF5/6 (full rate).  Every header
     * nibble is Hamming-encoded at CR4. */
    const int header_bits = (sf <= 6) ? sf : sf - 2;
    uint16_t codewords[MAX_CODEPTS];
    for (int i = 0; i < n_nib; i++)
        codewords[i] = lora_hamming_encode(
            nibbles[i], (i < header_bits) ? HEADER_CR : cr);

    size_t n_sym = 0;
    int i = 0;
    bool first = true;
    while (i < n_nib) {
        const int data_bits = first ? header_bits : (ldro ? sf - 2 : sf);
        const int codeword_bits = first ? 8 : cr + 4;
        uint16_t block[MAX_SF] = {0};
        int take = n_nib - i;
        if (take > data_bits)
            take = data_bits;
        for (int k = 0; k < take; k++)
            block[k] = codewords[i + k];

        uint16_t out[MAX_SF];
        interleave_block(block, data_bits, codeword_bits, sf,
                         (first && sf > 6) || ldro, out);
        for (int s = 0; s < codeword_bits; s++) {
            if (n_sym >= symbol_cap)
                return LORA_ERR_INVAL;
            symbols[n_sym++] = out[s];
        }
        i += data_bits;
        first = false;
    }

    *n_symbols = n_sym;
    return LORA_OK;
}

/* Generate ``count`` samples of an oversampled chirp into ``re``/``im`` at
 * ``off``, starting at sample ``start`` within the chirp.  ``conj`` negates
 * the imaginary part (a down-chirp).  ``os == 1`` gives the chip-rate chirp.
 *
 * The phase is quadratic in the sample index, so it advances by a step that
 * itself grows by a constant.  Two complex rotations per sample replace a
 * cosine and sine; the Pluto cannot reach its DAC rate with the latter.  The
 * phase is recomputed exactly every block and at the frequency wrap, so the
 * rotation error never accumulates. */
enum { CHIRP_BLOCK = 512 };

static void chirp_at(uint32_t N, uint32_t os, uint32_t symbol, int conj,
                     uint32_t start, uint32_t count,
                     float *re, float *im, size_t off) {
    const double inv = 1.0 / ((double)N * (double)os * (double)os);
    const double dd = 2.0 * LORA_PI * inv;
    const double rr = cos(dd), ri = sin(dd);
    float *r = re + off;
    float *q = im + off;
    const uint32_t wrap = (N - symbol) * os; /* first sample past the wrap */
    const uint32_t end = start + count;
    /* Blocks start at fixed points of the chirp: every block multiple and the
     * wrap.  A range that starts mid-block runs up from that block's start.
     * Any split of the frame into ranges then gives identical samples. */
    uint32_t a = start - start % CHIRP_BLOCK;
    if (start >= wrap && a < wrap)
        a = wrap;
    while (a < end) {
        const double coef = (double)symbol / (double)N
                          - (a < wrap ? 0.5 : 1.5);
        uint32_t b = a - a % CHIRP_BLOCK + CHIRP_BLOCK;
        if (a < wrap && b > wrap)
            b = wrap; /* stop at the frequency wrap */
        if (b > end)
            b = end;
        const double n = (double)a;
        const double ph = 2.0 * LORA_PI
                        * (n * n * 0.5 * inv + coef * n / (double)os);
        const double d = 2.0 * LORA_PI
                       * ((2.0 * n + 1.0) * 0.5 * inv + coef / (double)os);
        double zr = cos(ph), zi = sin(ph);
        double wr = cos(d), wi = sin(d);
        for (uint32_t m = a; m < b; m++) {
            if (m >= start) {
                r[m - start] = (float)zr;
                q[m - start] = conj ? -(float)zi : (float)zi;
            }
            const double tr = zr * wr - zi * wi;
            zi = zr * wi + zi * wr;
            zr = tr;
            const double ur = wr * rr - wi * ri;
            wi = wr * ri + wi * rr;
            wr = ur;
        }
        a = b;
    }
}

size_t lora_modulate_sample_count(const lora_params_t *params, uint32_t fs,
                                  size_t n_symbols) {
    if (lora_params_valid(params) != 0 || params->bw_hz == 0)
        return 0;
    if (fs % params->bw_hz != 0)
        return 0;
    /* No packet is longer.  The bound also keeps the product below from
     * overflowing a 32-bit size_t. */
    if (n_symbols > LORA_SYMBOLS_MAX)
        return 0;
    const uint32_t N = 1u << params->sf;
    const uint32_t os = fs / params->bw_hz;
    const uint64_t sps = (uint64_t)N * os;
    const uint64_t pre = params->preamble_len;
    const uint64_t extra = (params->sf <= 6) ? 2u : 0u;
    const uint64_t total = (pre + 2 + 2 + extra) * sps + (sps / 4 - os)
                         + (uint64_t)n_symbols * sps;
    return total <= SIZE_MAX ? (size_t)total : 0;
}

/* True when every symbol is a valid chirp value for the spreading factor. */
static bool symbols_in_range(const uint16_t *symbols, size_t n, uint32_t N) {
    for (size_t i = 0; i < n; i++)
        if (symbols[i] >= N)
            return false;
    return true;
}

int lora_modulate_range(const uint16_t *symbols, size_t n_symbols,
                        const lora_params_t *params, uint32_t fs,
                        size_t sample_offset, size_t sample_count,
                        float *out_re, float *out_im) {
    if (lora_params_valid(params) != 0)
        return LORA_ERR_INVAL;
    if (!symbols || !out_re || !out_im)
        return LORA_ERR_INVAL;
    if (params->bw_hz == 0 || fs % params->bw_hz != 0)
        return LORA_ERR_INVAL;

    const uint32_t N = 1u << params->sf;
    const uint32_t os = fs / params->bw_hz;
    const uint32_t sps = N * os;
    const size_t total = lora_modulate_sample_count(params, fs, n_symbols);
    if (total == 0 || sample_offset > total
        || sample_count > total - sample_offset
        || !symbols_in_range(symbols, n_symbols, N))
        return LORA_ERR_INVAL;
    if (sample_count == 0)
        return LORA_OK;

    const size_t want_start = sample_offset;
    const size_t want_end = sample_offset + sample_count;
    size_t pos = 0;

#define EMIT_CHIRP(sym, cj, seg_len)                                          \
    do {                                                                      \
        const size_t seg_end = pos + (size_t)(seg_len);                        \
        const size_t lo = want_start > pos ? want_start : pos;                 \
        const size_t hi = want_end < seg_end ? want_end : seg_end;             \
        if (lo < hi)                                                           \
            chirp_at(N, os, (uint32_t)(sym), (cj),                             \
                     (uint32_t)(lo - pos), (uint32_t)(hi - lo),                 \
                     out_re, out_im, lo - want_start);                          \
        pos = seg_end;                                                         \
    } while (0)

    const int pre = (int)params->preamble_len;
    for (int k = 0; k < pre; k++)
        EMIT_CHIRP(0, 0, sps);
    uint16_t sync[2];
    lora_sync_bins(params->sync_word, params->sf, sync);
    EMIT_CHIRP(sync[0], 0, sps);
    EMIT_CHIRP(sync[1], 0, sps);
    /* SFD: two down-chirps plus a quarter, one chip short of 2.25 symbols.
     * The SX1262 starts its data one chip earlier; this matches it
     * (docs/lora-phy.md#frame-geometry). */
    EMIT_CHIRP(0, 1, sps);
    EMIT_CHIRP(0, 1, sps);
    EMIT_CHIRP(0, 1, sps / 4 - os);
    /* SF5/6 carry two value-0 up-chirps between the SFD and the header
     * (docs/lora-phy.md#frame). */
    if (params->sf <= 6) {
        EMIT_CHIRP(0, 0, sps);
        EMIT_CHIRP(0, 0, sps);
    }
    for (size_t s = 0; s < n_symbols; s++)
        EMIT_CHIRP(symbols[s], 0, sps);

#undef EMIT_CHIRP
    return LORA_OK;
}

int lora_modulate(const uint16_t *symbols, size_t n_symbols,
                  const lora_params_t *params, uint32_t fs,
                  float *out_re, float *out_im, size_t sample_cap,
                  size_t *n_samples) {
    if (!n_samples)
        return LORA_ERR_INVAL;
    const size_t total = lora_modulate_sample_count(params, fs, n_symbols);
    if (total == 0 || total > sample_cap)
        return LORA_ERR_INVAL;
    if (lora_modulate_range(symbols, n_symbols, params, fs, 0, total, out_re,
                            out_im)
        != 0)
        return LORA_ERR_INVAL;
    *n_samples = total;
    return LORA_OK;
}
