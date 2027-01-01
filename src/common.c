/* common.c -- shared LoRa PHY primitives (see include/liblora/common.h). */

#include "liblora/common.h"

#include <string.h>

#include "hamming.h"

/* The tapped bits, solved from a 255 B capture (docs/lora-phy.md#whitening).
 * The register shifts left and feeds their parity back into bit 0. */
#define WHITENING_TAPS 0xB8u

uint8_t lora_whitening_next(uint8_t state) {
    uint8_t t = (uint8_t)(state & WHITENING_TAPS);
    t ^= (uint8_t)(t >> 4);
    t ^= (uint8_t)(t >> 2);
    t ^= (uint8_t)(t >> 1);
    return (uint8_t)((uint8_t)(state << 1) | (t & 1u));
}

uint16_t lora_crc16(const uint8_t *data, size_t len) {
    uint16_t crc = 0;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint16_t)data[i] << 8;
        for (int bit = 0; bit < 8; bit++) {
            crc = (crc & 0x8000u) ? (uint16_t)((crc << 1) ^ 0x1021u)
                                  : (uint16_t)(crc << 1);
        }
    }
    return crc;
}

uint16_t lora_payload_crc(const uint8_t *payload, size_t len) {
    const size_t body = (len > 2) ? len - 2 : 0;
    uint16_t crc = lora_crc16(payload, body);
    if (len >= 1)
        crc ^= (uint16_t)payload[len - 1];
    if (len >= 2)
        crc ^= (uint16_t)payload[len - 2] << 8;
    return crc;
}

/* Five GF(2) rows solved from 16 header captures (PROVENANCE.md,
 * "Header checksum").  Bit 11 is the payload-length MSB; bit 0 is the CRC
 * flag.  Reproduces 16/16. */
static const uint16_t HDR_CHECK_MASKS[5] = {
    0x012F, 0x0257, 0x049A, 0x08E1, 0x0F00,
};

static int parity16(uint16_t v) {
    int p = 0;
    while (v) {
        p ^= 1;
        v &= (uint16_t)(v - 1u);
    }
    return p;
}

uint8_t lora_header_checksum(uint16_t h12) {
    uint8_t chk = 0;
    for (int bit = 0; bit < 5; bit++) {
        const uint16_t row = (uint16_t)(h12 & HDR_CHECK_MASKS[bit]);
        chk = (uint8_t)(chk | (uint8_t)(parity16(row) << bit));
    }
    return chk;
}

uint16_t lora_gray_encode(uint16_t x) {
    uint16_t b = x;
    for (uint16_t mask = (uint16_t)(x >> 1); mask; mask >>= 1)
        b ^= mask;
    return b;
}

uint16_t lora_gray_decode(uint16_t x) {
    return (uint16_t)(x ^ (x >> 1));
}

/* Measured generator rows: codeword bit positions set by data bit b
 * (PROVENANCE.md, "Block code"). */
static const uint8_t HAMMING_CR1_ROWS[4] = {0x11, 0x12, 0x14, 0x18};
static const uint8_t HAMMING_CR4_ROWS[4] = {0xD1, 0x72, 0xB4, 0xE8};

uint16_t lora_hamming_encode(uint8_t nibble, int cr) {
    const uint8_t *rows = (cr == 1) ? HAMMING_CR1_ROWS : HAMMING_CR4_ROWS;
    const int codeword_bits = cr + 4;
    const uint16_t mask = (uint16_t)((1u << codeword_bits) - 1u);

    /* Bit r of ``code`` is transmitted bit r, so bit 0 goes first. */
    uint16_t code = 0;
    for (int b = 0; b < 4; b++) {
        if ((nibble >> b) & 1u)
            code ^= rows[b];
    }
    code &= mask;

    uint16_t out = 0;
    for (int r = 0; r < codeword_bits; r++)
        out = (uint16_t)((out << 1) | ((code >> r) & 1u));
    return out;
}

static int hamming_distance(uint16_t a, uint16_t b) {
    uint16_t v = (uint16_t)(a ^ b);
    int n = 0;
    while (v) {
        n++;
        v &= (uint16_t)(v - 1u);
    }
    return n;
}

uint8_t lora_hamming_decode(uint16_t codeword, int cr) {
    const int codeword_bits = cr + 4;

    if (cr >= 3) {
        int best_nibble = 0;
        int best_distance = codeword_bits + 1;
        for (int nibble = 0; nibble < 16; nibble++) {
            const int d = hamming_distance(
                codeword, lora_hamming_encode((uint8_t)nibble, cr));
            if (d < best_distance) {
                best_distance = d;
                best_nibble = nibble;
            }
        }
        if (best_distance <= 1)
            return (uint8_t)best_nibble;
    }

    /* Leave an uncorrectable error as received: return the four data bits in
     * wire order (data bit 3 is the most significant). */
    uint8_t out = 0;
    for (int b = 0; b < 4; b++)
        out = (uint8_t)(out | (((codeword >> (codeword_bits - 1 - b)) & 1u) << b));
    return out;
}

lora_params_t lora_params(uint8_t sf, uint32_t bw_hz, uint8_t cr) {
    lora_params_t p;
    memset(&p, 0, sizeof(p));
    p.sf = sf;
    p.bw_hz = bw_hz;
    p.cr = cr;
    p.has_crc = true;
    p.allow_crc_off = false;
    p.sync_word = LORA_SYNC_WORD;
    p.preamble_len = (sf <= 6) ? 12u : 8u;
    lora_sync_accept_add(&p, LORA_SYNC_WORD);
    return p;
}

void lora_sync_accept_add(lora_params_t *params, uint8_t sync_word) {
    if (params)
        params->sync_accept[sync_word >> 3] |= (uint8_t)(1u << (sync_word & 7));
}

void lora_sync_accept_all(lora_params_t *params) {
    if (params)
        memset(params->sync_accept, 0xFF, sizeof(params->sync_accept));
}

bool lora_sync_accepts(const lora_params_t *params, uint8_t sync_word) {
    if (!params)
        return false;
    return (params->sync_accept[sync_word >> 3] >> (sync_word & 7)) & 1u;
}

/* A nibble of 8 or more is negative, so F sits eight bins below zero.  The
 * mask wraps it into 0 .. 2^sf - 1. */
static uint16_t sync_nibble_bin(unsigned nibble, uint8_t sf) {
    const int v = ((int)nibble - (nibble >= 8 ? 16 : 0)) * 8;
    return (uint16_t)((unsigned)v & ((1u << sf) - 1u));
}

void lora_sync_bins(uint8_t sync_word, uint8_t sf, uint16_t out[2]) {
    if (sf < LORA_SF_MIN || sf > LORA_SF_MAX) {
        out[0] = out[1] = 0;
        return;
    }
    out[0] = sync_nibble_bin(sync_word >> 4, sf);
    out[1] = sync_nibble_bin(sync_word & 0xFu, sf);
}

bool lora_has_ldro(uint8_t sf, uint32_t bw_hz) {
    return (sf == 11 && bw_hz == 125000u) || (sf == 12 && bw_hz == 125000u)
        || (sf == 12 && bw_hz == 250000u);
}

bool lora_ldro(const lora_params_t *params) {
    return params && lora_has_ldro(params->sf, params->bw_hz);
}

size_t lora_total_symbol_count(uint8_t sf, uint8_t cr, uint8_t payload_len,
                               bool has_crc, bool ldro) {
    if (sf < LORA_SF_MIN || sf > LORA_SF_MAX || cr < LORA_CR_MIN || cr > LORA_CR_MAX)
        return 0;
    if (payload_len < LORA_PAYLOAD_MIN)
        return 0;
    /* SF5/6 have no LDRO branch and use a 20 numerator constant (docs/lora-phy.md#time-on-air). */
    const int num = 8 * payload_len - 4 * sf + (sf <= 6 ? 20 : 28)
                    + (has_crc ? 16 : 0);
    const int den = 4 * ((ldro && sf > 6) ? sf - 2 : sf);
    if (num <= 0 || den <= 0)
        return 8;
    const int blocks = (num + den - 1) / den; /* ceil */
    return 8 + (size_t)blocks * (size_t)(cr + 4);
}

int lora_params_valid(const lora_params_t *params) {
    if (!params)
        return LORA_ERR_INVAL;
    if (params->sf < LORA_SF_MIN || params->sf > LORA_SF_MAX)
        return LORA_ERR_INVAL;
    if (params->cr < LORA_CR_MIN || params->cr > LORA_CR_MAX)
        return LORA_ERR_INVAL;
    if (params->bw_hz != 125000u && params->bw_hz != 250000u
        && params->bw_hz != 500000u)
        return LORA_ERR_INVAL;
    if (params->preamble_len == 0)
        return LORA_ERR_INVAL;
    return LORA_OK;
}
