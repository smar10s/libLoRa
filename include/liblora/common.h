#ifndef LIBLORA_COMMON_H
#define LIBLORA_COMMON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Return codes shared by the PHY API.  Zero is success.  A decoder that ran
 * but found no packet returns LORA_NO_DECODE, which is positive.  Negative
 * values are errors: a bad argument, a window the ring already overwrote, or
 * an allocation failure.  Functions that return a count return it instead of
 * LORA_OK. */
enum {
    LORA_OK          = 0,
    LORA_NO_DECODE   = 1,
    LORA_ERR_INVAL   = -1,
    LORA_ERR_OVERRUN = -2,
    LORA_ERR_NOMEM   = -3,
};

/* Primitives in this header are pure.  ``lora_params`` returns a value, and
 * the mutators write only the caller-owned ``params`` they are given. */

/* Specification envelope (ARCHITECTURE.md). */
enum {
    LORA_SF_MIN        = 5,
    LORA_SF_MAX        = 12,
    LORA_PAYLOAD_MIN   = 1,
    LORA_PAYLOAD_MAX   = 255,
    LORA_CR_MIN        = 1,
    LORA_CR_MAX        = 4,
    LORA_SYNC_WORD     = 0x12, /* the private-network sync byte */
    /* Longest explicit-header frame in symbols, header included: SF5, CR4,
     * 255 B with CRC, and also SF7/CR4/255 B with LDRO forced on.  Sizes
     * any symbol buffer. */
    LORA_SYMBOLS_MAX   = 832,
};

/* A LoRa PHY configuration.  Bandwidth is in Hz so that the integer
 * oversampling ratio fs/bw stays exact (decisions.md D2).
 *
 * Build one with lora_params(), which sets the defaults below, then change
 * fields as needed.  A zero-filled struct is not a usable default: its sync
 * byte is 0x00 and its accept set is empty, which a receiver rejects. */
typedef struct {
    uint8_t  sf;            /* 5..12 */
    uint32_t bw_hz;         /* 125000 / 250000 / 500000 */
    uint8_t  cr;            /* 1..4  (4/5 .. 4/8) */
    bool     has_crc;       /* encoder: append the 16-bit payload CRC */
    bool     allow_crc_off; /* receiver: accept a header that declares no CRC
                             * (decisions.md D10).  Default false. */
    uint8_t  sync_word;     /* encoder: the sync byte sent.  Default 0x12. */
    uint8_t  preamble_len;  /* encoder: up-chirps before the sync.  Default
                             * 8, or 12 at SF5/6.  Any count >= 1 is sent
                             * as-is; the silicon does not enforce a floor. */
    uint8_t  sync_accept[32]; /* receiver: the accepted sync bytes, one bit
                               * per byte value.  Default {0x12}.  Every
                               * accepted byte is one more chance for noise
                               * to pass the sync check.  The frame-head
                               * path (decisions.md D12) runs only while
                               * the set holds at most four distinct sync
                               * chirp pairs; a wider set is found by its
                               * preamble alone. */
} lora_params_t;

/* A configuration with the defaults: payload CRC on, CRC-off frames
 * rejected, sync byte 0x12 sent and the only one accepted, preamble 8 (12 at
 * SF5/6). */
lora_params_t lora_params(uint8_t sf, uint32_t bw_hz, uint8_t cr);

/* Add one byte to the receiver's accepted sync set. */
void lora_sync_accept_add(lora_params_t *params, uint8_t sync_word);

/* Accept every sync byte.  The result still names the byte it matched. */
void lora_sync_accept_all(lora_params_t *params);

/* True when the receiver accepts this sync byte. */
bool lora_sync_accepts(const lora_params_t *params, uint8_t sync_word);

/* The two sync chirps' values for a sync byte at this SF: each nibble
 * steps eight bins, high nibble first (docs/lora-phy.md#frame).  A nibble of
 * 8 or more is negative, so F sits eight bins below zero.  Values wrap at
 * 2^sf, so at SF5 and SF6 two bytes can send the same chirps.  An SF outside
 * 5..12 gives two zeros. */
void lora_sync_bins(uint8_t sync_word, uint8_t sf, uint16_t out[2]);

/* Whitening register (docs/lora-phy.md#whitening).  Each payload byte is
 * XORed with the register state, starting from the seed.  Step the register
 * once per byte. */
enum { LORA_WHITENING_SEED = 0xFF };
uint8_t lora_whitening_next(uint8_t state);

/* CRC-16/CCITT, poly 0x1021, init 0x0000. */
uint16_t lora_crc16(const uint8_t *data, size_t len);

/* SX126x payload CRC: CCITT over all but the last two bytes, XORed with the
 * last two (final byte low half, the one before it high half).  Lengths 1
 * and 2 have no body, so each guard adds only the bytes present
 * (docs/lora-phy.md#crc). */
uint16_t lora_payload_crc(const uint8_t *payload, size_t len);

/* LoRa explicit-header checksum over the 12 header bits (docs/lora-phy.md#header-checksum).
 * ``h12`` packs the 8-bit payload length in bits 11..4 and the CR(3)+CRC(1)
 * nibble in bits 3..0.  Returns a 5-bit value. */
uint8_t lora_header_checksum(uint16_t h12);

/* LoRa's Gray mapping, named by direction in the radio.  The receiver maps a
 * dechirped bin with ``lora_gray_decode``, x ^ (x >> 1).  The transmitter
 * applies its inverse, ``lora_gray_encode``. */
uint16_t lora_gray_encode(uint16_t x);
uint16_t lora_gray_decode(uint16_t x);

/* True when the SX1262 enables LDRO for this (sf, bw) pair (docs/lora-phy.md#ldro):
 * SF11/BW125, SF12/BW125, SF12/BW250 only. */
bool lora_has_ldro(uint8_t sf, uint32_t bw_hz);

/* lora_has_ldro() for a configuration; false for NULL. */
bool lora_ldro(const lora_params_t *params);

/* Total explicit-header symbol count (the eight header symbols plus payload),
 * the SX1261/2 time-on-air formula; equals the length of
 * ``lora_encode_symbols`` for the same parameters.  With LDRO the denominator
 * uses ``4 * (sf - 2)``; SF5/6 have no LDRO.  Returns 0 for invalid
 * parameters. */
size_t lora_total_symbol_count(uint8_t sf, uint8_t cr, uint8_t payload_len,
                               bool has_crc, bool ldro);

/* LORA_OK when the parameters are inside the envelope, else LORA_ERR_INVAL. */
int lora_params_valid(const lora_params_t *params);

#ifdef __cplusplus
}
#endif

#endif /* LIBLORA_COMMON_H */
