#ifndef LIBLORA_DEMOD_H
#define LIBLORA_DEMOD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "liblora/common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Functions in this header operate only on their arguments and have no
 * mutable global state.  Callers own all input and output buffers. */

/* The explicit-header fields recovered from the eight reduced-rate header
 * symbols. */
typedef struct {
    uint8_t payload_len; /* 1..255 */
    uint8_t cr;          /* 1..4 (4/5 .. 4/8) */
    bool    has_crc;
} lora_header_t;

/* Decode the eight explicit-header symbols (reduced rate: SF-2, CR4/8) from
 * the raw dechirped ``bins``.  Returns LORA_OK and fills ``*out``,
 * LORA_NO_DECODE if the checksum or a field fails, or LORA_ERR_INVAL for a
 * bad argument. */
int lora_decode_header(const uint16_t *bins, size_t n_bins, uint8_t sf,
                       lora_header_t *out);

/* Result of decoding a full symbol-value stream.
 *
 * The frame fields are set by acquisition (lora_decode_window and
 * lora_decode_iq) and are zero from lora_decode_symbols.  Sample positions
 * are absolute indices into the caller's input, at its sample rate. */
typedef struct {
    uint8_t payload[LORA_PAYLOAD_MAX];
    size_t  payload_len;
    uint8_t cr;
    bool    has_crc;
    bool    crc_ok;    /* only meaningful when has_crc */
    bool    tracked;   /* a per-symbol drift correction produced this result */
    int     drift_bins; /* bins corrected at the end of the analysed window */
    bool    ldro;       /* the payload model that decoded */
    int     preamble_len; /* measured preamble up-chirps before the sync;
                           * a frame-head window caps it at 9 (acquire.h) */
    uint8_t sync_word;  /* the accepted sync byte that matched (lowest, when
                         * two accepted bytes send the same chirps) */
    size_t  data_start; /* first header symbol */
    size_t  end;        /* one past the last payload symbol */
    float   snr_db;     /* in-band SNR estimate, signal over noise in BW */
    float   rssi_db;    /* mean input sample power over the frame, in dB;
                         * reference is unit sample amplitude, not dBm */
    float   freq_offset_hz; /* received carrier minus tuned centre, in Hz */
} lora_decode_result_t;

/* Decode a full dechirped symbol-value stream: the eight explicit-header
 * symbols followed by the payload symbols.  ``bins`` holds raw symbol values
 * (0 .. 2^sf - 1) with any global integer residual already applied.  ``cr`` is
 * 0 to take the payload CR from the header, or 1..4 to force it.  ``ldro``
 * selects the SF-2-bits-per-symbol payload model.  Forced LDRO is a diagnostic
 * supported at SF7-12; SF5/6 reject it.  The automatic receiver tries the
 * alternate model only at SF11-12, with the predicted model first.
 *
 * This is the symbol-space cross-language contract (Python
 * ``demod.decode_symbol_bins``): it decodes the single (alignment, LDRO) model
 * it is handed, with no acquisition.  Returns LORA_OK with the payload in
 * ``*out`` (``out->crc_ok`` reports the CRC check).  It returns
 * LORA_NO_DECODE when the header is invalid or the stream is shorter than
 * the header declares, and LORA_ERR_INVAL for a bad argument, including
 * forced LDRO at SF5/6. */
int lora_decode_symbols(const uint16_t *bins, size_t n_bins, uint8_t sf,
                        uint8_t cr, bool ldro, lora_decode_result_t *out);

#ifdef __cplusplus
}
#endif

#endif /* LIBLORA_DEMOD_H */
