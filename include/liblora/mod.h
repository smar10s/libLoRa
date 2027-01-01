#ifndef LIBLORA_MOD_H
#define LIBLORA_MOD_H

#include <stddef.h>
#include <stdint.h>

#include "liblora/common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* All functions in this header are pure and thread-safe.  They borrow their
 * inputs and write only caller-owned outputs. */

/* Encode ``payload`` to the transmitted chirp-value sequence: the eight
 * header symbols followed by the payload symbols, as integers in
 * ``0 .. 2^sf - 1``.
 *
 * Writes at most ``symbol_cap`` values to ``symbols`` and sets ``*n_symbols``.
 * Returns LORA_OK, or LORA_ERR_INVAL for bad params, a bad payload length,
 * or a ``symbol_cap`` too small.  A buffer of ``LORA_SYMBOLS_MAX`` always
 * suffices. */
int lora_encode_symbols(const uint8_t *payload, size_t payload_len,
                        const lora_params_t *params,
                        uint16_t *symbols, size_t symbol_cap,
                        size_t *n_symbols);

/* Build the complex baseband waveform for a chirp-value sequence:
 * ``params->preamble_len`` up-chirps, the two sync chirps, 2.25 down-chirps
 * (SFD), then one chirp per symbol.  ``fs / bw_hz`` must be an integer
 * (decisions.md D2).  Each symbol must be below 2^sf, and there may be at
 * most LORA_SYMBOLS_MAX of them.
 *
 * Output is split complex (``out_re``/``out_im``).  Writes at most
 * ``sample_cap`` samples and sets ``*n_samples``.  Returns LORA_OK or
 * LORA_ERR_INVAL. */
int lora_modulate(const uint16_t *symbols, size_t n_symbols,
                  const lora_params_t *params, uint32_t fs,
                  float *out_re, float *out_im, size_t sample_cap,
                  size_t *n_samples);

/* Write a contiguous sample range of the frame ``lora_modulate`` would
 * produce.  The range may start and end anywhere inside the frame, so a
 * caller with a fixed-size buffer can generate the waveform in chunks.
 * Returns LORA_OK, or LORA_ERR_INVAL for bad parameters or an out-of-frame
 * range. */
int lora_modulate_range(const uint16_t *symbols, size_t n_symbols,
                        const lora_params_t *params, uint32_t fs,
                        size_t sample_offset, size_t sample_count,
                        float *out_re, float *out_im);

/* Exact sample count ``lora_modulate`` writes for the given config/symbols,
 * for buffer sizing.  Returns 0 if the parameters are invalid, or if
 * ``n_symbols`` exceeds LORA_SYMBOLS_MAX. */
size_t lora_modulate_sample_count(const lora_params_t *params, uint32_t fs,
                                  size_t n_symbols);

#ifdef __cplusplus
}
#endif

#endif /* LIBLORA_MOD_H */
