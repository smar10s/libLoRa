/* hamming.h -- the measured Hamming(4+cr, 4) block code (internal).
 *
 * The generator rows are the codeword bit positions set by each data bit,
 * solved from the capture deltas (PROVENANCE.md, "Block code").  Bit 0
 * is the first transmitted.  CR2 and CR3 are the CR4 rows truncated; CR1
 * is its own code with one overall-parity bit.
 */

#ifndef LIBLORA_SRC_HAMMING_H
#define LIBLORA_SRC_HAMMING_H

#include <stdint.h>

/* Encode a nibble, first transmitted bit most significant. */
uint16_t lora_hamming_encode(uint8_t nibble, int cr);

/* Decode a codeword to a nibble.  CR3/CR4 correct one bit; a larger error is
 * left uncorrected and the four data bits are returned as received. */
uint8_t lora_hamming_decode(uint16_t codeword, int cr);

#endif /* LIBLORA_SRC_HAMMING_H */
