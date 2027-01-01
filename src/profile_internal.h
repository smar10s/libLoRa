#ifndef LIBLORA_PROFILE_INTERNAL_H
#define LIBLORA_PROFILE_INTERNAL_H

/* Library-internal profiling hooks (LIBLORA_PROFILE builds only).  Not part
 * of the public API. */

#ifdef LIBLORA_PROFILE
/* Count one payload-CRC comparison.  The demod stage calls it; the counter
 * lives with the other acquisition counters. */
void lora__profile_note_crc_test(void);
#endif

#endif /* LIBLORA_PROFILE_INTERNAL_H */
