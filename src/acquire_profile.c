#include "acquire_internal.h"

#ifdef LIBLORA_PROFILE
#include "profile_internal.h"

#include <string.h>
#include <time.h>

lora_profile_t lora__prof;

double lora__profile_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void lora_profile_reset(void) { memset(&lora__prof, 0, sizeof(lora__prof)); }

void lora_profile_get(lora_profile_t *out) {
    if (out)
        *out = lora__prof;
}

void lora__profile_note_crc_test(void) { lora__prof.n_crc_tests++; }
#endif
