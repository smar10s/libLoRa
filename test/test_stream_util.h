#ifndef TEST_STREAM_UTIL_H
#define TEST_STREAM_UTIL_H

#include "liblora/acquire.h"

#include <stddef.h>

#ifndef RF_HZ
#define RF_HZ 915000000u
#endif

/* Push a stream in fixed-size chunks. */
static inline int test_stream_push_chunked(lora_stream_detect_t *sd,
                                           const float *re, const float *im,
                                           size_t n_samples, size_t chunk) {
    size_t off = 0;
    while (off < n_samples) {
        size_t k = n_samples - off;
        if (k > chunk)
            k = chunk;
        const int rc = lora_stream_detect_push(sd, re + off, im + off, k);
        if (rc != 0)
            return rc;
        off += k;
    }
    return 0;
}

/* Decode an extracted streaming window using its own detection.  The window
 * has already been through the detector; a second detect inside
 * lora_decode_iq repeats the scan and its decimation. */
static inline int test_stream_decode_windowed(
    const float *re, const float *im, size_t n, const lora_detection_t *det,
    const lora_params_t *p, uint32_t fs, lora_decode_result_t *r) {
    if (!det || det->coarse < det->window_start)
        return -1;
    lora_detection_t d = *det;
    d.window_start = 0;
    d.window_end = n;
    d.coarse = det->coarse - det->window_start;
    if (d.coarse >= d.window_end)
        return -1;
    return lora_decode_window(re, im, n, &d, p, fs, RF_HZ, r);
}

#endif /* TEST_STREAM_UTIL_H */
