#ifndef LIBLORA_PROFILE_H
#define LIBLORA_PROFILE_H

/* Optional per-phase decoder profiling, compiled only when LIBLORA_PROFILE is
 * defined (CMake: -DLIBLORA_PROFILE=ON; scripts/build_arm.sh with
 * LIBLORA_PROFILE=1).  The normal build is untouched: no header, no symbols,
 * no hot-path timing.
 *
 * The counters are process-global and accumulate across calls until
 * lora_profile_reset().  This is not a thread-safe API: concurrent decode
 * threads race on the counters.  A single decode worker thread, as in the
 * Pluto backend, is safe to profile; the on-target bench forks one process
 * per core, so each worker keeps its own copy.
 *
 * Phases mirror src/acquire_decode.c's decode_one_candidate path.  All times are
 * CLOCK_MONOTONIC seconds.  ``n_candidates`` / ``n_grid_entries`` let a reader
 * normalize the totals; ``n_grid_entries`` counts entries into the frame
 * decode path, including attempts whose sync check fails. */

#ifdef LIBLORA_PROFILE

#include "liblora/acquire.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    /* estimate_frame_start breakdown (D7 joint SFD estimator) */
    double estimate_s;         /* whole estimate_frame_start call (incl. failures) */
    double estimate_coarse_s;  /* fixed dechirp-sharpness SFD scan */
    double estimate_dechirp_s; /* zero-padded SFD + preamble dechirps */
    /* decode_one_candidate breakdown */
    double grid_s;         /* frame decode: sync, header and payload */
    double cfo_table_s;    /* carrier table build (N + os terms) */
    double extract_s;      /* extract_bins (dechirp fold + FFT + argmax) */
    double fec_s;          /* lora_decode_symbols (deinterleave/Hamming/CRC) */
    unsigned n_candidates;
    unsigned n_grid_entries;
    /* Receiver-level.  ``n_detect_calls`` counts preamble scans;
     * ``n_detect_scan_s`` is their time.  The split path and lora_decode_iq
     * both charge detection here. */
    unsigned n_detect_calls;
    double detect_scan_s;  /* find_preamble_coarse */
    /* Acceptance stages, counted per decode attempt (a candidate can run
     * twice, D8).  ``n_sync_checked`` read the sync chirps; ``n_sync_pass``
     * matched an accepted sync byte; ``n_header_pass`` has a valid header
     * checksum and field range; ``n_header_no_crc`` is the subset announcing
     * no CRC; and ``n_crc_tests`` counts payload-CRC comparisons. */
    unsigned long n_sync_checked;
    unsigned long n_sync_pass;
    unsigned long n_header_pass;
    unsigned long n_header_no_crc;
    unsigned long n_crc_tests;
} lora_profile_t;

/* Zero all accumulators. */
void lora_profile_reset(void);

/* Copy the current accumulators to ``out`` (NULL is a no-op). */
void lora_profile_get(lora_profile_t *out);

/* Carrier-predicted clock offset from the last decode-window attempt. */
double lora_profile_last_prior(void);

/* Replace the carrier-derived prior with a fixed offset.  Measurement aid. */
void lora_profile_force_prior(int on, double eps);

/* A/B measurement: the carrier-predicted clock ratio for one detection
 * window, estimated the same way as the split decoder.  Bounded to the window.
 * Returns 0 and writes *eps; negative on invalid arguments or allocation
 * failure. */
int lora_profile_window_prior(const float *re, const float *im,
                              size_t n_samples, const lora_detection_t *det,
                              const lora_params_t *params, uint32_t fs,
                              uint32_t rf_hz, double *eps);

/* A/B measurement: decode one window with the clock ratio fused into the
 * dechirp reads (the fused arm). */
int lora_profile_decode_window_fused(const float *re, const float *im,
                                     size_t n_samples,
                                     const lora_detection_t *det,
                                     const lora_params_t *params, uint32_t fs,
                                     uint32_t rf_hz, double eps,
                                     lora_decode_result_t *out);

#ifdef __cplusplus
}
#endif

#endif /* LIBLORA_PROFILE */

#endif /* LIBLORA_PROFILE_H */
