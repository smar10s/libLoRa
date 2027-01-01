#ifndef TEST_UTIL_H
#define TEST_UTIL_H

#include "liblora/common.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* Minimal test framework (no gtest/check), matching the lib80211 pattern. */

typedef struct {
    int passed;
    int failed;
    const char *current_test;
} test_state;

extern test_state g_test_state;

#define TEST_BEGIN(name)                                                                           \
    do {                                                                                           \
        g_test_state.current_test = (name);                                                        \
        printf("  [ RUN  ] %s\n", (name));                                                         \
    } while (0)

#define TEST_PASS()                                                                                \
    do {                                                                                           \
        g_test_state.passed++;                                                                     \
        printf("  [ PASS ] %s\n", g_test_state.current_test);                                      \
    } while (0)

#define TEST_FAIL(...)                                                                             \
    do {                                                                                           \
        g_test_state.failed++;                                                                     \
        printf("  [ FAIL ] %s: ", g_test_state.current_test);                                      \
        printf(__VA_ARGS__);                                                                       \
        printf("\n");                                                                              \
    } while (0)

#define TEST_SUMMARY()                                                                             \
    do {                                                                                           \
        printf("\n  %d passed, %d failed\n", g_test_state.passed, g_test_state.failed);            \
    } while (0)

#define TEST_EXIT() (g_test_state.failed > 0 ? 1 : 0)

bool assert_uint_eq(uint64_t expected, uint64_t actual, const char *label);
bool assert_float_close(
    const float *expected, const float *actual, size_t n, float tol, const char *label);

/* Shared fixtures for deterministic synthetic frames and golden sidecars. */

/* Deterministic xorshift32 source for seeded test noise. */
typedef struct {
    uint32_t state;
} test_rng_t;

void test_rng_seed(test_rng_t *rng, uint32_t seed);
uint32_t test_rng_next(test_rng_t *rng);
double test_rng_uniform(test_rng_t *rng);
double test_rng_gaussian(test_rng_t *rng);
void test_rng_gaussian_pair(test_rng_t *rng, float *g0, float *g1);
void test_rng_bytes(test_rng_t *rng, uint8_t *buf, size_t n);

/* Sequential payload, with the short-capture pattern for one or two bytes. */
void test_fill_payload(uint8_t *payload, size_t len);

/* Exact sample count for a payload of this length. */
size_t test_packet_samples(const lora_params_t *params, uint32_t fs,
                           size_t payload_len);

/* Encode and modulate a payload into caller-owned buffers.  Returns the sample
 * count, or zero on failure. */
size_t test_synth_packet(const lora_params_t *params, uint32_t fs,
                         const uint8_t *payload, size_t payload_len,
                         float *re, float *im, size_t sample_cap);

/* Synthesize a packet between zero runs.  The caller owns the buffers on
 * success.  Returns 0, or -1 on failure. */
int test_synth_padded(const lora_params_t *params, uint32_t fs,
                      const uint8_t *payload, size_t payload_len,
                      size_t lead, size_t trail,
                      float **out_re, float **out_im, size_t *out_n);

/* Read-ahead resample by (1 + eps); past the end is zero-filled. */
int test_compress_clock(float *re, float *im, size_t n, double eps);
/* Rotate the carrier by a constant offset. */
void test_apply_cfo(float *re, float *im, size_t n, double cfo_hz, uint32_t fs);
/* Shift sample clock and carrier together by a coherent crystal error. */
int test_apply_crystal(float *re, float *im, size_t n, double ppm,
                       uint32_t fs, uint32_t rf_hz);

/* One golden sidecar beside an .iq file. */
typedef struct {
    uint8_t sf;
    uint32_t bw_khz;
    uint8_t cr;
    uint32_t fs;
    uint32_t rf_hz;
    uint8_t payload[LORA_PAYLOAD_MAX];
    size_t payload_len;
    int preamble_len;      /* -1 when absent */
    long detection_coarse; /* -1 when absent */
} test_sidecar_t;

int test_sidecar_load(const char *iq_path, test_sidecar_t *out);

/* One oversampled up-chirp of value sym, matching the modulator. */
void test_fill_upchirp(float *re, float *im, uint32_t N, uint32_t os,
                       uint32_t sym);

#endif /* TEST_UTIL_H */
