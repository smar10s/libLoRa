/* test_fft.c -- FFT backend: impulse response, forward/inverse round-trip, and
 * the misaligned-buffer contract. */

#include "liblora/fft.h"
#include "test_util.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void test_impulse(void) {
    TEST_BEGIN("fft impulse -> flat spectrum");
    const size_t n = 128;
    lora_fft_plan *plan = lora_fft_plan_create(n);
    if (!plan) {
        TEST_FAIL("plan_create failed");
        return;
    }
    float *ir = lora_fft_alloc(n);
    float *ii = lora_fft_alloc(n);
    float *or_ = lora_fft_alloc(n);
    float *oi = lora_fft_alloc(n);
    float *er = lora_fft_alloc(n);
    float *ei = lora_fft_alloc(n);
    memset(ir, 0, n * sizeof(float));
    memset(ii, 0, n * sizeof(float));
    memset(ei, 0, n * sizeof(float));
    ir[0] = 1.0f;
    for (size_t i = 0; i < n; i++)
        er[i] = 1.0f;

    lora_fft_forward(plan, ir, ii, or_, oi);
    bool ok = assert_float_close(er, or_, n, 1e-4f, "re")
           && assert_float_close(ei, oi, n, 1e-4f, "im");

    lora_fft_free(ir);
    lora_fft_free(ii);
    lora_fft_free(or_);
    lora_fft_free(oi);
    lora_fft_free(er);
    lora_fft_free(ei);
    lora_fft_plan_destroy(plan);
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("impulse spectrum not flat");
}

static void test_roundtrip(void) {
    TEST_BEGIN("fft forward/inverse round-trip");
    const size_t n = 256;
    lora_fft_plan *plan = lora_fft_plan_create(n);
    if (!plan) {
        TEST_FAIL("plan_create failed");
        return;
    }
    float *ir = lora_fft_alloc(n);
    float *ii = lora_fft_alloc(n);
    float *fr = lora_fft_alloc(n);
    float *fi = lora_fft_alloc(n);
    float *br = lora_fft_alloc(n);
    float *bi = lora_fft_alloc(n);
    for (size_t i = 0; i < n; i++) {
        ir[i] = cosf((float)i * 0.37f) + 0.3f * sinf((float)i * 0.11f);
        ii[i] = sinf((float)i * 0.23f);
    }

    lora_fft_forward(plan, ir, ii, fr, fi);
    lora_fft_inverse(plan, fr, fi, br, bi);
    bool ok = assert_float_close(ir, br, n, 1e-4f, "re")
           && assert_float_close(ii, bi, n, 1e-4f, "im");

    lora_fft_free(ir);
    lora_fft_free(ii);
    lora_fft_free(fr);
    lora_fft_free(fi);
    lora_fft_free(br);
    lora_fft_free(bi);
    lora_fft_plan_destroy(plan);
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("round-trip mismatch");
}

/* A caller buffer that does not share the plan's alignment must still compute
 * correctly (the backend falls back to an internal copy), on both the forward
 * and the inverse path.  The +1 element offset breaks the 16-byte alignment a
 * SIMD plan assumes. */
static void test_misaligned(void) {
    TEST_BEGIN("fft accepts misaligned caller buffers");
    const size_t n = 256;
    lora_fft_plan *plan = lora_fft_plan_create(n);
    if (!plan) {
        TEST_FAIL("plan_create failed");
        return;
    }
    float *base_ir = lora_fft_alloc(n + 1);
    float *base_ii = lora_fft_alloc(n + 1);
    float *base_fr = lora_fft_alloc(n + 1);
    float *base_fi = lora_fft_alloc(n + 1);
    float *base_br = lora_fft_alloc(n + 1);
    float *base_bi = lora_fft_alloc(n + 1);
    float *ir = base_ir + 1;
    float *ii = base_ii + 1;
    float *fr = base_fr + 1;
    float *fi = base_fi + 1;
    float *br = base_br + 1;
    float *bi = base_bi + 1;
    for (size_t i = 0; i < n; i++) {
        ir[i] = cosf((float)i * 0.37f) + 0.3f * sinf((float)i * 0.11f);
        ii[i] = sinf((float)i * 0.23f);
    }

    lora_fft_forward(plan, ir, ii, fr, fi);
    lora_fft_inverse(plan, fr, fi, br, bi);
    bool ok = assert_float_close(ir, br, n, 1e-4f, "re")
           && assert_float_close(ii, bi, n, 1e-4f, "im");

    lora_fft_free(base_ir);
    lora_fft_free(base_ii);
    lora_fft_free(base_fr);
    lora_fft_free(base_fi);
    lora_fft_free(base_br);
    lora_fft_free(base_bi);
    lora_fft_plan_destroy(plan);
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("misaligned round-trip mismatch");
}

static void test_bad_size(void) {
    TEST_BEGIN("fft rejects non-power-of-two");
    lora_fft_plan *plan = lora_fft_plan_create(100);
    if (plan) {
        lora_fft_plan_destroy(plan);
        TEST_FAIL("accepted non-power-of-two size");
    } else {
        TEST_PASS();
    }
}

int main(void) {
    test_impulse();
    test_roundtrip();
    test_misaligned();
    test_bad_size();
    TEST_SUMMARY();
    return TEST_EXIT();
}
