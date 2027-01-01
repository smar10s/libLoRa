/* test_acquire_dechirp.c -- dechirp fold output-buffer and zero-input checks.
 *
 * Internal-unit test: the ARMv7 NEON spectrum helper must not overwrite the
 * time-domain fold buffers that the drift tracker reads after the call. */

#include "acquire_internal.h"
#include "test_util.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void test_dechirp_fold_preserves_time_domain_buffers(void) {
    TEST_BEGIN("dechirp fold leaves the folded symbol in mr/mi");
    enum { N = 32, OS = 2 };
    const size_t total = (size_t)N * OS;
    float *in_re = malloc(total * sizeof(float));
    float *in_im = malloc(total * sizeof(float));
    float *mr = malloc(N * sizeof(float));
    float *mi = malloc(N * sizeof(float));
    float *fr = malloc(N * sizeof(float));
    float *fi = malloc(N * sizeof(float));
    float *refr = malloc(N * sizeof(float));
    float *refi = malloc(N * sizeof(float));
    lora_fft_plan *plan = lora_fft_plan_create(N);
    bool ok = in_re && in_im && mr && mi && fr && fi && refr && refi && plan;
    if (!ok) {
        TEST_FAIL("allocation");
    } else {
        for (size_t i = 0; i < total; i++) {
            in_re[i] = 1.0f;
            in_im[i] = 0.0f;
        }
        lora__make_upchirp(N, 1, 0, N, refr, refi);
        lora__dechirp_fold(in_re, in_im, 0, N, OS, refr, refi, NULL, NULL,
                           plan, mr, mi, fr, fi, NULL, NULL, 0.0, 0.0, total,
                           0);
        for (uint32_t n = 0; n < N; n++) {
            if (fabsf(mr[n] - refr[n]) > 1e-5f
                || fabsf(mi[n] + refi[n]) > 1e-5f) {
                TEST_FAIL("n=%u mr=%.6f want %.6f mi=%.6f want %.6f", n,
                          (double)mr[n], (double)refr[n], (double)mi[n],
                          (double)-refi[n]);
                ok = false;
                break;
            }
        }
        if (ok)
            TEST_PASS();
    }
    lora_fft_plan_destroy(plan);
    free(in_re);
    free(in_im);
    free(mr);
    free(mi);
    free(fr);
    free(fi);
    free(refr);
    free(refi);
}

static void test_sharp_fold_zero_input_is_zero(void) {
    TEST_BEGIN("sharp fold returns zero for an all-zero window");
    enum { N = 32, OS = 2 };
    const size_t total = (size_t)N * OS;
    float *in_re = calloc(total, sizeof(float));
    float *in_im = calloc(total, sizeof(float));
    float *refr = malloc(total * sizeof(float));
    float *refi = malloc(total * sizeof(float));
    acq_scratch_t sc;
    memset(&sc, 0, sizeof sc);
    bool ok = in_re && in_im && refr && refi
              && lora__acq_scratch_init(&sc, N, OS) == 0;
    if (!ok) {
        TEST_FAIL("allocation");
    } else {
        lora__make_upchirp(N, OS, 0, N * OS, refr, refi);
        const float v = lora__sharp_fold(in_re, in_im, 0, N, OS, refr, refi,
                                         &sc, 0.0, total);
        if (fabsf(v) > 1e-6f) {
            TEST_FAIL("sharp=%g (want 0)", (double)v);
        } else {
            TEST_PASS();
        }
    }
    if (ok)
        lora__acq_scratch_free(&sc);
    free(in_re);
    free(in_im);
    free(refr);
    free(refi);
}

int main(void) {
    test_dechirp_fold_preserves_time_domain_buffers();
    test_sharp_fold_zero_input_is_zero();
    TEST_SUMMARY();
    return TEST_EXIT();
}
