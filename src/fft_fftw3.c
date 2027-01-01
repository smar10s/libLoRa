/* fft_fftw3.c -- FFT backend: FFTW3 single precision (libfftw3f).
 *
 * Used for the portable/on-host and ARM builds.  FFTW has optimized codelets
 * for power-of-two sizes and uses SIMD (NEON on ARM) automatically.
 *
 * The guru split-complex interface consumes and produces the caller's separate
 * real/imag arrays directly, so the scan's FFT buffers are transformed without
 * the split<->interleaved packing pass the basic interface required.  That
 * copying was ~24% of FFT time.
 *
 * FFTW's new-array execute requires the arrays to share the plan's alignment
 * (16 bytes for SSE/NEON).  Callers get that by allocating with lora_fft_alloc;
 * a differently aligned buffer takes the internal-copy fallback, which is
 * correct but slower.  The fallback also covers malloc'd arrays, since the host
 * >=16-byte malloc alignment cannot be assumed on the target.
 *
 * FFTW's planner is shared global state.  Creating or destroying plans from
 * two threads at once corrupts the heap.  Decode threads build plans on first
 * use, so one lock serialises planning.  A plan and its buffers are still
 * single-threaded (see fft.h); executing a plan on its owning thread takes no
 * lock. */

#include "liblora/fft.h"

#include <fftw3.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

static pthread_mutex_t g_planner_mu = PTHREAD_MUTEX_INITIALIZER;

struct lora_fft_plan {
    size_t n;
    fftwf_plan plan;   /* forward guru split DFT (backward = swapped pointers) */
    float *wr, *wi;    /* fallback input workspace */
    float *vr, *vi;    /* fallback output workspace */
};

float *lora_fft_alloc(size_t n_floats) {
    return (float *)fftwf_malloc(n_floats * sizeof(float));
}

void lora_fft_free(float *p) {
    if (p)
        fftwf_free(p);
}

lora_fft_plan *lora_fft_plan_create(size_t n) {
    if (n == 0 || (n & (n - 1)) != 0)
        return NULL;

    lora_fft_plan *plan = malloc(sizeof(*plan));
    if (!plan)
        return NULL;

    plan->n  = n;
    plan->wr = fftwf_malloc(n * sizeof(float));
    plan->wi = fftwf_malloc(n * sizeof(float));
    plan->vr = fftwf_malloc(n * sizeof(float));
    plan->vi = fftwf_malloc(n * sizeof(float));
    if (!plan->wr || !plan->wi || !plan->vr || !plan->vi) {
        fftwf_free(plan->wr);
        fftwf_free(plan->wi);
        fftwf_free(plan->vr);
        fftwf_free(plan->vi);
        free(plan);
        return NULL;
    }

    const fftwf_iodim dim = { .n = (int)n, .is = 1, .os = 1 };
    pthread_mutex_lock(&g_planner_mu);
    plan->plan = fftwf_plan_guru_split_dft(1, &dim, 0, NULL, plan->wr, plan->wi,
                                           plan->vr, plan->vi, FFTW_ESTIMATE);
    pthread_mutex_unlock(&g_planner_mu);
    if (!plan->plan) {
        fftwf_free(plan->wr);
        fftwf_free(plan->wi);
        fftwf_free(plan->vr);
        fftwf_free(plan->vi);
        free(plan);
        return NULL;
    }
    return plan;
}

void lora_fft_plan_destroy(lora_fft_plan *plan) {
    if (plan) {
        pthread_mutex_lock(&g_planner_mu);
        fftwf_destroy_plan(plan->plan);
        pthread_mutex_unlock(&g_planner_mu);
        fftwf_free(plan->wr);
        fftwf_free(plan->wi);
        fftwf_free(plan->vr);
        fftwf_free(plan->vi);
        free(plan);
    }
}

/* True when every array shares the alignment of the plan's own workspace and
 * the input does not overlap the output, so FFTW may transform the caller's
 * buffers in place.  An overlapping (in-place) call takes the copy fallback. */
static int plan_aligned(const lora_fft_plan *plan, const float *in_real,
                        const float *in_imag, const float *out_real,
                        const float *out_imag) {
    return in_real != out_real && in_real != out_imag && in_imag != out_real
        && in_imag != out_imag
        && fftwf_alignment_of((float *)in_real) == fftwf_alignment_of(plan->wr)
        && fftwf_alignment_of((float *)in_imag) == fftwf_alignment_of(plan->wi)
        && fftwf_alignment_of((float *)out_real) == fftwf_alignment_of(plan->vr)
        && fftwf_alignment_of((float *)out_imag) == fftwf_alignment_of(plan->vi);
}

void lora_fft_forward(lora_fft_plan *plan,
                      const float *in_real, const float *in_imag,
                      float *out_real, float *out_imag) {
    if (plan_aligned(plan, in_real, in_imag, out_real, out_imag)) {
        fftwf_execute_split_dft(plan->plan, (float *)in_real, (float *)in_imag,
                                out_real, out_imag);
        return;
    }
    memcpy(plan->wr, in_real, plan->n * sizeof(float));
    memcpy(plan->wi, in_imag, plan->n * sizeof(float));
    fftwf_execute_split_dft(plan->plan, plan->wr, plan->wi, plan->vr, plan->vi);
    memcpy(out_real, plan->vr, plan->n * sizeof(float));
    memcpy(out_imag, plan->vi, plan->n * sizeof(float));
}

void lora_fft_inverse(lora_fft_plan *plan,
                      const float *in_real, const float *in_imag,
                      float *out_real, float *out_imag) {
    /* The guru split planner is forward-only; the backward transform is the
     * forward transform with real and imaginary parts swapped (FFTW manual
     * 4.5.3).  With that mapping the function's "real output" lands in the
     * imag array and vice versa, which is exactly what stores the backward
     * transform in (out_real, out_imag). */
    if (plan_aligned(plan, in_real, in_imag, out_real, out_imag)) {
        fftwf_execute_split_dft(plan->plan, (float *)in_imag, (float *)in_real,
                                out_imag, out_real);
    } else {
        memcpy(plan->wr, in_imag, plan->n * sizeof(float));
        memcpy(plan->wi, in_real, plan->n * sizeof(float));
        fftwf_execute_split_dft(plan->plan, plan->wr, plan->wi, plan->vi,
                                plan->vr);
        memcpy(out_real, plan->vr, plan->n * sizeof(float));
        memcpy(out_imag, plan->vi, plan->n * sizeof(float));
    }

    const float scale = 1.0f / (float)plan->n;
    for (size_t i = 0; i < plan->n; i++) {
        out_real[i] *= scale;
        out_imag[i] *= scale;
    }
}
