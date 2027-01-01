/* fft_vdsp.c -- FFT backend: Apple vDSP (Accelerate.framework).
 *
 * vDSP's native complex layout is split complex, so no packing is needed.
 * The LoRa symbol FFT sizes are powers of two (2^SF, 128..4096). */

#include "liblora/fft.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>

struct lora_fft_plan {
    size_t n;
    int log2_n;
    FFTSetup setup;
};

lora_fft_plan *lora_fft_plan_create(size_t n) {
    if (n == 0 || (n & (n - 1)) != 0)
        return NULL;

    lora_fft_plan *plan = malloc(sizeof(*plan));
    if (!plan)
        return NULL;

    plan->n      = n;
    plan->log2_n = (int)log2((double)n);
    plan->setup  = vDSP_create_fftsetup((vDSP_Length)plan->log2_n, kFFTRadix2);
    if (!plan->setup) {
        free(plan);
        return NULL;
    }
    return plan;
}

void lora_fft_plan_destroy(lora_fft_plan *plan) {
    if (plan) {
        vDSP_destroy_fftsetup(plan->setup);
        free(plan);
    }
}

/* vDSP operates on the caller's split arrays directly and does not require a
 * particular alignment, so a plain allocation is enough. */
float *lora_fft_alloc(size_t n_floats) {
    return malloc(n_floats * sizeof(float));
}

void lora_fft_free(float *p) {
    free(p);
}

void lora_fft_forward(lora_fft_plan *plan,
                      const float *in_real, const float *in_imag,
                      float *out_real, float *out_imag) {
    DSPSplitComplex input  = {.realp = (float *)in_real, .imagp = (float *)in_imag};
    DSPSplitComplex output = {.realp = out_real, .imagp = out_imag};
    vDSP_fft_zop(plan->setup, &input, 1, &output, 1, plan->log2_n,
                 kFFTDirection_Forward);
}

void lora_fft_inverse(lora_fft_plan *plan,
                      const float *in_real, const float *in_imag,
                      float *out_real, float *out_imag) {
    DSPSplitComplex input  = {.realp = (float *)in_real, .imagp = (float *)in_imag};
    DSPSplitComplex output = {.realp = out_real, .imagp = out_imag};
    vDSP_fft_zop(plan->setup, &input, 1, &output, 1, plan->log2_n,
                 kFFTDirection_Inverse);

    const float scale = 1.0f / (float)plan->n;
    vDSP_vsmul(out_real, 1, &scale, out_real, 1, plan->n);
    vDSP_vsmul(out_imag, 1, &scale, out_imag, 1, plan->n);
}
