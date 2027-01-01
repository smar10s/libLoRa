#ifndef LIBLORA_FFT_H
#define LIBLORA_FFT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque FFT plan.  Holds backend-specific state (vDSP setup, FFTW plan and
 * workspace) for an N-point complex FFT.
 *
 * Ownership: the caller owns plans and transform buffers and frees them with
 * the matching destroy/free call.  A plan and its buffers may be used from one
 * thread at a time; independent plans may run on separate threads.  Creating
 * and destroying plans is serialized internally because the FFTW planner is
 * process-global.  The transform borrows input buffers and writes output
 * buffers, which may alias the input only when explicitly noted by a caller. */
typedef struct lora_fft_plan lora_fft_plan;

/* Create/destroy an N-point plan.  N must be a power of two (the LoRa symbol
 * FFT sizes are 2^SF, 128..4096). */
lora_fft_plan *lora_fft_plan_create(size_t n);
void           lora_fft_plan_destroy(lora_fft_plan *plan);

/* Allocate/free a transform buffer of ``n_floats`` floats.  SIMD backends
 * (FFTW3 with SSE/NEON) require the arrays passed to lora_fft_forward /
 * lora_fft_inverse to share the plan's alignment; allocate them with this, not
 * malloc.  A differently aligned buffer still computes correctly (the backend
 * falls back to an internal copy) but loses the zero-copy fast path. */
float *lora_fft_alloc(size_t n_floats);
void   lora_fft_free(float *p);

/* Forward FFT (no scaling): X[k] = sum x[n] exp(-j 2pi k n / N).
 * Split-complex format: separate real/imag arrays of length N.  The plan is
 * mutated (workspace) and is not safe to share across threads. */
void lora_fft_forward(lora_fft_plan *plan,
                      const float *in_real, const float *in_imag,
                      float *out_real, float *out_imag);

/* Inverse FFT with 1/N scaling: x[n] = (1/N) sum X[k] exp(+j 2pi k n / N). */
void lora_fft_inverse(lora_fft_plan *plan,
                      const float *in_real, const float *in_imag,
                      float *out_real, float *out_imag);

#ifdef __cplusplus
}
#endif

#endif /* LIBLORA_FFT_H */
