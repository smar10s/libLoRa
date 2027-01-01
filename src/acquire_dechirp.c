/* acquire_dechirp.c -- chirp references, the dechirp fold, and the
 * fractional read helpers shared by the acquisition stages. */

#include "acquire_internal.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(__ARM_NEON) && !defined(__aarch64__)
/* 32-bit ARM NEON versions of the per-symbol hot loops.  The 64-bit host
 * keeps the scalar reference path so the test suite stays bit-exact with the
 * Python oracle. */
static inline float sum4_f32(float32x4_t v) {
    float t[4];
    vst1q_f32(t, v);
    return (t[0] + t[1]) + (t[2] + t[3]);
}

/* sqrt(x) for x >= 0, full precision on ARMv7 NEON (no vector sqrt).  Zero
 * lanes stay zero; clamping them to tiny would give an empty spectrum a
 * finite magnitude. */
static inline float32x4_t vsqrtq_f32_approx(float32x4_t x) {
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t three_half = vdupq_n_f32(1.5f);
    const float32x4_t tiny = vdupq_n_f32(1e-20f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t xs = vmaxq_f32(x, tiny);
    float32x4_t y = vrsqrteq_f32(xs);
    y = vmulq_f32(y, vsubq_f32(
        three_half, vmulq_f32(vmulq_f32(half, xs), vmulq_f32(y, y))));
    y = vmulq_f32(y, vsubq_f32(
        three_half, vmulq_f32(vmulq_f32(half, xs), vmulq_f32(y, y))));
    const float32x4_t sq = vmulq_f32(xs, y);
    return vbslq_f32(vcgtq_f32(x, zero), sq, zero);
}

/* Peak squared magnitude, first index on a tie, and optionally the sum of
 * squared magnitudes.  The first match is found by recomputing the squared
 * magnitudes, so the caller's time-domain buffers are never used as scratch
 * and survive the call. */
static inline int spec_argmax(const float *fr, const float *fi, uint32_t N,
                              float *sum_out) {
    float32x4_t vsum = vdupq_n_f32(0.0f);
    float32x4_t vmax = vdupq_n_f32(-1.0f);
    for (uint32_t n = 0; n < N; n += 4) {
        const float32x4_t re = vld1q_f32(fr + n);
        const float32x4_t im = vld1q_f32(fi + n);
        const float32x4_t m2 = vmlaq_f32(vmulq_f32(re, re), im, im);
        vsum = vaddq_f32(vsum, m2);
        vmax = vmaxq_f32(vmax, m2);
    }
    float tm[4];
    vst1q_f32(tm, vmax);
    const float best = fmaxf(fmaxf(tm[0], tm[1]), fmaxf(tm[2], tm[3]));
    const float32x4_t vbest = vdupq_n_f32(best);
    for (uint32_t n = 0; n < N; n += 4) {
        const float32x4_t re = vld1q_f32(fr + n);
        const float32x4_t im = vld1q_f32(fi + n);
        const float32x4_t m2 = vmlaq_f32(vmulq_f32(re, re), im, im);
        uint32_t eq[4];
        vst1q_u32(eq, vceqq_f32(m2, vbest));
        for (int lane = 0; lane < 4; lane++) {
            if (eq[lane]) {
                if (sum_out)
                    *sum_out = sum4_f32(vsum);
                return (int)(n + (uint32_t)lane);
            }
        }
    }
    if (sum_out)
        *sum_out = sum4_f32(vsum);
    return 0;
}
#endif

/* ------------------------------------------------------------------ */
/* Chirp references                                                    */
/* ------------------------------------------------------------------ */

/* Write ``count`` samples of the chip-rate (os=1, count=N) or oversampled
 * (os, count=N*os) up-chirp for ``symbol``; complex, not conjugated. */
void lora__make_upchirp(uint32_t N, uint32_t os, uint32_t symbol, uint32_t count,
                         float *re, float *im) {
    const double nf = (double)(N - symbol) * (double)os;
    for (uint32_t n = 0; n < count; n++) {
        const double k = (double)n / (double)os;
        const double base = k * k / (2.0 * (double)N);
        const double coef = (double)symbol / (double)N
                          - ((double)n < nf ? 0.5 : 1.5);
        const double ph = 2.0 * LORA_PI * (base + coef * k);
        re[n] = (float)cos(ph);
        im[n] = (float)sin(ph);
    }
}

/* ------------------------------------------------------------------ */
/* Dechirp                                                             */
/* ------------------------------------------------------------------ */

#if defined(__ARM_NEON) && !defined(__aarch64__)
/* Linearly interpolate re[t] for fractional t.  Positions outside the
 * readable span of ``n_avail`` samples read as zero.  The fused clock read
 * uses an incremental 32.32 position so no separate resampled buffer is
 * needed; the constant step replaces the per-sample double multiply and
 * conversion that dominated this read on the Cortex-A9. */
#define INTERP_ONE 4294967296.0
static inline void interp_read(const float *re, const float *im, int64_t fx,
                               size_t n_avail, float *out_re, float *out_im) {
    const int64_t i = fx >> 32;
    if (n_avail < 2 || i < 0 || (size_t)i + 1 >= n_avail) {
        *out_re = 0.0f;
        *out_im = 0.0f;
        return;
    }
    const float frac =
        (float)(uint32_t)(fx & 0xFFFFFFFFLL) * (float)(1.0 / INTERP_ONE);
    *out_re = re[i] + (re[i + 1] - re[i]) * frac;
    *out_im = im[i] + (im[i + 1] - im[i]) * frac;
}
static inline int64_t interp_step(double scale) {
    return (int64_t)llround(scale * INTERP_ONE);
}
static inline int64_t interp_pos(double t) {
    return (int64_t)llround(t * INTERP_ONE);
}
#else
/* Linearly interpolate re[t] for fractional t.  Positions outside the
 * readable span of ``n_avail`` samples read as zero.  The 64-bit host keeps
 * this double reference path so its results stay bit-exact with the Python
 * oracle. */
static inline void lerp_sample(const float *re, const float *im, double t,
                               size_t n_avail, float *out_re, float *out_im) {
    if (n_avail < 2 || t < 0.0 || t >= (double)(n_avail - 1)) {
        *out_re = 0.0f;
        *out_im = 0.0f;
        return;
    }
    const size_t i0 = (size_t)t;
    const float frac = (float)(t - (double)i0);
    *out_re = re[i0] + (re[i0 + 1] - re[i0]) * frac;
    *out_im = im[i0] + (im[i0 + 1] - im[i0]) * frac;
}
#endif

/* Fold ``os`` samples/chip, multiply by conj(ref), FFT, return the argmax bin
 * and the peak magnitude.  ``ref`` is chip-rate (N samples).
 *
 * ``wr``/``wi`` is an optional ``os``-length complex fold weight (NULL for the
 * unweighted mean).  A carrier correction over the window is a linear phase
 * ramp, and the fold is a sum over the ``os`` samples of one chip, so the ramp's
 * within-chip part belongs here and its chip-to-chip part belongs on ``ref``.
 * That removes a per-sample rotation of the whole window.
 *
 * When ``eps != 0`` the signal is read at resampled positions via linear
 * interpolation, fusing the clock correction into the fold.  ``n_avail`` is
 * the readable span from the pointer.  The pointer may sit ``base_off``
 * samples into the window.  The read for local index ``k`` is then at
 * ``(base_off + k) * (1 + eps) - base_off``, as a whole-window resample
 * would place it.
 *
 * ``shift`` moves every read by a fraction of a sample.  It carries the part
 * of the frame timing that the integer data start cannot hold (D7).
 * When both are zero the read is direct (zero overhead). */
int lora__dechirp_fold(const float *re, const float *im, size_t off, uint32_t N,
                        uint32_t os, const float *refr, const float *refi,
                        const float *wr, const float *wi, lora_fft_plan *plan,
                        float *mr, float *mi, float *fr, float *fi,
                        float *peak_out, float *spec_out, double eps,
                        double shift, size_t n_avail, size_t base_off) {
    const float inv_os = 1.0f / (float)os;
    if (eps == 0.0 && shift == 0.0) {
        /* Fast path: direct reads, no interpolation. */
#if defined(__ARM_NEON) && !defined(__aarch64__)
        if (os == 1) {
            const float32x4_t w0 =
                wr ? vdupq_n_f32(wr[0]) : vdupq_n_f32(1.0f);
            const float32x4_t w1 = wr ? vdupq_n_f32(wi[0])
                                      : vdupq_n_f32(0.0f);
            for (uint32_t n = 0; n < N; n += 4) {
                const float32x4_t a = vld1q_f32(re + off + n);
                const float32x4_t b = vld1q_f32(im + off + n);
                const float32x4_t c = vld1q_f32(refr + n);
                const float32x4_t d = vld1q_f32(refi + n);
                const float32x4_t sr = vmlsq_f32(vmulq_f32(a, w0), b, w1);
                const float32x4_t si = vmlaq_f32(vmulq_f32(a, w1), b, w0);
                vst1q_f32(mr + n, vmlaq_f32(vmulq_f32(sr, c), si, d));
                vst1q_f32(mi + n, vmlsq_f32(vmulq_f32(si, c), sr, d));
            }
            goto fold_done;
        }
#endif
        for (uint32_t n = 0; n < N; n++) {
            float sr = 0.0f, si = 0.0f;
            const float *xp = re + off + (size_t)n * os;
            const float *yp = im + off + (size_t)n * os;
            if (wr) {
                for (uint32_t j = 0; j < os; j++) {
                    const float xr = xp[j], xi = yp[j];
                    sr += xr * wr[j] - xi * wi[j];
                    si += xr * wi[j] + xi * wr[j];
                }
            } else {
                for (uint32_t j = 0; j < os; j++) {
                    sr += xp[j];
                    si += yp[j];
                }
            }
            sr *= inv_os;
            si *= inv_os;
            mr[n] = sr * refr[n] + si * refi[n];
            mi[n] = si * refr[n] - sr * refi[n];
        }
    } else {
        /* Interpolated path: read at (base_off+off+k)*(1+eps)-base_off+shift. */
        const double scale = 1.0 + eps;
#if defined(__ARM_NEON) && !defined(__aarch64__)
        const int64_t step = interp_step(scale);
        int64_t fx = interp_pos((double)off * scale
                                + (double)base_off * (scale - 1.0) + shift);
        for (uint32_t n = 0; n < N; n++) {
            float sr = 0.0f, si = 0.0f;
            if (wr) {
                for (uint32_t j = 0; j < os; j++) {
                    float xr, xi;
                    interp_read(re, im, fx, n_avail, &xr, &xi);
                    fx += step;
                    sr += xr * wr[j] - xi * wi[j];
                    si += xr * wi[j] + xi * wr[j];
                }
            } else {
                for (uint32_t j = 0; j < os; j++) {
                    float xr, xi;
                    interp_read(re, im, fx, n_avail, &xr, &xi);
                    fx += step;
                    sr += xr;
                    si += xi;
                }
            }
            sr *= inv_os;
            si *= inv_os;
            mr[n] = sr * refr[n] + si * refi[n];
            mi[n] = si * refr[n] - sr * refi[n];
        }
#else
        const double boff = (double)base_off;
        for (uint32_t n = 0; n < N; n++) {
            float sr = 0.0f, si = 0.0f;
            const size_t base = off + (size_t)n * os;
            if (wr) {
                for (uint32_t j = 0; j < os; j++) {
                    const double t =
                        (boff + (double)(base + j)) * scale - boff + shift;
                    float xr, xi;
                    lerp_sample(re, im, t, n_avail, &xr, &xi);
                    sr += xr * wr[j] - xi * wi[j];
                    si += xr * wi[j] + xi * wr[j];
                }
            } else {
                for (uint32_t j = 0; j < os; j++) {
                    const double t =
                        (boff + (double)(base + j)) * scale - boff + shift;
                    float xr, xi;
                    lerp_sample(re, im, t, n_avail, &xr, &xi);
                    sr += xr;
                    si += xi;
                }
            }
            sr *= inv_os;
            si *= inv_os;
            mr[n] = sr * refr[n] + si * refi[n];
            mi[n] = si * refr[n] - sr * refi[n];
        }
#endif
    }
#if defined(__ARM_NEON) && !defined(__aarch64__)
fold_done:
#endif
    lora_fft_forward(plan, mr, mi, fr, fi);
    int best = 0;
    float total = 0.0f;
#if defined(__ARM_NEON) && !defined(__aarch64__)
    /* Squared magnitude: argmax is invariant under squaring. */
    best = spec_argmax(fr, fi, N, spec_out ? &total : NULL);
    const float best_mag = fr[best] * fr[best] + fi[best] * fi[best];
#else
    float best_mag = -1.0f;
    for (uint32_t n = 0; n < N; n++) {
        /* Squared magnitude: argmax is invariant under squaring, so the sqrt is
         * paid once for the winner instead of N times per dechirp. */
        const float mag = fr[n] * fr[n] + fi[n] * fi[n];
        if (spec_out)
            total += mag;
        if (mag > best_mag) {
            best_mag = mag;
            best = (int)n;
        }
    }
#endif
    if (peak_out)
        *peak_out = sqrtf(best_mag);
    if (spec_out) {
        /* Five bins around the peak hold the dechirped tone; the rest of the
         * spectrum is the noise reference. */
        float sig = 0.0f;
        for (int d = -2; d <= 2; d++) {
            const uint32_t k = (uint32_t)((best + d + (int)N) % (int)N);
            sig += fr[k] * fr[k] + fi[k] * fi[k];
        }
        spec_out[0] = sig;
        spec_out[1] = total;
    }
    return best;
}
/* Fold ``count`` chips from ``off`` to one sample per chip (the mean of
 * ``os`` samples).  A nonzero ``eps`` reads at the resampled positions, as
 * the fused clock read does. */
void lora__fold_chips(const float *re, const float *im, size_t off,
                       size_t count, uint32_t os, double eps, size_t n_avail,
                       float *xr, float *xi) {
    const float inv = 1.0f / (float)os;
    const double scale = 1.0 + eps;
#if defined(__ARM_NEON) && !defined(__aarch64__)
    const int64_t step = interp_step(scale);
    int64_t fx = 0;
#endif
    for (size_t c = 0; c < count; c++) {
        float sr = 0.0f, si = 0.0f;
        const size_t base = off + c * os;
        if (eps == 0.0) {
            for (uint32_t j = 0; j < os; j++) {
                sr += re[base + j];
                si += im[base + j];
            }
        } else {
#if defined(__ARM_NEON) && !defined(__aarch64__)
            if (c == 0)
                fx = interp_pos((double)off * scale);
            for (uint32_t j = 0; j < os; j++) {
                float a, b;
                interp_read(re, im, fx, n_avail, &a, &b);
                fx += step;
                sr += a;
                si += b;
            }
#else
            for (uint32_t j = 0; j < os; j++) {
                float a, b;
                lerp_sample(re, im, (double)(base + j) * scale, n_avail,
                            &a, &b);
                sr += a;
                si += b;
            }
#endif
        }
        xr[c] = sr * inv;
        xi[c] = si * inv;
    }
}
/* Multiply the full-rate segment by ``ref`` and fold os->1 (mean), leaving the
 * chip-rate mixed product.  ``ref`` is used as given (the caller conjugates it
 * where acquire.py does): the joint estimator's bin algebra depends on the
 * plain product, unlike lora__dechirp_fold, which conjugates its reference.  Folding after the multiply decimates a linear-phase tone: it
 * changes the amplitude by a constant but not the peak bin. */
static void mix_fold(const float *re, const float *im, size_t off, uint32_t N,
                     uint32_t os, const float *refr, const float *refi,
                     float *outr, float *outi, double eps, size_t n_avail,
                     double shift) {
    const float inv_os = 1.0f / (float)os;
    if (eps == 0.0 && shift == 0.0) {
#if defined(__ARM_NEON) && !defined(__aarch64__)
        if (os == 1) {
            for (uint32_t n = 0; n < N; n += 4) {
                const float32x4_t a = vld1q_f32(re + off + n);
                const float32x4_t b = vld1q_f32(im + off + n);
                const float32x4_t c = vld1q_f32(refr + n);
                const float32x4_t d = vld1q_f32(refi + n);
                vst1q_f32(outr + n, vmlsq_f32(vmulq_f32(a, c), b, d));
                vst1q_f32(outi + n, vmlaq_f32(vmulq_f32(a, d), b, c));
            }
            return;
        }
#endif
        for (uint32_t n = 0; n < N; n++) {
            float sr = 0.0f, si = 0.0f;
            const float *xp = re + off + (size_t)n * os;
            const float *yp = im + off + (size_t)n * os;
            const float *rp = refr + (size_t)n * os;
            const float *ip = refi + (size_t)n * os;
            for (uint32_t j = 0; j < os; j++) {
                const float xr = xp[j], xi = yp[j];
                const float rr = rp[j], ri = ip[j];
                sr += xr * rr - xi * ri;
                si += xr * ri + xi * rr;
            }
            outr[n] = sr * inv_os;
            outi[n] = si * inv_os;
        }
    } else {
        const double scale = 1.0 + eps;
#if defined(__ARM_NEON) && !defined(__aarch64__)
        const int64_t step = interp_step(scale);
        int64_t fx = interp_pos((double)off * scale + shift);
        for (uint32_t n = 0; n < N; n++) {
            float sr = 0.0f, si = 0.0f;
            const float *rp = refr + (size_t)n * os;
            const float *ip = refi + (size_t)n * os;
            for (uint32_t j = 0; j < os; j++) {
                float xr, xi;
                interp_read(re, im, fx, n_avail, &xr, &xi);
                fx += step;
                const float rr = rp[j], ri = ip[j];
                sr += xr * rr - xi * ri;
                si += xr * ri + xi * rr;
            }
            outr[n] = sr * inv_os;
            outi[n] = si * inv_os;
        }
#else
        for (uint32_t n = 0; n < N; n++) {
            float sr = 0.0f, si = 0.0f;
            const size_t base = off + (size_t)n * os;
            const float *rp = refr + (size_t)n * os;
            const float *ip = refi + (size_t)n * os;
            for (uint32_t j = 0; j < os; j++) {
                const double t = (double)(base + j) * scale + shift;
                float xr, xi;
                lerp_sample(re, im, t, n_avail, &xr, &xi);
                const float rr = rp[j], ri = ip[j];
                sr += xr * rr - xi * ri;
                si += xr * ri + xi * rr;
            }
            outr[n] = sr * inv_os;
            outi[n] = si * inv_os;
        }
#endif
    }
}

/* Peak-to-mean of the chip-folded dechirp, one N-point FFT
 * (acquire._sharp_fold). */
float lora__sharp_fold(const float *re, const float *im, size_t off, uint32_t N,
                        uint32_t os, const float *refr, const float *refi,
                        acq_scratch_t *sc, double eps, size_t n_avail) {
    mix_fold(re, im, off, N, os, refr, refi, sc->cr, sc->ci, eps, n_avail, 0.0);
    lora_fft_forward(sc->plan, sc->cr, sc->ci, sc->fr, sc->fi);
    float mx = 0.0f, sum = 0.0f;
#if defined(__ARM_NEON) && !defined(__aarch64__)
    {
        float32x4_t vmax = vdupq_n_f32(0.0f);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        for (uint32_t n = 0; n < N; n += 4) {
            const float32x4_t re = vld1q_f32(sc->fr + n);
            const float32x4_t im = vld1q_f32(sc->fi + n);
            const float32x4_t mag =
                vsqrtq_f32_approx(vmlaq_f32(vmulq_f32(re, re), im, im));
            vmax = vmaxq_f32(vmax, mag);
            vsum = vaddq_f32(vsum, mag);
        }
        float tm[4], ts[4];
        vst1q_f32(tm, vmax);
        vst1q_f32(ts, vsum);
        mx = fmaxf(fmaxf(tm[0], tm[1]), fmaxf(tm[2], tm[3]));
        sum = (ts[0] + ts[1]) + (ts[2] + ts[3]);
    }
#else
    for (uint32_t n = 0; n < N; n++) {
        const float mag = sqrtf(sc->fr[n] * sc->fr[n] + sc->fi[n] * sc->fi[n]);
        if (mag > mx)
            mx = mag;
        sum += mag;
    }
#endif
    return mx / (sum / (float)N + 1e-30f);
}

/* The spectrum's peak bin with a parabolic sub-bin fraction, signed: bins
 * past m/2 read as negative. */
static float signed_peak(const float *fr, const float *fi, size_t m) {
    size_t best = 0;
    float best_mag = -1.0f;
#if defined(__ARM_NEON) && !defined(__aarch64__)
    best = (size_t)spec_argmax(fr, fi, (uint32_t)m, NULL);
    best_mag = fr[best] * fr[best] + fi[best] * fi[best];
#else
    for (size_t n = 0; n < m; n++) {
        /* Squared magnitude: argmax is invariant under squaring. */
        const float mag = fr[n] * fr[n] + fi[n] * fi[n];
        if (mag > best_mag) {
            best_mag = mag;
            best = n;
        }
    }
#endif
    const size_t im1 = (best + m - 1) % m;
    const size_t ip1 = (best + 1) % m;
    const float y1 = sqrtf(best_mag);
    const float y0 = sqrtf(fr[im1] * fr[im1] + fi[im1] * fi[im1]);
    const float y2 = sqrtf(fr[ip1] * fr[ip1] + fi[ip1] * fi[ip1]);
    const float den = y0 - 2.0f * y1 + y2;
    const float frac = den != 0.0f ? 0.5f * (y0 - y2) / den : 0.0f;
    const long kk = ((long)best <= (long)(m / 2)) ? (long)best
                                                  : (long)best - (long)m;
    return (float)kk + frac;
}

/* Signed zero-padded dechirp bin (+ parabolic fraction), folded to [-N/2, N/2)
 * (acquire._dechirp_zp, folded form).  ``ref`` is the full-rate reference
 * already conjugated as the caller requires. */
static float dechirp_zp(const float *re, const float *im, size_t off, uint32_t N,
                        uint32_t os, const float *refr, const float *refi,
                        acq_scratch_t *sc, double eps, size_t n_avail, double shift) {
    const size_t m = (size_t)N * DECHIRP_ZP;
    mix_fold(re, im, off, N, os, refr, refi, sc->cr, sc->ci, eps, n_avail, shift);
    for (uint32_t n = 0; n < N; n++) {
        sc->zr[n] = sc->cr[n];
        sc->zi[n] = sc->ci[n];
    }
    for (size_t n = N; n < m; n++)
        sc->zr[n] = sc->zi[n] = 0.0f;
    lora_fft_forward(sc->plan_zp, sc->zr, sc->zi, sc->zfr, sc->zfi);
    return signed_peak(sc->zfr, sc->zfi, m) / (float)DECHIRP_ZP;
}

/* Same signed sub-bin dechirp on the N-point grid instead of the padded
 * one.  Coarser by the interpolation error, so it is only for the clock prior,
 * which needs the carrier to within a fraction of a bin. */
static float dechirp_coarse(const float *re, const float *im, size_t off,
                            uint32_t N, uint32_t os, const float *refr,
                            const float *refi, acq_scratch_t *sc, double eps,
                            size_t n_avail, double shift) {
    mix_fold(re, im, off, N, os, refr, refi, sc->cr, sc->ci, eps, n_avail, shift);
    lora_fft_forward(sc->plan, sc->cr, sc->ci, sc->fr, sc->fi);
    return signed_peak(sc->fr, sc->fi, N);
}
/* A bin value folded to [-N/2, N/2). */
float lora__fold_bin(float v, uint32_t N) {
    return v - (float)N * floorf((v + (float)N / 2.0f) / (float)N);
}
/* Signed sub-bin dechirp: zero-padded for frame timing, or on the N-point
 * grid for the clock prior (see dechirp_coarse). */
float lora__dechirp_signed(const float *re, const float *im, size_t off,
                            uint32_t N, uint32_t os, const float *refr,
                            const float *refi, acq_scratch_t *sc, double eps,
                            size_t n_avail, double shift, bool padded) {
    return padded ? dechirp_zp(re, im, off, N, os, refr, refi, sc, eps,
                               n_avail, shift)
                  : dechirp_coarse(re, im, off, N, os, refr, refi, sc, eps,
                                   n_avail, shift);
}
