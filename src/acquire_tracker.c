/* acquire_tracker.c -- per-symbol carrier-drift tracker (D9). */

#include "acquire_internal.h"

#include <math.h>
#include <stdint.h>

/* ------------------------------------------------------------------ */
/* Per-symbol carrier-drift tracker (D9)                              */
/* ------------------------------------------------------------------ */

/* The SX1261/2 datasheet allows 16/3 bins of drift with LDRO.  1.5x that
 * gives headroom without letting a noisy false ramp wander. */
#define TRACKER_MAX_BINS 8.0f
#define TRACKER_MIN_SYMBOLS 8
#define TRACKER_RMS_MAX 0.2f

/* Fractional carrier residual, in bins, for one dechirped symbol.  The folded
 * product is in ``mr``/``mi``: a tone at bin plus residual, with a phase step
 * at the chirp wrap (chip N - bin).  Split at the wrap, accumulate adjacent
 * phase increments minus the integer-bin ramp, and fit a line to each segment.
 * The length-weighted slope is the residual.  Its absolute value may be an
 * integer bin off; only the change between symbols matters, so that cancels. */
static float symbol_frac(const float *mr, const float *mi, uint32_t N, int bin) {
    const double bin_step = 2.0 * LORA_PI * (double)bin / (double)N;
    const int wrap = (int)((N - (uint32_t)bin) % N);
    double sum_slope = 0.0, sum_w = 0.0;
    for (int s = 0; s < 2; s++) {
        int lo = (s == 0) ? 0 : wrap;
        int hi = (s == 0) ? wrap : (int)N;
        if (hi - lo < 64)
            continue;
        lo += 8;
        hi -= 8;
        const int m = hi - lo;
        if (m < 16)
            continue;
        double ph = atan2((double)mi[lo], (double)mr[lo]);
        double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        for (int k = lo; k < hi; k++) {
            if (k > lo) {
                const double cr = (double)mr[k] * mr[k - 1]
                                + (double)mi[k] * mi[k - 1];
                const double ci = (double)mi[k] * mr[k - 1]
                                - (double)mr[k] * mi[k - 1];
                double d = atan2(ci, cr) - bin_step;
                d -= 2.0 * LORA_PI * round(d / (2.0 * LORA_PI));
                ph += d;
            }
            const double x = (double)k;
            sx += x;
            sy += ph;
            sxx += x * x;
            sxy += x * ph;
        }
        const double den = (double)m * sxx - sx * sx;
        if (den == 0.0)
            continue;
        const double slope = ((double)m * sxy - sx * sy) / den;
        sum_slope += slope * (double)m;
        sum_w += (double)m;
    }
    if (sum_w == 0.0)
        return 0.0f;
    return (float)(sum_slope / sum_w * (double)N / (2.0 * LORA_PI));
}

/* Re-dechirp ``n_syms`` symbols and fill ``out`` with their fractional
 * residuals.  Runs only after the ordinary decode fails. */
size_t lora__extract_fracs(const float *re, const float *im, size_t n,
                            size_t start, size_t n_syms, uint32_t N, uint32_t os,
                            const float *refr, const float *refi, const float *wr,
                            const float *wi, lora_fft_plan *plan, float *mr,
                            float *mi, float *fr, float *fi, float *out,
                            double eps, double shift,
                            size_t base_off) {
    const size_t sps = (size_t)N * os;
    const size_t avail = (start <= n) ? (n - start) / sps : 0;
    const size_t k = n_syms < avail ? n_syms : avail;
    for (size_t i = 0; i < k; i++) {
        const int bin = lora__dechirp_fold(re, im, start + i * sps, N, os, refr, refi,
                                     wr, wi, plan, mr, mi, fr, fi, NULL, NULL,
                                     eps, shift, n, base_off);
        out[i] = symbol_frac(mr, mi, N, bin);
    }
    return k;
}

/* Integer bin correction per symbol from the fractional residual sequence.
 * The fraction is measured relative to each symbol's argmax bin, so an early
 * bin flip can push it past half a bin.  Neighbouring steps are folded to one
 * bin, and the start anchors the unwrapped ramp to the carrier residual rather
 * than to zero.  Two outlier-rejecting passes fit the ramp.  The correction
 * is the integer gap between the fitted residual and each symbol's measured
 * fraction.  A ramp that is too steep, too noisy, or drifts too far is
 * rejected.  Returns 1 on success. */
int lora__track_corrections(const float *frac, size_t n, float *ramp,
                             uint8_t *keep, float *work, int *corr) {
    if (n < TRACKER_MIN_SYMBOLS)
        return 0;
    const float anchor = frac[0] - nearbyintf(frac[0]);
    ramp[0] = anchor;
    for (size_t i = 1; i < n; i++) {
        float d = frac[i] - frac[i - 1];
        d -= floorf(d + 0.5f);
        ramp[i] = ramp[i - 1] + d;
    }
    for (size_t i = 0; i < n; i++)
        keep[i] = 1;

    double slope = 0.0, intercept = 0.0;
    for (int pass = 0; pass < 2; pass++) {
        double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        size_t cnt = 0;
        for (size_t i = 0; i < n; i++) {
            if (!keep[i])
                continue;
            const double x = (double)i, y = (double)ramp[i];
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
            cnt++;
        }
        if (cnt < TRACKER_MIN_SYMBOLS)
            return 0;
        const double den = (double)cnt * sxx - sx * sx;
        if (den == 0.0)
            return 0;
        slope = ((double)cnt * sxy - sx * sy) / den;
        intercept = (sy - slope * sx) / (double)cnt;

        size_t m = 0;
        for (size_t i = 0; i < n; i++) {
            if (keep[i])
                work[m++] = (float)((double)ramp[i]
                                    - (slope * (double)i + intercept));
        }
        const float med = lora__float_kth(work, m, m / 2);
        size_t kept = 0;
        for (size_t i = 0; i < n; i++) {
            if (!keep[i])
                continue;
            keep[i] = fabsf((float)((double)ramp[i]
                                    - (slope * (double)i + intercept)) - med)
                      < 0.25f;
            kept += keep[i];
        }
        if (kept < TRACKER_MIN_SYMBOLS)
            return 0;
    }
    if (fabs(slope) > (double)TRACKER_MAX_BINS / (double)(n - 1))
        return 0;

    double ss = 0.0;
    size_t cnt = 0;
    for (size_t i = 0; i < n; i++) {
        if (!keep[i])
            continue;
        const double r = (double)ramp[i] - (slope * (double)i + intercept);
        ss += r * r;
        cnt++;
    }
    if (cnt == 0 || sqrt(ss / (double)cnt) > (double)TRACKER_RMS_MAX)
        return 0;

    const int first = (int)llrint(intercept);
    int max_drift = 0;
    for (size_t i = 0; i < n; i++) {
        const double fitted = slope * (double)i + intercept;
        corr[i] = (int)llrint(fitted - (double)frac[i]);
        const int drift = (int)llrint(fitted) - first;
        const int ad = drift < 0 ? -drift : drift;
        if (ad > max_drift)
            max_drift = ad;
    }
    return max_drift <= (int)TRACKER_MAX_BINS;
}
