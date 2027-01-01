/* acquire_timing.c -- joint (timing, CFO) SFD frame-timing estimator (D7). */

#include "acquire_internal.h"

#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static float median_floats(float *v, int n) {
    if (n <= 0)
        return 0.0f;
    for (int i = 1; i < n; i++) {
        const float key = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > key) {
            v[j + 1] = v[j];
            j--;
        }
        v[j + 1] = key;
    }
    return (n & 1) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}
/* Up-chirp estimates within this many bins of a frame's own agree with it. */
static const float UP_AGREE_BINS = 0.5f;

/* The frame's up-chirp bin, from the largest agreeing group of chirps
 * (acquire._up_estimate).  ``pre`` holds the preamble chirps in time order,
 * ending at the one just before the sync word.  The candidates are those
 * chirps, and each sync chirp less each value an accepted byte gives it.  A
 * louder packet over the preamble scatters its chirps; the frame's own
 * chirps agree, so they form the largest group.  A tie goes to the tighter
 * group.
 *
 * The group chooses the frame, but its value is the median of its best tier
 * present: preamble chirps two or more symbols before the sync word (when at
 * least two agree), then the chirp just before it, then the sync chirps.
 * On the integer grid at SF5 and one sample per chip the sync chirps read up
 * to 0.7 bins off the preamble; the solve re-reads them on the frame's
 * fractional grid when they set the value. */
static float up_estimate(const float *pre, int n_pre, const float *sync,
                         int n_sync, uint32_t N, const sync_set_t *ss,
                         int *out_tier) {
    enum { CAND_MAX = 7 + 2 * SYNC_VALUES };
    float cv[CAND_MAX];
    int ct[CAND_MAX];
    int nc = 0;
    for (int i = 0; i < n_pre; i++) {
        cv[nc] = pre[i];
        ct[nc++] = (i == n_pre - 1) ? 1 : 0;
    }
    for (int i = 0; i < n_sync && i < 2; i++)
        for (int k = 0; k < ss->n_v[i]; k++) {
            cv[nc] = lora__fold_bin(sync[i] - (float)ss->v[i][k], N);
            ct[nc++] = 2;
        }
    float best_v[CAND_MAX];
    int best_t[CAND_MAX];
    int best_n = 0;
    float best_spread = 0.0f;
    for (int a = 0; a < nc; a++) {
        float gv[CAND_MAX];
        int gt[CAND_MAX];
        int gn = 0;
        float lo = 0.0f, hi = 0.0f;
        for (int b = 0; b < nc; b++) {
            const float d = lora__fold_bin(cv[b] - cv[a], N);
            if (fabsf(d) > UP_AGREE_BINS)
                continue;
            /* Unwrapped around the seed, so a group can straddle the fold. */
            gv[gn] = cv[a] + d;
            gt[gn] = ct[b];
            lo = gn == 0 ? gv[gn] : fminf(lo, gv[gn]);
            hi = gn == 0 ? gv[gn] : fmaxf(hi, gv[gn]);
            gn++;
        }
        const float spread = hi - lo;
        if (gn > best_n || (gn == best_n && spread < best_spread)) {
            best_n = gn;
            best_spread = spread;
            memcpy(best_v, gv, (size_t)gn * sizeof(float));
            memcpy(best_t, gt, (size_t)gn * sizeof(int));
        }
    }
    if (best_n == 0) {
        if (out_tier)
            *out_tier = 3;
        return 0.0f;
    }
    float tier[CAND_MAX];
    for (int t = 0; t <= 3; t++) {
        int n = 0;
        for (int i = 0; i < best_n; i++)
            if (t == 3 || best_t[i] == t)
                tier[n++] = best_v[i];
        if (n >= (t == 0 ? 2 : 1)) {
            if (out_tier)
                *out_tier = t;
            return lora__fold_bin(median_floats(tier, n), N);
        }
    }
    if (out_tier)
        *out_tier = 3;
    return 0.0f;
}
/* The weaker sharpness of two down-chirp windows from ``s``
 * (acquire._sfd_sharpness).  Returns -1 when the two windows do not fit. */
static float sfd_sharpness(const float *re, const float *im, size_t n,
                           long long s, uint32_t N, uint32_t os,
                           acq_scratch_t *sc, double eps) {
    const size_t sps = (size_t)N * os;
    if (s < 0 || (size_t)s + 2 * sps > n)
        return -1.0f;
    const float v1 = lora__sharp_fold(re, im, (size_t)s, N, os, sc->upr, sc->upi, sc,
                                eps, n);
    const float v2 = lora__sharp_fold(re, im, (size_t)s + sps, N, os, sc->upr,
                                sc->upi, sc, eps, n);
    return v1 < v2 ? v1 : v2;
}

/* Pick the SFD offset among the joint solve's half-symbol aliases
 * (acquire._resolve_half_symbol).  The solve reads the offset from a bin
 * difference folded to one symbol, so it is known only to half a symbol.
 * Only the true SFD puts both down-chirps whole in their windows, so the
 * sharpest of the three is kept.  A tie keeps the solve's own answer. */
static float resolve_half_symbol(const float *re, const float *im, size_t n,
                                 size_t best_s, float off, uint32_t N,
                                 uint32_t os, acq_scratch_t *sc, double eps) {
    const float half = (float)((size_t)N * os) / 2.0f;
    float best_off = off;
    float best = sfd_sharpness(re, im, n, llround((double)best_s + off), N, os,
                               sc, eps);
    const float alts[2] = {off - half, off + half};
    for (int i = 0; i < 2; i++) {
        const float v = sfd_sharpness(re, im, n,
                                      llround((double)best_s + alts[i]), N, os,
                                      sc, eps);
        if (v > best) {
            best = v;
            best_off = alts[i];
        }
    }
    return best_off;
}
/* Joint solve from a scan point ``s`` (acquire._solve_sfd_at).  One
 * down-chirp dechirp at ``s`` and the frame's up-chirp estimate give the
 * timing offset and the carrier.  ``padded`` picks the zero-padded dechirp,
 * which frame timing needs; the clock prior only needs the carrier and uses
 * the N-point grid.
 *
 * Writes the frame's up-chirp bin ``*out_u``, the down-chirp bin ``*out_d``
 * and the timing offset ``*out_off`` from ``s``, unrounded: the caller
 * applies the read pin, so a sub-sample SFD fraction is not discarded.
 * Returns 0, or 1 when the down-chirp or every up-chirp falls outside the
 * window. */
int lora__solve_sfd_at(const float *re, const float *im, size_t n, size_t s,
                        uint32_t N, uint32_t os, acq_scratch_t *sc, double eps,
                        bool padded, float *out_d, float *out_u,
                        float *out_off) {
    const size_t sps = (size_t)N * os;
    if (s + sps > n)
        return 1;
    const double t_dechirp = PROF_T0();
    const float d = lora__dechirp_signed(re, im, s, N, os, sc->upr, sc->upi, sc, eps,
                                   n, 0.0, padded);
    /* Seven preamble up-chirps before the sync word, then the two sync
     * chirps.  The estimate keeps those that agree with the frame. */
    const long long sync = (long long)s - 2 * (long long)sps;
    float us[7], sy[2];
    int nu = 0, ns = 0;
    for (int k = 7; k > 0; k--) {
        const long long a = sync - (long long)k * (long long)sps;
        if (a < 0 || (size_t)a + sps > n)
            continue;
        us[nu++] = lora__dechirp_signed(re, im, (size_t)a, N, os, sc->upr, sc->upci,
                                  sc, eps, n, 0.0, padded);
    }
    for (int k = 0; k < 2; k++) {
        const long long a = sync + (long long)k * (long long)sps;
        if (a < 0 || (size_t)a + sps > n)
            break;
        sy[ns++] = lora__dechirp_signed(re, im, (size_t)a, N, os, sc->upr, sc->upci,
                                  sc, eps, n, 0.0, padded);
    }
    int tier = 3;
    float u = nu ? up_estimate(us, nu, sy, ns, N, &sc->sync, &tier) : 0.0f;
    PROF_ACC(estimate_dechirp_s, t_dechirp);
    /* With no preamble up-chirp in the window there is no second observation,
     * and the two are what separate timing from CFO.  A median over nothing
     * would silently read as a zero offset. */
    if (nu == 0)
        return 1;

    float off = resolve_half_symbol(
        re, im, n, s, lora__fold_bin(d - u, N) * (float)sps / (2.0f * (float)N), N,
        os, sc, eps);
    /* The sync chirps' zero-padded peak is biased on the integer sample grid:
     * at the frame's fractional timing offset the frequency wrap falls inside
     * the window, by an amount that grows with the chirp's value.  At SF5 and
     * one sample per chip that is up to 0.7 bins.  When the sync chirps set
     * the frame's up-chirp bin, re-read them on the frame's fractional grid
     * and solve again. */
    if (tier >= 2 && ns == 2) {
        for (int pass = 0; pass < 2; pass++) {
            float aligned[2];
            int ok = 1;
            for (int k = 0; k < 2; k++) {
                const long long a = sync + (long long)k * (long long)sps;
                const double pos = (double)a + (double)off;
                if (a < 0 || pos < 0.0 || pos + (double)sps > (double)n) {
                    ok = 0;
                    break;
                }
                aligned[k] = lora__dechirp_signed(re, im, (size_t)a, N, os, sc->upr,
                                            sc->upci, sc, eps, n, (double)off,
                                            padded);
                aligned[k] -= off * (float)N / (float)sps;
            }
            if (!ok)
                break;
            int tier2 = 3;
            const float u2 = up_estimate(us, nu, aligned, 2, N, &sc->sync,
                                         &tier2);
            const float off2 =
                lora__fold_bin(d - u2, N) * (float)sps / (2.0f * (float)N);
            if (fabsf(u2 - u) < 1e-6f && fabsf(off2 - off) < 1e-6f) {
                u = u2;
                off = off2;
                break;
            }
            u = u2;
            off = off2;
            if (tier2 < 2)
                break;
        }
    }
    *out_off = off;
    /* The carrier follows the resolved offset: d = cfo + off*N/sps. */
    *out_d = u + 2.0f * off * (float)N / (float)sps;
    *out_u = u;
    return 0;
}

/* The window's first confirmed frame head at or after ``coarse``: sync 1's
 * first sample, good to a chip (acquire._frame_head).  The search starts a
 * symbol before ``coarse`` and reaches HEAD_REACH symbols past it, so it
 * stays inside one window (D8).  It runs only when the preamble run misses
 * the quorum.  Returns 0, or 1 when no frame head clears the score. */
static int decoder_frame_head(const float *re, const float *im, size_t n,
                              size_t coarse, uint32_t N, uint32_t os,
                              acq_scratch_t *sc, double eps, size_t *out_sync1) {
    if (!lora__frame_path_on(&sc->sync))
        return 1;
    const size_t sps = (size_t)N * os;
    const size_t lo = coarse >= sps ? coarse - sps : 0;
    size_t hi = coarse + (HEAD_REACH + 5) * sps;
    if (hi > n)
        hi = n;
    if (hi <= lo)
        return 1;
    const size_t L = (hi - lo) / os;
    const size_t k = L / N;
    if (k < 6 || L > (size_t)HEAD_SCRATCH * N)
        return 1;
    float *xr = sc->head_xr, *xi = sc->head_xi;
    uint16_t *peaks = sc->head_peaks;
    lora__fold_chips(re, im, lo, L, os, eps, n, xr, xi);
    const head_ctx_t h = {sc->plan, sc->refr, sc->refi, sc->mr,
                          sc->mi,   sc->fr,   sc->fi};
    for (size_t j = 0; j < k; j++) {
        peaks[j] = (uint16_t)lora__head_dechirp(&h, xr, xi, j * N, N, false, NULL);
        sc->head_down_peaks[j] = (uint16_t)lora__head_dechirp(
            &h, xr, xi, j * N, N, true, &sc->head_down_prom[j]);
    }
    head_t heads[16];
    const int nh = lora__scan_heads(&h, xr, xi, L, N, peaks, sc->head_down_peaks,
                              sc->head_down_prom, &sc->sync, heads, 16,
                              sc->head_work, (size_t)HEAD_WORK);
    for (int i = 0; i < nh; i++) {
        const size_t at = lo + (size_t)heads[i].sync1 * os;
        if (at >= coarse) {
            *out_sync1 = at;
            return 0;
        }
    }
    return 1;
}

/* Scan points inside the SFD share one flat sharpness plateau; FFT backend
 * and SIMD rounding move them by a few ulps.  Treat values this close as tied
 * and keep the first, the leading edge at the SFD's true start. */
static const float SFD_SHARP_TIE = 1e-5f;

/* Best scan point for the two SFD down-chirps.  Walks the eight-symbol
 * range around the measured preamble run and returns the sharpest single
 * window pair.  The scan spans beyond the range so each single window is
 * computed once. */
int lora__scan_sfd_best(const float *re, const float *im, size_t n,
                         size_t coarse, uint32_t N, uint32_t os,
                         acq_scratch_t *sc, double eps, size_t *out_s) {
    const size_t sps = (size_t)N * os;
    /* SF >= 5 gives N >= 32, so sps is divisible by 8 and step >= 4 * os. */
    const size_t step = sps / SFD_COARSE_DIV;
    /* Each scan position dechirps two symbols, so the range needs that much
     * room; the subtraction would wrap on an under-long window. */
    if (n < 2 * sps)
        return 1;
    size_t end = 0;
    size_t run_end = 0;
    if (lora__preamble_run_end(re, im, n, coarse, N, os, sc, eps,
                         &end) == 0) {
        run_end = coarse + end * sps;
    } else if (decoder_frame_head(re, im, n, coarse, N, os, sc, eps, &run_end) != 0) {
        /* The run missed the quorum and no frame head ends it. */
        return 1;
    }
    const size_t lo = run_end >= 2 * sps ? run_end - 2 * sps : 0;
    const size_t hi = (run_end + 6 * sps < n - 2 * sps) ? run_end + 6 * sps
                                                        : n - 2 * sps;
    if (lo >= hi)
        return 1;
    size_t best_s = lo;
    float best = -1.0f;
    const double t_coarse = PROF_T0();
    /* A scan point's two down-chirp windows are the single-window values at
     * s and s + sps.  The step is an eighth of a symbol, so the second window
     * is the next point eight steps later.  Compute each window once.
     *
     * The sharpness scan reads the input directly (eps = 0): its step is far
     * wider than the few-sample shift a +-30 ppm offset produces over a
     * window, and the joint solve below refines on the true offset. */
    /* The range spans at most eight symbols, so 64 points.  The clamp
     * keeps the stack array safe in a release build. */
    size_t n_pos = lora__div_ceil(hi - lo, step);
    assert(n_pos <= 8 * SFD_COARSE_DIV);
    if (n_pos > 8 * SFD_COARSE_DIV)
        n_pos = 8 * SFD_COARSE_DIV;
    float sharp[9 * SFD_COARSE_DIV];
    for (size_t i = 0; i < n_pos + SFD_COARSE_DIV; i++) {
        const size_t s = lo + i * step;
        sharp[i] = (s + sps <= n)
                       ? lora__sharp_fold(re, im, s, N, os, sc->upr, sc->upi,
                                    sc, 0.0, n)
                       : -1.0f;
    }
    for (size_t i = 0; i < n_pos; i++) {
        const float a = sharp[i];
        const float b = sharp[i + SFD_COARSE_DIV];
        const float v = a < b ? a : b;
        if (best < 0.0f || v > best * (1.0f + SFD_SHARP_TIE)) {
            best = v;
            best_s = lo + i * step;
        }
    }
    PROF_ACC(estimate_coarse_s, t_coarse);
    *out_s = best_s;
    return 0;
}

/* Locate the two SFD down-chirps: (sfd_sample, d, u).  A fixed
 * SFD_COARSE_DIV-candidate sharpness scan (independent of N and payload)
 * localizes the down-chirps; the residual sub-symbol offset aliases the
 * dechirped bin with opposite sign for the up-chirp preamble
 * (u = cfo - off*N/sps) and the down-chirp SFD (d = cfo + off*N/sps), so one
 * dechirp of each solves both (acquire._locate_sfd_joint).
 *
 * The scan spans eight symbols around the end of the measured preamble run:
 * two before it to six after.  The SFD sits two symbols past the run.
 * ``*out_pl`` is the preamble length, counted back from the SFD.
 *
 * Returns 0 on success, 1 when no run is found or the window is too short to
 * hold the scan range.  The caller supplies the window, so an empty range is
 * reachable from the public decoder entry point and must fail rather than
 * dechirp an unscored position past the buffer end. */
static int locate_sfd_joint(const float *re, const float *im, size_t n,
                            size_t coarse, uint32_t N, uint32_t os,
                            acq_scratch_t *sc, double *out_sfd, float *out_d,
                            float *out_u, int *out_pl, double eps,
                            const double *known_sfd) {
    double sfd = 0.0;
    float d_res = 0.0f, u = 0.0f;
    int have = 0;
    /* The clock prior already solved the SFD on the unmodified timebase.
     * Its answer, mapped into this timebase, is the re-centring point the
     * scan path reaches after its own first solve. */
    if (known_sfd) {
        const long long first = llround(*known_sfd);
        if (first >= 0) {
            float d2 = 0.0f, u2 = 0.0f, off2 = 0.0f;
            if (lora__solve_sfd_at(re, im, n, (size_t)first, N, os, sc, eps,
                                   true, &d2, &u2, &off2)
                == 0) {
                sfd = (double)first + (double)off2;
                d_res = d2;
                u = u2;
                have = 1;
            }
        }
    }
    if (!have) {
        size_t best_s = 0;
        if (lora__scan_sfd_best(re, im, n, coarse, N, os, sc, eps, &best_s)
            != 0)
            return 1;
        float off = 0.0f;
        if (lora__solve_sfd_at(re, im, n, best_s, N, os, sc, eps, true,
                               &d_res, &u, &off)
            != 0)
            return 1;
        sfd = (double)best_s + (double)off;
        /* Solve again from the first answer.  The solve is exact only for a
         * window that holds whole symbols.  The scan's pick can sit up to half
         * a symbol from the SFD.  There the dechirp peaks are biased, by most
         * of a chip at one sample per chip.  The first answer is close enough
         * that the second solve's windows hold whole symbols. */
        const long long first = llround(sfd);
        if (first >= 0) {
            float d2 = 0.0f, u2 = 0.0f, off2 = 0.0f;
            if (lora__solve_sfd_at(re, im, n, (size_t)first, N, os, sc, eps,
                                   true, &d2, &u2, &off2)
                == 0) {
                sfd = (double)first + (double)off2;
                d_res = d2;
                u = u2;
            }
        }
    }
    const long long sfd_round = llround(sfd);
    if (sfd_round < 0)
        return 1;
    const int pl = lora__count_preamble(re, im, n, (size_t)sfd_round, N, os, sc, eps);
    if (pl < 1)
        return 1;
    *out_sfd = sfd;
    *out_d = d_res;
    *out_u = u;
    *out_pl = pl;
    return 0;
}

/* Constant-cost joint (timing, CFO) frame timing (D7):
 * (preamble_start, data_start, data_frac, cfo_frac).  ``cfo_frac`` is signed
 * in [-N/2, N/2) -- the caller's de-rotation frequency.  The data start is the
 * unrounded SFD plus the SFD overhead minus the read pin.  The pin is one chip
 * of SX1262 offset plus the os-sample fold phase centre, (os-1)/(2*os) chips.
 * The data start is split into a whole sample and a fraction in [-0.5, 0.5].
 * The symbol reads carry the fraction: at one sample per chip, dropping it
 * costs up to half a chip.
 * Returns 0 on success, 1 if the frame geometry is impossible. */
int lora__estimate_frame_start(const float *re, const float *im, size_t n,
                                size_t coarse, uint32_t N, uint32_t os,
                                double sfd_overhead, acq_scratch_t *sc,
                                int *out_preamble_len, size_t *out_preamble,
                                size_t *out_data, double *out_data_frac,
                                float *out_cfo_frac, double eps,
                                const double *known_sfd) {
    const size_t sps = (size_t)N * os;
    const double t_est = PROF_T0();
    double sfd = 0.0;
    float d = 0.0f, u = 0.0f;
    int preamble_len = 0;
    /* Every exit accumulates the phase timer: the miss path is the expensive
     * one to characterize, so leaving it out of the profile hides it. */
    if (locate_sfd_joint(re, im, n, coarse, N, os, sc, &sfd, &d, &u,
                         &preamble_len, eps, known_sfd) != 0) {
        PROF_ACC(estimate_s, t_est);
        return 1;
    }
    const long long sfd_round = llround(sfd);
    if (sfd_round < (long long)(preamble_len + 2) * (long long)sps) {
        PROF_ACC(estimate_s, t_est);
        return 1;
    }
    const double pin_chips = 1.0 + (double)(os - 1) / (2.0 * (double)os);
    const long long preamble_ll =
        sfd_round - (long long)(preamble_len + 2) * (long long)sps;
    const double data_exact =
        sfd + sfd_overhead * (double)sps - pin_chips * (double)os;
    const long long data_ll = llround(data_exact);
    if (preamble_ll < 0 || data_ll < 0) {
        PROF_ACC(estimate_s, t_est);
        return 1;
    }
    const size_t preamble = (size_t)preamble_ll;
    const size_t data = (size_t)data_ll;
    if (preamble + 8 * sps > n) {
        PROF_ACC(estimate_s, t_est);
        return 1;
    }
    const float cfo = lora__fold_bin(0.5f * (d + u), N);
    PROF_ACC(estimate_s, t_est);
    *out_preamble_len = preamble_len;
    *out_preamble = preamble;
    *out_data = data;
    *out_data_frac = data_exact - (double)data_ll;
    *out_cfo_frac = cfo;
    return 0;
}

/* Fold one raw symbol to chip rate, dechirp at chip rate, and return the
 * peak-to-mean magnitude (acquire._header_sharpness).  The fold must come
 * before the product: a full-rate product phase-spreads high symbol values
 * across a chip, which lets noise win the alias score at low SNR. */
static float folded_symbol_sharpness(const float *re, const float *im,
                                     size_t off, uint32_t N, uint32_t os,
                                     acq_scratch_t *sc) {
    const float inv_os = 1.0f / (float)os;
    for (uint32_t n = 0; n < N; n++) {
        float sr = 0.0f, si = 0.0f;
        const float *xp = re + off + (size_t)n * os;
        const float *yp = im + off + (size_t)n * os;
        for (uint32_t j = 0; j < os; j++) {
            sr += xp[j];
            si += yp[j];
        }
        sr *= inv_os;
        si *= inv_os;
        sc->cr[n] = sr * sc->refr[n] + si * sc->refi[n];
        sc->ci[n] = si * sc->refr[n] - sr * sc->refi[n];
    }
    lora_fft_forward(sc->plan, sc->cr, sc->ci, sc->fr, sc->fi);
    float mx = 0.0f, sum = 0.0f;
    for (uint32_t n = 0; n < N; n++) {
        const float mag = sqrtf(sc->fr[n] * sc->fr[n] + sc->fi[n] * sc->fi[n]);
        if (mag > mx)
            mx = mag;
        sum += mag;
    }
    return mx / (sum / (float)N + 1e-30f);
}

/* Mean dechirp sharpness of the eight-symbol header block
 * (acquire._header_sharpness).  The header symbols are up-chirps: at the
 * true frame timing each dechirps to one clean tone, half a symbol off it
 * holds two tone pieces.  Eight symbols average past interference that can
 * tie the SFD's two down-chirps.  Measured with no clock stretch and no
 * CRC. */
static float header_sharpness(const float *re, const float *im, size_t n,
                              size_t data, uint32_t N, uint32_t os,
                              acq_scratch_t *sc) {
    const size_t sps = (size_t)N * os;
    float sum = 0.0f;
    int count = 0;
    for (int k = 0; k < 8; k++) {
        const size_t a = data + (size_t)k * sps;
        if (a > n || n - a < sps)
            break;
        sum += folded_symbol_sharpness(re, im, a, N, os, sc);
        count++;
    }
    return count ? sum / (float)count : -1.0f;
}

/* The half-symbol alias whose header block is sharpest (acquire._best_alias).
 * Returns a move in samples: 0 or +/- half a symbol. */
long long lora__best_alias(const float *re, const float *im, size_t n,
                            size_t data, uint32_t N, uint32_t os,
                            acq_scratch_t *sc) {
    const long long half = (long long)((size_t)N * os / 2);
    const int signs[3] = {0, 1, -1};
    long long best_move = 0;
    float best = -1.0f;
    for (int i = 0; i < 3; i++) {
        const long long d = (long long)data + (long long)signs[i] * half;
        if (d < 0)
            continue;
        const float v = header_sharpness(re, im, n, (size_t)d, N, os, sc);
        if (v > best) {
            best = v;
            best_move = (long long)signs[i] * half;
        }
    }
    return best_move;
}
