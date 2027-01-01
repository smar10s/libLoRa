/* acquire.c -- LoRa CSS acquisition: public detector and decoder entry
 * points, window preparation, carrier-predicted clock (D8), and the
 * 64-bit streaming detector interface.
 *
 * The stages live in acquire_frontend.c, acquire_dechirp.c,
 * acquire_preamble.c, acquire_frame_head.c, acquire_timing.c,
 * acquire_tracker.c, acquire_decode.c, acquire_profile.c, and
 * acquire_stream.c behind acquire_internal.h.
 *
 * Search basis (D7): the decode path tests no residual carrier offset, and the
 * data start is pinned by a constant, not searched.
 * The failure path is bounded by the detector's candidate cap and at most two
 * decode attempts per candidate, so a false lock cannot starve a passive
 * receiver's buffer.
 */

#include "liblora/acquire.h"
#include "acquire_internal.h"

#include "liblora/fft.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* Public detector / decoder split (D6)                               */
/* ------------------------------------------------------------------ */

/* A prediction this close to zero is treated as exactly zero (acquire.py).
 * The zero point reads samples directly instead of interpolating.  The bound
 * is a tenth of the narrowest decode plateau, so it costs no margin. */
static const double CLOCK_SNAP = 5e-8;

#ifdef LIBLORA_PROFILE
static double g_last_prior = 0.0;
static double g_forced_prior = 0.0;
static int g_force_prior = 0;
#endif

/* Upper bound on batch detections for a decimated signal: the per-span cap
 * over every longest-packet span.  Returns 0 and fills ``*out``, or -1 on
 * overflow. */
static int batch_detection_cap(size_t n_dec, size_t max_syms, size_t sps,
                               int *out) {
    size_t span = 0;
    if (!lora__size_mul(max_syms, sps, &span) || span == 0)
        return -1;
    const size_t n_spans = n_dec ? lora__div_ceil(n_dec, span) : 1;
    if (n_spans > (size_t)INT_MAX / MAX_PREAMBLE_CAND)
        return -1;
    *out = (int)(n_spans * MAX_PREAMBLE_CAND);
    return 0;
}

int lora_detect(const float *re, const float *im, size_t n_samples,
                const lora_params_t *params, uint32_t fs, lora_detection_t *out,
                size_t max_detections) {
    if (!re || !im || !params || !out || lora_params_valid(params) != 0
        || !lora__sync_set_valid(params))
        return LORA_ERR_INVAL;
    if (lora__snap_rate(&fs, params->bw_hz) != 0)
        return LORA_ERR_INVAL;

    const int decim = lora__decimation_factor(fs, params->bw_hz);
    const uint32_t N = 1u << params->sf;
    const uint32_t os = (fs / (uint32_t)decim) / params->bw_hz;
    size_t sps = 0;
    if (os == 0 || !lora__size_mul(N, os, &sps) || sps == 0)
        return LORA_ERR_INVAL;
    /* Window length is a fixed SF bound, not the measured packet length. */
    const size_t max_syms = lora_total_symbol_count(
        params->sf, 4, LORA_PAYLOAD_MAX, true, true) + 16;
    size_t span = 0, tail_syms = 0, tail_span = 0;
    if (!lora__size_mul(max_syms, sps, &span) || span == 0
        || !lora__size_add(max_syms, 32, &tail_syms)
        || !lora__size_mul(tail_syms, sps, &tail_span))
        return LORA_ERR_INVAL;

    const float *sr = NULL, *si = NULL;
    float *dre = NULL, *dim = NULL;
    const size_t n = lora__front_end(re, im, n_samples, fs, params->bw_hz, decim,
                               false, &sr, &si, &dre, &dim);
    if (n == 0 && n_samples > 0)
        return LORA_ERR_NOMEM;
    fs /= (uint32_t)decim;

    const size_t n_slots = n / sps;
    /* Runs are spaced at least PREAMBLE_SLOTS apart and kept heads are more
     * than four symbols apart.  Both lists are collected uncapped so the
     * per-span cap sees every candidate before it drops any. */
    size_t run_cap = 0, head_cap = 0, pre_cap = 0;
    if (!lora__size_add(n_slots / PREAMBLE_SLOTS, 2, &run_cap)
        || !lora__size_add(n_slots / 4, 2, &head_cap)
        || run_cap > (size_t)INT_MAX / 2 || head_cap > (size_t)INT_MAX / 2
        || !lora__size_add(run_cap, head_cap, &pre_cap)
        || !lora__size_add(pre_cap, 2, &pre_cap)) {
        free(dre);
        free(dim);
        return LORA_ERR_INVAL; /* longer than the candidate count can hold */
    }
    size_t pre_bytes = 0, peak_bytes = 0;
    const size_t n_peak_slots = n_slots ? n_slots : 1;
    if (!lora__size_mul(pre_cap, sizeof(preamble_t), &pre_bytes)
        || !lora__size_mul(n_peak_slots, sizeof(uint16_t), &peak_bytes)) {
        free(dre);
        free(dim);
        return LORA_ERR_INVAL;
    }

    lora_fft_plan *plan = lora_fft_plan_create(N);
    preamble_t *pre = malloc(pre_bytes);
    uint16_t *peaks = malloc(peak_bytes);
    int n_pre = -1;
#ifdef LIBLORA_PROFILE
    const double t_scan = PROF_T0();
#endif
    if (plan && pre && peaks)
        n_pre = lora__find_preamble_coarse(sr, si, n, N, os, plan, pre,
                                     (int)run_cap, peaks);
    /* A confirmed frame head gives a candidate a symbol before its sync
     * word, unless it belongs to a preamble run (lora__head_in_run).  It reuses the slot peaks, before the
     * level floor. */
    sync_set_t ss;
    lora__sync_set_build(params, &ss);
    size_t L = 0;
    if (n_pre >= 0 && lora__frame_path_on(&ss) && n_slots >= 6
        && lora__size_mul(n_slots, N, &L) && L > 0) {
        size_t buf_bytes = 0, head_bytes = 0, slot_bytes = 0, prom_bytes = 0;
        const bool fits =
            lora__size_mul(L, sizeof(float), &buf_bytes)
            && lora__size_mul(head_cap, sizeof(head_t), &head_bytes)
            && lora__size_mul(n_slots, sizeof(uint16_t), &slot_bytes)
            && lora__size_mul(n_slots, sizeof(float), &prom_bytes);
        float *xr = fits ? malloc(buf_bytes) : NULL;
        float *xi = fits ? malloc(buf_bytes) : NULL;
        float *up_r = malloc(N * sizeof(float));
        float *up_i = malloc(N * sizeof(float));
        float *mr = lora_fft_alloc(N), *mi = lora_fft_alloc(N);
        float *fr = lora_fft_alloc(N), *fi = lora_fft_alloc(N);
        head_t *heads = fits ? malloc(head_bytes) : NULL;
        uint16_t *down_peaks = fits ? malloc(slot_bytes) : NULL;
        float *down_prom = fits ? malloc(prom_bytes) : NULL;
        int nh = -1;
        if (xr && xi && up_r && up_i && mr && mi && fr && fi && heads
            && down_peaks && down_prom) {
            lora__make_upchirp(N, 1, 0, N, up_r, up_i);
            lora__fold_chips(sr, si, 0, L, os, 0.0, n, xr, xi);
            const head_ctx_t h = {plan, up_r, up_i, mr, mi, fr, fi};
            for (size_t j = 0; j < n_slots; j++)
                down_peaks[j] = (uint16_t)lora__head_dechirp(
                    &h, xr, xi, j * N, N, true, &down_prom[j]);
            nh = lora__scan_heads(&h, xr, xi, L, N, peaks, down_peaks, down_prom,
                            &ss, heads, (int)head_cap, NULL, 0);
        }
        const int n_runs = n_pre;
        for (int i = 0; i < nh; i++) {
            const size_t sync1 = (size_t)heads[i].sync1 * os;
            bool same = false;
            for (int r = 0; r < n_runs && !same; r++)
                same = lora__head_in_run(sync1, pre[r].run_end, sps);
            if (same)
                continue;
            if ((size_t)n_pre >= pre_cap)
                break;
            pre[n_pre].offset = sync1 >= sps ? sync1 - sps : 0;
            pre[n_pre].cfo = heads[i].bin;
            pre[n_pre].run_end = sync1;
            n_pre++;
        }
        if (nh < 0)
            n_pre = -1;
        free(xr); free(xi); free(up_r); free(up_i);
        lora_fft_free(mr); lora_fft_free(mi); lora_fft_free(fr);
        lora_fft_free(fi);
        free(heads);
        free(down_peaks);
        free(down_prom);
    }
    if (n_pre > 1)
        qsort(pre, (size_t)n_pre, sizeof(preamble_t), lora__preamble_cmp);
    /* Candidates are capped per longest-packet span, in time order, so noise
     * in one span cannot starve a later packet. */
    if (n_pre > 0) {
        int kept = 0;
        size_t cur_span = SIZE_MAX;
        int in_span = 0;
        for (int i = 0; i < n_pre; i++) {
            const size_t sp = pre[i].offset / span;
            if (sp != cur_span) {
                cur_span = sp;
                in_span = 0;
            }
            if (in_span >= MAX_PREAMBLE_CAND)
                continue;
            pre[kept++] = pre[i];
            in_span++;
        }
        n_pre = kept;
    }
    free(peaks);
#ifdef LIBLORA_PROFILE
    PROF_ACC(detect_scan_s, t_scan);
    lora__prof.n_detect_calls++;
#endif

    size_t margin = 0;
    if (!lora__size_mul(8, sps, &margin)) {
        lora_fft_plan_destroy(plan);
        free(pre);
        free(dre);
        free(dim);
        return LORA_ERR_INVAL;
    }
    int rc = LORA_ERR_NOMEM;
    if (n_pre >= 0) {
        rc = 0;
        for (int i = 0; i < n_pre && (size_t)rc < max_detections; i++) {
            const size_t start =
                (pre[i].offset >= margin) ? pre[i].offset - margin : 0;
            size_t end = 0;
            if (!lora__size_add(pre[i].offset, tail_span, &end) || end > n)
                end = n;
            out[rc].window_start = (uint64_t)start * (uint64_t)decim;
            out[rc].window_end = (uint64_t)end * (uint64_t)decim;
            /* Ceiling division in the decimated domain can push window_end
             * past n_samples by up to (decim-1); clamp to honour the
             * documented contract (coordinates in the input sample domain). */
            if (out[rc].window_end > n_samples)
                out[rc].window_end = n_samples;
            out[rc].coarse = (uint64_t)pre[i].offset * (uint64_t)decim;
            out[rc].cfo_bin = pre[i].cfo;
            out[rc].band_limited = false; /* the caller's raw samples */
            rc++;
        }
    }
    lora_fft_plan_destroy(plan);
    free(pre);
    free(dre);
    free(dim);
    return rc;
}

/* Carrier-predicted clock ratio for one decimated window.  Bounded to the
 * window; returns zero when the estimator cannot place a frame.
 *
 * The prior needs only the carrier, so one joint solve at the scan point is
 * enough.  The decode attempt re-acquires the frame on the corrected timebase
 * with the full estimate and the header alias check.  The prior's timing error
 * cancels in the carrier sum. */
static double window_prior(const float *re, const float *im, size_t n,
                           size_t coarse, uint32_t N, uint32_t os,
                           uint32_t bw_hz, uint32_t rf_hz,
                           acq_scratch_t *sc, double *out_sfd0,
                           double *out_sfd_eps, bool *out_have_sfd) {
    const double t_est = PROF_T0();
    *out_have_sfd = false;
    size_t best_s = 0;
    if (lora__scan_sfd_best(re, im, n, coarse, N, os, sc, 0.0, &best_s) != 0) {
        PROF_ACC(estimate_s, t_est);
        return 0.0;
    }
    float d = 0.0f, u = 0.0f, off = 0.0f;
    if (lora__solve_sfd_at(re, im, n, best_s, N, os, sc, 0.0, false, &d, &u, &off)
        != 0) {
        PROF_ACC(estimate_s, t_est);
        return 0.0;
    }
    const float cfo =
        lora__fold_bin(u + off * (float)N / (float)((size_t)N * os), N);
    const double eps = -(double)cfo * (double)bw_hz / (double)N
                       / (double)rf_hz;
    const double snapped = fabs(eps) < CLOCK_SNAP ? 0.0 : eps;
    const double sfd = (double)best_s + (double)off;
    *out_sfd0 = sfd;
    *out_sfd_eps = sfd / (1.0 + snapped);
    *out_have_sfd = true;
    PROF_ACC(estimate_s, t_est);
    return snapped;
}

/* Shared body for the shipped split decoder and the profile fused arm.
 *
 * ``measure_prior`` selects the D8 path: predict the clock ratio from the
 * window, decode with it fused into the reads, then retry at zero clock on
 * failure.  At most two decodes; no ladder and no vote.  Otherwise
 * ``fused_eps`` is fused into a single decode (measurement arm only). */
/* One detection window, ready to decode: the front end's output, its rate
 * and geometry, and the scratch.  window_open() validates the detection and
 * prepares it; window_close() releases it. */
typedef struct {
    const float *sr, *si; /* decoded-rate samples (may alias the input) */
    float *dr, *di;       /* front-end buffers to free, or NULL */
    size_t n;             /* decoded-rate sample count */
    size_t ws;            /* window start in input samples */
    size_t coarse;        /* coarse point, decoded-rate, window-relative */
    int decim;            /* input samples per decoded sample */
    uint32_t dfs, N, os;
    acq_scratch_t sc;
} window_t;

static int window_open(const float *re, const float *im, size_t n_samples,
                       const lora_detection_t *det, const lora_params_t *params,
                       uint32_t fs, uint32_t rf_hz, window_t *w) {
    memset(w, 0, sizeof(*w));
    if (!re || !im || !det || !params || lora_params_valid(params) != 0)
        return LORA_ERR_INVAL;
    if (rf_hz == 0 || !lora__sync_set_valid(params))
        return LORA_ERR_INVAL;
    if (lora__snap_rate(&fs, params->bw_hz) != 0)
        return LORA_ERR_INVAL;
    if (det->window_end <= det->window_start || det->window_end > n_samples)
        return LORA_ERR_INVAL;
    /* The coarse offset must sit inside the window, not merely at or after its
     * start: the estimator reads forward from it. */
    if (det->coarse < det->window_start || det->coarse >= det->window_end)
        return LORA_ERR_INVAL;

    /* The checks above bound every coordinate by n_samples. */
    w->ws = (size_t)det->window_start;
    w->decim = lora__decimation_factor(fs, params->bw_hz);
    const size_t wlen = (size_t)det->window_end - w->ws;
    w->n = lora__front_end(re + w->ws, im + w->ws, wlen, fs, params->bw_hz, w->decim,
                     det->band_limited, &w->sr, &w->si, &w->dr, &w->di);
    if (w->n == 0)
        return LORA_ERR_NOMEM;
    w->dfs = fs / (uint32_t)w->decim;
    w->N = 1u << params->sf;
    w->os = w->dfs / params->bw_hz;
    w->coarse = ((size_t)det->coarse - w->ws) / (size_t)w->decim;
    if (lora__acq_scratch_init(&w->sc, w->N, w->os) != 0) {
        free(w->dr);
        free(w->di);
        return LORA_ERR_NOMEM;
    }
    lora__sync_set_build(params, &w->sc.sync);
    return LORA_OK;
}

static void window_close(window_t *w) {
    lora__acq_scratch_free(&w->sc);
    free(w->dr);
    free(w->di);
}

/* Map the frame positions from the decoded window to the input, then measure
 * the mean input sample power over the frame. */
static void map_frame_to_input(const window_t *w, const float *re,
                               const float *im, size_t n_samples,
                               lora_decode_result_t *out) {
    out->data_start = w->ws + out->data_start * (size_t)w->decim;
    out->end = w->ws + out->end * (size_t)w->decim;
    const size_t lo = out->data_start < n_samples ? out->data_start : n_samples;
    const size_t hi = out->end < n_samples ? out->end : n_samples;
    double p = 0.0;
    for (size_t i = lo; i < hi; i++)
        p += (double)re[i] * (double)re[i] + (double)im[i] * (double)im[i];
    out->rssi_db = (hi > lo)
        ? (float)(10.0 * log10(p / (double)(hi - lo) + 1e-30))
        : (float)(10.0 * log10(1e-30));
}

static int decode_window_impl(const float *re, const float *im, size_t n_samples,
                              const lora_detection_t *det,
                              const lora_params_t *params, uint32_t fs,
                              uint32_t rf_hz, double fused_eps,
                              int measure_prior, lora_decode_result_t *out) {
    if (!out)
        return LORA_ERR_INVAL;
    window_t w;
    const int orc = window_open(re, im, n_samples, det, params, fs, rf_hz, &w);
    if (orc != LORA_OK)
        return orc;

    int rc = LORA_NO_DECODE;
    double sfd0 = 0.0, sfd_eps = 0.0;
    bool have_sfd = false;
    if (measure_prior) {
        double eps = 0.0;
#ifdef LIBLORA_PROFILE
        if (g_force_prior)
            eps = g_forced_prior;
        else
#endif
            eps = window_prior(w.sr, w.si, w.n, w.coarse, w.N, w.os,
                               params->bw_hz, rf_hz, &w.sc, &sfd0, &sfd_eps,
                               &have_sfd);
#ifdef LIBLORA_PROFILE
        g_last_prior = eps;
#endif
        if (eps != 0.0) {
            /* Fuse the ratio into the dechirp reads instead of writing a
             * second full window.  At SF12/BW500 the separate copy pushed the
             * streaming receiver over the Pluto's memory and the kernel killed
             * it.  D8 accepts a consistent fused read (performance.md, A/B). */
            rc = lora__decode_one_candidate(w.sr, w.si, w.n, w.coarse, w.N, w.os,
                                      params, w.dfs, &w.sc, out, eps, false,
                                      have_sfd ? &sfd_eps : NULL);
        }
    }
    if (rc != 0) {
        /* The tracker runs on the zero-clock attempt only.  The
         * predicted-clock attempt above and the profile fused arm stay
         * untracked. */
        rc = lora__decode_one_candidate(w.sr, w.si, w.n, w.coarse, w.N, w.os, params,
                                  w.dfs, &w.sc, out,
                                  measure_prior ? 0.0 : fused_eps,
                                  measure_prior != 0,
                                  have_sfd ? &sfd0 : NULL);
    }
    if (rc == 0)
        map_frame_to_input(&w, re, im, n_samples, out);
    window_close(&w);
    return rc;
}

int lora_decode_window(const float *re, const float *im, size_t n_samples,
                       const lora_detection_t *det, const lora_params_t *params,
                       uint32_t fs, uint32_t rf_hz, lora_decode_result_t *out) {
    return decode_window_impl(re, im, n_samples, det, params, fs, rf_hz, 0.0,
                              1, out);
}

#ifdef LIBLORA_PROFILE
int lora_profile_decode_window_fused(const float *re, const float *im,
                                     size_t n_samples,
                                     const lora_detection_t *det,
                                     const lora_params_t *params, uint32_t fs,
                                     uint32_t rf_hz, double eps,
                                     lora_decode_result_t *out) {
    return decode_window_impl(re, im, n_samples, det, params, fs, rf_hz, eps,
                              0, out);
}
#endif

/* Profile hooks for the clock A/B.  ``last_prior`` reports the ratio the split
 * decoder used; ``force_prior`` replaces the measured ratio (measurement
 * only). */
#ifdef LIBLORA_PROFILE
void lora_profile_force_prior(int on, double eps) {
    g_force_prior = on;
    g_forced_prior = eps;
}
double lora_profile_last_prior(void) { return g_last_prior; }

/* Measurement A/B: the prior for one detection window, estimated the same way
 * as the split decoder.  Bounded to the window. */
int lora_profile_window_prior(const float *re, const float *im,
                              size_t n_samples, const lora_detection_t *det,
                              const lora_params_t *params, uint32_t fs,
                              uint32_t rf_hz, double *out_eps) {
    if (!out_eps)
        return LORA_ERR_INVAL;
    window_t w;
    const int orc = window_open(re, im, n_samples, det, params, fs, rf_hz, &w);
    if (orc != LORA_OK)
        return orc;
    double sfd0 = 0.0, sfd_eps = 0.0;
    bool have_sfd = false;
    *out_eps = window_prior(w.sr, w.si, w.n, w.coarse, w.N, w.os,
                            params->bw_hz, rf_hz, &w.sc, &sfd0, &sfd_eps,
                            &have_sfd);
    window_close(&w);
    return LORA_OK;
}
#endif

int lora_decode_iq(const float *re, const float *im, size_t n_samples,
                   const lora_params_t *params, uint32_t fs, uint32_t rf_hz,
                   lora_decode_result_t *out, size_t max_out) {
    if (!re || !im || !params || !out || lora_params_valid(params) != 0)
        return LORA_ERR_INVAL;
    if (rf_hz == 0 || !lora__sync_set_valid(params))
        return LORA_ERR_INVAL;
    if (lora__snap_rate(&fs, params->bw_hz) != 0)
        return LORA_ERR_INVAL;
    if (max_out == 0)
        return 0;

    /* D8: detect on unmodified samples, then decode every candidate with at
     * most two attempts.  Candidates are capped per longest-packet span, so
     * a false-lock burst cannot starve a later packet.  A decode whose end
     * lies within one symbol of a kept packet is the same packet found
     * twice; the first is kept.  Results are written in time order. */
    const int decim = lora__decimation_factor(fs, params->bw_hz);
    const uint32_t N = 1u << params->sf;
    const uint32_t os = (fs / (uint32_t)decim) / params->bw_hz;
    size_t sps = 0, sps_in = 0;
    if (os == 0 || !lora__size_mul(N, os, &sps) || sps == 0
        || !lora__size_mul(N, (size_t)(fs / params->bw_hz), &sps_in)
        || sps_in == 0)
        return LORA_ERR_INVAL;
    const size_t max_syms =
        lora_total_symbol_count(params->sf, 4, LORA_PAYLOAD_MAX, true, true)
        + 16;
    const size_t n_dec = decim > 1
        ? lora__div_ceil(n_samples, (size_t)decim) : n_samples;
    int cap = 0;
    if (batch_detection_cap(n_dec, max_syms, sps, &cap) != 0)
        return LORA_ERR_INVAL;
    size_t det_bytes = 0;
    if (!lora__size_mul((size_t)cap, sizeof(lora_detection_t), &det_bytes))
        return LORA_ERR_INVAL;
    lora_detection_t *dets = malloc(det_bytes);
    if (!dets)
        return LORA_ERR_NOMEM;
    const int nd = lora_detect(re, im, n_samples, params, fs, dets,
                               (size_t)cap);
    if (nd < 0) {
        free(dets);
        return nd;
    }
    size_t count = 0;
    for (int i = 0; i < nd && count < max_out; i++) {
        lora_decode_result_t r;
        const int rc = lora_decode_window(re, im, n_samples, &dets[i], params,
                                          fs, rf_hz, &r);
        if (rc < 0) {
            free(dets);
            return rc;
        }
        if (rc != LORA_OK)
            continue;
        bool dup = false;
        for (size_t k = 0; k < count && !dup; k++) {
            const size_t a = out[k].end, b = r.end;
            dup = (a > b ? a - b : b - a) <= sps_in;
        }
        if (!dup)
            out[count++] = r;
    }
    free(dets);
    return (int)count;
}
