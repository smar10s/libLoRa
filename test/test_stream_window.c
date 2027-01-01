/* test_stream_window.c -- streaming window bounds, views, history, and ring.
 *
 * The detector round-trips and calibration tests live in test_stream.c. */

#include "liblora/acquire.h"
#include "test_stream_util.h"
#include "test_util.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Every emitted window must fit lora_stream_detect_max_window().
 *
 * The other tests in this file size their window buffers from the whole
 * stream length, which is always far larger than one window, so they cannot
 * catch an under-allocation.  This test allocates exactly the advertised
 * bound and brackets it with guard canaries, so an overrun fails here even
 * without a sanitizer.
 *
 * Regression: the streaming receivers derived this bound themselves from
 * sf/bw/cr, using a stale post-margin, and overran the buffers by 2.6 MB at
 * SF12/BW500/CR4.  The decode failure that caused looked like a detector
 * fault, which sent the investigation in the wrong direction. */
static void test_stream_window_fits_max(void) {
    TEST_BEGIN("emitted window fits lora_stream_detect_max_window");

    /* CR4 is the case the stale derivation got wrong; include CR1 to show
     * the bound is not merely generous.  SF7 keeps the test quick, SF9
     * exercises a decimated path (BW250 -> os 2). */
    const struct { uint8_t sf; uint32_t bw; uint8_t cr; } cases[] = {
        {7, 125000, 4}, {7, 500000, 4}, {9, 250000, 4}, {7, 125000, 1},
    };
    const uint32_t fs = 2500000;
    const float CANARY = -98765.0f;
    bool ok = true;

    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]) && ok; c++) {
        const uint8_t sf = cases[c].sf;
        const uint32_t bw = cases[c].bw;
        const uint8_t cr = cases[c].cr;
        const lora_params_t p = lora_params(sf, bw, cr);

        lora_stream_detect_t *sd = lora_stream_detect_new(&p, fs, 0);
        if (!sd) {
            TEST_FAIL("sf%u bw%u cr%u: sd_new", sf, bw, cr);
            ok = false;
            break;
        }

        const size_t max_win = lora_stream_detect_max_window(sd);
        if (max_win == 0) {
            TEST_FAIL("sf%u bw%u cr%u: max_window=0", sf, bw, cr);
            lora_stream_detect_free(sd);
            ok = false;
            break;
        }

        /* Exact allocation plus one trailing canary cell. */
        float *wre = malloc((max_win + 1) * sizeof(float));
        float *wim = malloc((max_win + 1) * sizeof(float));
        if (!wre || !wim) {
            free(wre); free(wim);
            lora_stream_detect_free(sd);
            TEST_FAIL("sf%u bw%u cr%u: alloc", sf, bw, cr);
            ok = false;
            break;
        }
        wre[max_win] = CANARY;
        wim[max_win] = CANARY;

        /* Build a stream long enough that the detector emits: calibration
         * silence, one packet, then the full worst-case window of trailing
         * silence.  Payload length is irrelevant to the window bound. */
        uint8_t payload[32];
        test_fill_payload(payload, sizeof(payload));

        const size_t mod_cap = test_packet_samples(&p, fs, sizeof(payload));
        const uint32_t os_full = fs / bw;
        const size_t sps_full = (size_t)(1u << sf) * os_full;
        const size_t silence = 100 * sps_full;
        /* max_win is at the decimated rate; scale to the full rate, and add
         * slack so the detector's readiness threshold is comfortably met. */
        const uint32_t fs_dec = lora_stream_detect_fs(sd);
        const size_t decim = (fs_dec > 0) ? fs / fs_dec : 1;
        const size_t trailing = max_win * decim + 10 * sps_full;
        const size_t full_len = silence + mod_cap + trailing;

        float *re = calloc(full_len, sizeof(float));
        float *im = calloc(full_len, sizeof(float));
        if (!re || !im || mod_cap == 0) {
            free(re); free(im); free(wre); free(wim);
            lora_stream_detect_free(sd);
            TEST_FAIL("sf%u bw%u cr%u: stream alloc", sf, bw, cr);
            ok = false;
            break;
        }
        if (test_synth_packet(&p, fs, payload, sizeof(payload), re + silence,
                              im + silence, mod_cap) != mod_cap) {
            free(re); free(im); free(wre); free(wim);
            lora_stream_detect_free(sd);
            TEST_FAIL("sf%u bw%u cr%u: synthesize", sf, bw, cr);
            ok = false;
            break;
        }

        /* Push in chunks, draining detections after each chunk.  The ring
         * is sized to hold the full window plus calibration; it does not
         * carry enough slack for the entire trailing silence.  Extracting
         * windows promptly matches the real-world on-device pattern. */
        int n_det = 0;
        lora_detection_t det;
        size_t off = 0;
        while (off < full_len && ok) {
            size_t k = full_len - off;
            if (k > 4096)
                k = 4096;
            if (lora_stream_detect_push(sd, re + off, im + off, k) != 0) {
                TEST_FAIL("sf%u bw%u cr%u: push", sf, bw, cr);
                ok = false;
                break;
            }
            off += k;
            while (ok && lora_stream_detect_pop(sd, &det) == 1) {
                n_det++;
                const size_t need = det.window_end - det.window_start;
                if (need > max_win) {
                    TEST_FAIL("sf%u bw%u cr%u: window %zu exceeds max_window %zu",
                              sf, bw, cr, need, max_win);
                    ok = false;
                    break;
                }
                const int wrc = lora_stream_detect_window(sd, &det, wre, wim);
                if (wrc < 0) {
                    TEST_FAIL("sf%u bw%u cr%u: window rc=%d", sf, bw, cr, wrc);
                    ok = false;
                    break;
                }
                if ((size_t)wrc > max_win) {
                    TEST_FAIL("sf%u bw%u cr%u: wrote %d > max_window %zu",
                              sf, bw, cr, wrc, max_win);
                    ok = false;
                    break;
                }
                if (wre[max_win] != CANARY || wim[max_win] != CANARY) {
                    TEST_FAIL("sf%u bw%u cr%u: canary clobbered (overrun)",
                              sf, bw, cr);
                    ok = false;
                    break;
                }
            }
        }
        free(re);
        free(im);
        if (ok && n_det == 0) {
            TEST_FAIL("sf%u bw%u cr%u: no detection emitted", sf, bw, cr);
            ok = false;
        }

        free(wre);
        free(wim);
        lora_stream_detect_free(sd);
    }

    if (ok)
        TEST_PASS();
}

/* The in-place view must match the copied window byte for byte, and it must
 * report when the ring advances past the window it points at. */
static void test_stream_window_view_matches_copy(void) {
    TEST_BEGIN("window view matches copy and expires at its margin");
    const lora_params_t p = lora_params(7, 125000, 1);
    const uint32_t fs = 2500000;
    lora_stream_detect_t *sd = lora_stream_detect_new(&p, fs, 0);
    if (!sd) {
        TEST_FAIL("sd_new");
        return;
    }
    const size_t max_win = lora_stream_detect_max_window(sd);
    const uint32_t fs_dec = lora_stream_detect_fs(sd);
    const size_t decim = (fs_dec > 0) ? fs / fs_dec : 1;
    const size_t sps_full = (size_t)128 * (fs / 125000);
    uint8_t payload[32];
    for (size_t i = 0; i < sizeof payload; i++)
        payload[i] = (uint8_t)(0x40 + i);
    float *wre = malloc(max_win * sizeof(float));
    float *wim = malloc(max_win * sizeof(float));
    float *vre = malloc(max_win * sizeof(float));
    float *vim = malloc(max_win * sizeof(float));
    bool ok = wre && wim && vre && vim;
    const size_t mod_cap = ok ? test_packet_samples(&p, fs, sizeof payload) : 0;
    const size_t silence = 100 * sps_full;
    const size_t full_len = silence + mod_cap + max_win * decim
                            + 10 * sps_full;
    float *re = ok ? calloc(full_len, sizeof(float)) : NULL;
    float *im = ok ? calloc(full_len, sizeof(float)) : NULL;
    float *z = ok ? calloc(4096, sizeof(float)) : NULL;
    if (!ok || !re || !im || !z || mod_cap == 0
        || test_synth_packet(&p, fs, payload, sizeof payload, re + silence,
                             im + silence, mod_cap) != mod_cap) {
        TEST_FAIL("setup");
        ok = false;
    }
    int seen = 0;
    lora_detection_t det;
    size_t margin = 0;
    lora_detection_t saved;
    memset(&saved, 0, sizeof saved);
    size_t off = 0;
    while (ok && seen == 0 && off < full_len) {
        const size_t k = full_len - off > 4096 ? 4096 : full_len - off;
        if (lora_stream_detect_push(sd, re + off, im + off, k) != 0) {
            TEST_FAIL("push");
            ok = false;
            break;
        }
        off += k;
        while (ok && lora_stream_detect_pop(sd, &det) == 1) {
            seen++;
            saved = det;
            const int wrc = lora_stream_detect_window(sd, &det, wre, wim);
            lora_window_view_t view;
            const int vrc = lora_stream_detect_window_view(sd, &det, &view);
            if (wrc <= 0 || vrc != 0 || view.n_segments == 0
                || view.n_segments > 2) {
                TEST_FAIL("window=%d view=%d segs=%zu", wrc, vrc,
                          view.n_segments);
                ok = false;
                break;
            }
            size_t vn = 0;
            for (size_t s = 0; s < view.n_segments; s++) {
                const lora_window_segment_t *g = &view.seg[s];
                memcpy(vre + vn, g->re, g->n * sizeof(float));
                memcpy(vim + vn, g->im, g->n * sizeof(float));
                vn += g->n;
            }
            if (vn != (size_t)wrc
                || memcmp(wre, vre, vn * sizeof(float)) != 0
                || memcmp(wim, vim, vn * sizeof(float)) != 0) {
                TEST_FAIL("view differs from copy (n=%zu/%d)", vn, wrc);
                ok = false;
                break;
            }
            margin = lora_stream_detect_view_margin(sd, &det);
            if (margin == 0) {
                TEST_FAIL("zero margin after pop");
                ok = false;
                break;
            }
            break;
        }
    }
    if (ok && seen == 0) {
        TEST_FAIL("no detection");
        ok = false;
    }
    if (ok) {
        size_t push = (margin + 4) * decim + 4096;
        while (push > 0) {
            const size_t k = push > 4096 ? 4096 : push;
            if (lora_stream_detect_push(sd, z, z, k) != 0) {
                TEST_FAIL("push zeros");
                ok = false;
                break;
            }
            push -= k;
        }
    }
    if (ok) {
        lora_window_view_t gone;
        const int rc = lora_stream_detect_window_view(sd, &saved, &gone);
        if (rc != LORA_ERR_OVERRUN
            || lora_stream_detect_view_margin(sd, &saved) != 0) {
            TEST_FAIL("expired view rc=%d margin=%zu", rc,
                      lora_stream_detect_view_margin(sd, &saved));
            ok = false;
        }
    }
    free(re);
    free(im);
    free(z);
    free(wre);
    free(wim);
    free(vre);
    free(vim);
    lora_stream_detect_free(sd);
    if (ok)
        TEST_PASS();
}

/* The miss-dump path needs two facts from the detector: how far it has written
 * (so a caller can bracket the ring) and whether any candidate is queued (so a
 * real miss is not confused with a pending decode). */
static void test_stream_head_and_queued(void) {
    TEST_BEGIN("stream head/queued: cursor advances, then a candidate appears");
    const uint8_t sf = 5;
    const uint32_t bw = 500000;
    const uint8_t cr = 4;
    const uint32_t fs = 2500000;
    const size_t plen = 32;
    const lora_params_t p = lora_params(sf, bw, cr);

    lora_stream_detect_t *sd = lora_stream_detect_new(&p, fs, 0);
    if (!sd) {
        TEST_FAIL("init detector");
        return;
    }
    const uint32_t fs_dec = lora_stream_detect_fs(sd);
    const uint32_t decim = (fs_dec > 0) ? fs / fs_dec : 1;
    const size_t sps = (size_t)(1u << sf) * (fs / bw);
    const size_t silence = 100 * sps;
    float *sre = calloc(silence, sizeof(float));
    float *sim = calloc(silence, sizeof(float));
    if (!sre || !sim) {
        free(sre); free(sim);
        lora_stream_detect_free(sd);
        TEST_FAIL("alloc silence");
        return;
    }
    bool ok = test_stream_push_chunked(sd, sre, sim, silence, 4096) == 0;
    free(sre);
    free(sim);
    if (!ok) {
        lora_stream_detect_free(sd);
        TEST_FAIL("push silence");
        return;
    }
    /* The anti-alias filter is causal, so output trails input by half its
     * length (15 raw samples). */
    const size_t delay_raw = 15;
    const size_t expect_head = silence > delay_raw
        ? (silence - delay_raw + decim - 1) / decim : 0;
    if (lora_stream_detect_head(sd) != expect_head) {
        ok = false;
        TEST_FAIL("head %llu, expected %zu",
                  (unsigned long long)lora_stream_detect_head(sd), expect_head);
    }
    if (ok && !lora_stream_detect_calibrated(sd)) {
        ok = false;
        TEST_FAIL("not calibrated");
    }
    if (ok && lora_stream_detect_queued(sd) != 0) {
        ok = false;
        TEST_FAIL("queued %zu before packet", lora_stream_detect_queued(sd));
    }

    uint8_t payload[32];
    test_fill_payload(payload, plen);
    const size_t cap = test_packet_samples(&p, fs, plen);
    float *pre = calloc(cap, sizeof(float));
    float *pim = calloc(cap, sizeof(float));
    if (!pre || !pim) {
        free(pre); free(pim);
        lora_stream_detect_free(sd);
        TEST_FAIL("alloc packet");
        return;
    }
    const size_t pn = test_synth_packet(&p, fs, payload, plen, pre, pim, cap);
    const size_t max_syms =
        lora_total_symbol_count(sf, cr, LORA_PAYLOAD_MAX, true, lora_ldro(&p))
        + 16;
    const size_t window_slots = 8 + max_syms + 64;
    const size_t pn_slots = pn / sps;
    const size_t trailing_slots = (window_slots + 10 > pn_slots)
        ? window_slots + 10 - pn_slots : 10;
    const size_t trailing = trailing_slots * sps;
    float *tre = calloc(trailing, sizeof(float));
    float *tim = calloc(trailing, sizeof(float));
    if (pn == 0 || !tre || !tim) {
        free(pre); free(pim); free(tre); free(tim);
        lora_stream_detect_free(sd);
        TEST_FAIL("packet/trailing alloc");
        return;
    }
    ok = ok && test_stream_push_chunked(sd, pre, pim, pn, 4096) == 0;
    ok = ok && test_stream_push_chunked(sd, tre, tim, trailing, 4096) == 0;
    free(pre); free(pim); free(tre); free(tim);
    if (!ok) {
        lora_stream_detect_free(sd);
        TEST_FAIL("push packet");
        return;
    }
    const size_t total = silence + pn + trailing;
    const size_t expect_total = (total - delay_raw + decim - 1) / decim;
    if (lora_stream_detect_head(sd) != expect_total) {
        ok = false;
        TEST_FAIL("head %llu, expected %zu",
                  (unsigned long long)lora_stream_detect_head(sd), expect_total);
    }
    const size_t queued_before = lora_stream_detect_queued(sd);
    if (ok && queued_before < 1) {
        ok = false;
        TEST_FAIL("no queued candidate after packet");
    }
    lora_detection_t det;
    if (ok && lora_stream_detect_pop(sd, &det) != 1) {
        ok = false;
        TEST_FAIL("pop failed");
    }
    if (ok && lora_stream_detect_queued(sd) + 1 != queued_before) {
        ok = false;
        TEST_FAIL("queued %zu after pop, expected %zu",
                  lora_stream_detect_queued(sd), queued_before - 1);
    }
    lora_stream_detect_free(sd);
    if (ok)
        TEST_PASS();
}

/* A failure dump armed before the packet needs the ring to retain a span that
 * the default one-window capacity would overwrite. */
static void test_stream_reserve_history(void) {
    TEST_BEGIN("stream reserve history: keeps an older span extractable");
    const uint8_t sf = 5;
    const uint32_t bw = 500000;
    const uint8_t cr = 1;
    const uint32_t fs = 2500000;
    const lora_params_t p = lora_params(sf, bw, cr);

    lora_stream_detect_t *sd = lora_stream_detect_new(&p, fs, 0);
    if (!sd) {
        TEST_FAIL("init detector");
        return;
    }
    const uint32_t fs_dec = lora_stream_detect_fs(sd);
    const size_t history = fs_dec / 10;   /* 100 ms */
    if (lora_stream_detect_reserve_history(sd, history) != 0) {
        lora_stream_detect_free(sd);
        TEST_FAIL("reserve history");
        return;
    }
    const size_t sps = (size_t)(1u << sf) * (fs / bw);
    const size_t silence = 100 * sps;
    float *z = calloc(silence, sizeof(float));
    if (!z) {
        lora_stream_detect_free(sd);
        TEST_FAIL("alloc");
        return;
    }
    bool ok = test_stream_push_chunked(sd, z, z, silence, 4096) == 0;
    const uint64_t head0 = lora_stream_detect_head(sd);
    const size_t more = 200000;          /* > the default one-window ring */
    float *big = calloc(more, sizeof(float));
    if (!ok || !big) {
        free(z); free(big);
        lora_stream_detect_free(sd);
        TEST_FAIL("alloc/push");
        return;
    }
    ok = test_stream_push_chunked(sd, big, big, more, 4096) == 0;
    free(z);
    free(big);
    if (!ok) {
        lora_stream_detect_free(sd);
        TEST_FAIL("push");
        return;
    }
    const size_t n = 1000;
    float *wre = calloc(n, sizeof(float));
    float *wim = calloc(n, sizeof(float));
    if (!wre || !wim) {
        free(wre); free(wim);
        lora_stream_detect_free(sd);
        TEST_FAIL("alloc window");
        return;
    }
    lora_detection_t d;
    memset(&d, 0, sizeof(d));
    d.window_start = head0;
    d.window_end = head0 + n;
    d.coarse = d.window_end;
    const int wrc = lora_stream_detect_window(sd, &d, wre, wim);
    if (wrc != (int)n) {
        ok = false;
        TEST_FAIL("window returned %d, expected %zu", wrc, n);
    }
    free(wre);
    free(wim);

    /* Once pushing has started the capacity is fixed. */
    if (ok && lora_stream_detect_reserve_history(sd, history) == 0) {
        ok = false;
        TEST_FAIL("reserve after push succeeded");
    }
    lora_stream_detect_free(sd);
    if (ok)
        TEST_PASS();
}

/* Reserve is allowed only before any input is pushed, even a partial block
 * that has not produced a decimated sample yet. */
static void test_stream_reserve_history_rejects_partial_push(void) {
    TEST_BEGIN("stream reserve history rejects a partial first push");
    const lora_params_t p = lora_params(5, 500000, 1);
    lora_stream_detect_t *sd = lora_stream_detect_new(&p, 2500000, 0);
    const float one[1] = {1.0f};
    const int prc = sd ? lora_stream_detect_push(sd, one, one, 1) : -1;
    const int rrc = sd ? lora_stream_detect_reserve_history(sd, 64) : -1;
    lora_stream_detect_free(sd);
    if (prc == 0 && rrc == LORA_ERR_INVAL)
        TEST_PASS();
    else
        TEST_FAIL("push=%d reserve=%d (want 0, INVAL)", prc, rrc);
}

/* The miss dump brackets a span between two head readings and extracts it
 * through the same window call.  With decim=1 the ring is the input after
 * the band-edge filter, so the span must line up with the input. */
static void test_stream_snapshot_range_without_detection(void) {
    TEST_BEGIN("stream ring range: extract a span with no detection");
    const uint8_t sf = 7;
    const uint32_t bw = 500000;
    const uint8_t cr = 1;
    const uint32_t fs = 2500000;
    const size_t plen = 32;
    const lora_params_t p = lora_params(sf, bw, cr);

    lora_stream_detect_t *sd = lora_stream_detect_new(&p, fs, 0);
    if (!sd) {
        TEST_FAIL("init detector");
        return;
    }
    const uint32_t fs_dec = lora_stream_detect_fs(sd);
    const uint32_t decim = (fs_dec > 0) ? fs / fs_dec : 1;
    if (decim != 1) {
        lora_stream_detect_free(sd);
        TEST_FAIL("expected decim=1, got %u", decim);
        return;
    }
    const size_t sps = (size_t)(1u << sf) * (fs / bw);
    const size_t silence = 100 * sps;
    float *sre = calloc(silence, sizeof(float));
    float *sim = calloc(silence, sizeof(float));
    uint8_t payload[32];
    for (size_t i = 0; i < plen; i++)
        payload[i] = (uint8_t)(0xA0 + i);
    const size_t cap = test_packet_samples(&p, fs, plen);
    float *pre = calloc(cap, sizeof(float));
    float *pim = calloc(cap, sizeof(float));
    if (!sre || !sim || !pre || !pim) {
        free(sre); free(sim); free(pre); free(pim);
        lora_stream_detect_free(sd);
        TEST_FAIL("alloc");
        return;
    }
    const size_t pn = test_synth_packet(&p, fs, payload, plen, pre, pim, cap);
    bool ok = pn > 0
        && test_stream_push_chunked(sd, sre, sim, silence, 4096) == 0;
    free(sre);
    free(sim);
    if (!ok) {
        free(pre); free(pim);
        lora_stream_detect_free(sd);
        TEST_FAIL("push silence");
        return;
    }
    const uint64_t head0 = lora_stream_detect_head(sd);
    ok = test_stream_push_chunked(sd, pre, pim, pn, 4096) == 0;
    if (!ok) {
        free(pre); free(pim);
        lora_stream_detect_free(sd);
        TEST_FAIL("push packet");
        return;
    }
    float *wre = malloc(pn * sizeof(float));
    float *wim = malloc(pn * sizeof(float));
    if (!wre || !wim) {
        free(pre); free(pim); free(wre); free(wim);
        lora_stream_detect_free(sd);
        TEST_FAIL("alloc window");
        return;
    }
    lora_detection_t d;
    memset(&d, 0, sizeof(d));
    d.window_start = head0;
    d.window_end = head0 + pn;
    d.coarse = head0 + pn;
    const int wrc = lora_stream_detect_window(sd, &d, wre, wim);
    if (wrc != (int)pn) {
        ok = false;
        TEST_FAIL("window returned %d, expected %zu", wrc, pn);
    }
    if (ok) {
        /* The ring holds band-limited samples, so the span is the input
         * after the streaming FIR.  That filter delays by half its length,
         * 15 input samples.  The span must match the input best at that
         * lag, and closely.  A chirp fills its band, so the band-edge
         * droop keeps the match a little under one (0.988 measured). */
        int best_lag = -1;
        double best = -1.0, at_delay = 0.0;
        for (int lag = 0; lag <= 30; lag++) {
            double xr = 0.0, xi = 0.0, ea = 0.0, eb = 0.0;
            for (size_t i = (size_t)lag; i < pn; i++) {
                const double ar = wre[i], ai = wim[i];
                const double br = pre[i - (size_t)lag], bi = pim[i - (size_t)lag];
                xr += ar * br + ai * bi;
                xi += ai * br - ar * bi;
                ea += ar * ar + ai * ai;
                eb += br * br + bi * bi;
            }
            const double c = sqrt(xr * xr + xi * xi) / sqrt(ea * eb + 1e-30);
            if (c > best) {
                best = c;
                best_lag = lag;
            }
            if (lag == 15)
                at_delay = c;
        }
        if (best_lag != 15 || at_delay < 0.97) {
            ok = false;
            TEST_FAIL("span not aligned: best lag %d (want 15), corr %.4f",
                      best_lag, at_delay);
        }
    }
    free(pre); free(pim); free(wre); free(wim);
    lora_stream_detect_free(sd);
    if (ok)
        TEST_PASS();
}

/* The streaming ring is filtered on push, so its windows must say so.  The
 * decoder then skips its own filter: a second pass costs sensitivity.  The
 * batch detector reads raw samples and must leave the flag clear. */
static void test_band_limited_flag(void) {
    TEST_BEGIN("stream windows are band-limited; batch detections are not");
    static const uint32_t BWS[3] = {125000, 250000, 500000};
    const uint32_t fs = 2500000;
    bool ok = true;
    for (size_t b = 0; b < 3 && ok; b++) {
        const lora_params_t p = lora_params(7, BWS[b], 1);
        uint8_t payload[16];
        for (size_t i = 0; i < sizeof payload; i++)
            payload[i] = (uint8_t)(0x30 + i);
        const size_t pkt_cap = test_packet_samples(&p, fs, sizeof payload);
        const size_t sps = (size_t)128 * (fs / BWS[b]);
        const size_t lead = 100 * sps, tail = 400 * sps;
        const size_t total = lead + pkt_cap + tail;
        float *re = calloc(total, sizeof(float));
        float *im = calloc(total, sizeof(float));
        if (!re || !im) {
            free(re); free(im);
            TEST_FAIL("alloc");
            return;
        }
        const size_t pn = test_synth_packet(&p, fs, payload, sizeof payload,
                                            re + lead, im + lead, pkt_cap);
        lora_detection_t bd[4];
        const int nb = pn ? lora_detect(re, im, lead + pn + tail, &p, fs,
                                        bd, 4) : 0;
        if (nb < 1 || bd[0].band_limited) {
            ok = false;
            TEST_FAIL("bw%u: batch detect %d, band_limited %d", BWS[b], nb,
                      nb > 0 ? (int)bd[0].band_limited : -1);
        }
        lora_stream_detect_t *sd = lora_stream_detect_new(&p, fs, 0);
        int seen = 0;
        if (sd && test_stream_push_chunked(sd, re, im, lead + pn + tail, 4096) == 0) {
            /* Flush with zeros until the worst-case window is complete. */
            const size_t decim = fs / lora_stream_detect_fs(sd);
            size_t flush = lora_stream_detect_max_window(sd) * decim;
            float *z = calloc(4096, sizeof(float));
            while (z && flush > 0) {
                const size_t k = flush > 4096 ? 4096 : flush;
                lora_stream_detect_push(sd, z, z, k);
                flush -= k;
            }
            free(z);
            lora_detection_t d;
            while (lora_stream_detect_pop(sd, &d) == 1) {
                seen++;
                if (!d.band_limited) {
                    ok = false;
                    TEST_FAIL("bw%u: stream window not band-limited", BWS[b]);
                }
            }
        }
        if (seen < 1) {
            ok = false;
            TEST_FAIL("bw%u: no stream detection", BWS[b]);
        }
        lora_stream_detect_free(sd);
        free(re);
        free(im);
    }
    if (ok)
        TEST_PASS();
}

/* Reserving more history than can be sized is rejected, not wrapped. */
static void test_stream_reserve_history_rejects_overflow(void) {
    TEST_BEGIN("stream reserve_history(SIZE_MAX) is rejected");
    const lora_params_t p = lora_params(5, 500000, 1);
    lora_stream_detect_t *sd = lora_stream_detect_new(&p, 2500000, 0);
    if (!sd) {
        TEST_FAIL("setup");
        return;
    }
    const int rc = lora_stream_detect_reserve_history(sd, SIZE_MAX);
    lora_stream_detect_free(sd);
    if (rc != LORA_ERR_INVAL) {
        TEST_FAIL("rc=%d (want INVAL)", rc);
        return;
    }
    TEST_PASS();
}

int main(void) {
    test_stream_window_fits_max();
    test_stream_window_view_matches_copy();
    test_stream_head_and_queued();
    test_stream_reserve_history();
    test_stream_reserve_history_rejects_partial_push();
    test_stream_snapshot_range_without_detection();
    test_band_limited_flag();
    test_stream_reserve_history_rejects_overflow();
    TEST_SUMMARY();
    return TEST_EXIT();
}
