/* test_frame_head.c -- a preamble another packet covers.
 *
 * A louder packet's tail can cover most of a weaker packet's preamble.  The
 * preamble then misses the detector's quorum.  The weaker packet's frame
 * head is still clear: its two sync chirps and its SFD.  The receiver must
 * find the packet there (D12).
 *
 * Every check goes through the public header.  The batch detector, the
 * streaming detector and the decoder must each decode both packets of a
 * case C pair, once each, and add no noise detections. */

#include "liblora/acquire.h"
#include "test_util.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define RF_HZ 915000000u

static const uint8_t STRONG[8] = {0x51, 0x57, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5};
static const uint8_t WEAK[8] = {0x3E, 0xA1, 0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5};

static test_rng_t g_rng = {.state = 0x2468ACE1u};
static double rng_uniform(void) {
    return test_rng_uniform(&g_rng);
}
static double rng_gauss(void) {
    return test_rng_gaussian(&g_rng);
}

/* One packet at ``fs`` with a crystal ``ppm`` off: the carrier and the
 * sample clock move together.  Returns the sample count; the caller frees
 * both buffers.  Returns 0 on failure. */
static size_t make_packet(const lora_params_t *p, uint32_t fs,
                          const uint8_t *payload, double ppm, float **out_re,
                          float **out_im) {
    const size_t n = test_packet_samples(p, fs, 8);
    float *re = malloc(n * sizeof(float));
    float *im = malloc(n * sizeof(float));
    if (!re || !im || n == 0
        || test_synth_packet(p, fs, payload, 8, re, im, n) != n
        || test_apply_crystal(re, im, n, ppm, fs, RF_HZ) != 0) {
        free(re);
        free(im);
        return 0;
    }
    const double eps = ppm * 1e-6;
    const double scaled = (double)n / (1.0 + eps);
    size_t m = scaled >= (double)n ? n : (size_t)scaled;
    if (m > 0)
        m--;
    *out_re = re;
    *out_im = im;
    return m;
}

typedef struct {
    float *re, *im;
    size_t n;
    size_t weak_start;
} scene_t;

/* A strong packet whose tail covers ``covered`` weak preamble symbols.  The
 * weak packet sits ``gap_db`` below, 20 dB over the in-band noise. */
static int make_pair_at(uint8_t sf, uint32_t fs, double covered,
                        double ppm_s, double ppm_w, double gap_db,
                        uint8_t sync, size_t lead, scene_t *sc) {
    lora_params_t p = lora_params(sf, 125000, 1);
    p.sync_word = sync;
    float *sr = NULL, *si = NULL, *wr = NULL, *wi = NULL;
    const size_t ns = make_packet(&p, fs, STRONG, ppm_s, &sr, &si);
    const size_t nw = make_packet(&p, fs, WEAK, ppm_w, &wr, &wi);
    if (ns == 0 || nw == 0) {
        free(sr); free(si); free(wr); free(wi);
        return -1;
    }
    const size_t os = fs / 125000;
    const size_t sps = (size_t)(1u << sf) * os;
    const size_t w0 = lead + ns - (size_t)llround(covered * (double)sps);
    const size_t n = w0 + nw + 90 * sps;
    float *re = calloc(n, sizeof(float));
    float *im = calloc(n, sizeof(float));
    if (!re || !im) {
        free(sr); free(si); free(wr); free(wi); free(re); free(im);
        return -1;
    }
    const float a = (float)pow(10.0, -gap_db / 20.0);
    for (size_t i = 0; i < ns; i++) {
        re[lead + i] += sr[i];
        im[lead + i] += si[i];
    }
    for (size_t i = 0; i < nw; i++) {
        re[w0 + i] += a * wr[i];
        im[w0 + i] += a * wi[i];
    }
    const double sigma = a / 10.0 * sqrt((double)os / 2.0);
    for (size_t i = 0; i < n; i++) {
        re[i] += (float)(sigma * rng_gauss());
        im[i] += (float)(sigma * rng_gauss());
    }
    free(sr); free(si); free(wr); free(wi);
    sc->re = re;
    sc->im = im;
    sc->n = n;
    sc->weak_start = w0;
    return 0;
}

/* A strong packet starting ``placement`` symbols after a weak one, so the
 * strong preamble lies inside the weak payload (region A). */
static int make_strong_later(uint8_t sf, uint32_t fs, double placement,
                             double gap_db, size_t lead, scene_t *sc) {
    lora_params_t p = lora_params(sf, 125000, 1);
    float *sr = NULL, *si = NULL, *wr = NULL, *wi = NULL;
    const size_t ns = make_packet(&p, fs, STRONG, 0.0, &sr, &si);
    const size_t nw = make_packet(&p, fs, WEAK, 0.0, &wr, &wi);
    if (ns == 0 || nw == 0) {
        free(sr); free(si); free(wr); free(wi);
        return -1;
    }
    const size_t os = fs / 125000;
    const size_t sps = (size_t)(1u << sf) * os;
    const size_t w0 = lead;
    const size_t s0 = lead + (size_t)llround(placement * (double)sps);
    const size_t n = (s0 + ns > w0 + nw ? s0 + ns : w0 + nw) + 90 * sps;
    float *re = calloc(n, sizeof(float));
    float *im = calloc(n, sizeof(float));
    if (!re || !im) {
        free(sr); free(si); free(wr); free(wi); free(re); free(im);
        return -1;
    }
    const float a = (float)pow(10.0, -gap_db / 20.0);
    for (size_t i = 0; i < ns; i++) {
        re[s0 + i] += sr[i];
        im[s0 + i] += si[i];
    }
    for (size_t i = 0; i < nw; i++) {
        re[w0 + i] += a * wr[i];
        im[w0 + i] += a * wi[i];
    }
    const double sigma = a / 10.0 * sqrt((double)os / 2.0);
    for (size_t i = 0; i < n; i++) {
        re[i] += (float)(sigma * rng_gauss());
        im[i] += (float)(sigma * rng_gauss());
    }
    free(sr); free(si); free(wr); free(wi);
    sc->re = re;
    sc->im = im;
    sc->n = n;
    sc->weak_start = w0;
    return 0;
}

static int make_pair(uint8_t sf, uint32_t fs, double covered, double ppm_s,
                     double ppm_w, double gap_db, uint8_t sync, scene_t *sc) {
    const size_t sps = (size_t)(1u << sf) * (fs / 125000);
    /* Silence for the streaming detector's calibration, then the pair. */
    const size_t lead = 100 * sps + (size_t)(rng_uniform() * (double)sps);
    return make_pair_at(sf, fs, covered, ppm_s, ppm_w, gap_db, sync, lead,
                        sc);
}

static void scene_free(scene_t *sc) {
    free(sc->re);
    free(sc->im);
}

/* Decodes of each payload from every batch detection. */
static int batch_decodes(const scene_t *sc, const lora_params_t *p,
                         uint32_t fs, int *n_strong, int *n_weak) {
    lora_detection_t dets[16];
    const int nd = lora_detect(sc->re, sc->im, sc->n, p, fs, dets, 16);
    if (nd < 0)
        return -1;
    *n_strong = *n_weak = 0;
    for (int i = 0; i < nd; i++) {
        lora_decode_result_t r;
        if (lora_decode_window(sc->re, sc->im, sc->n, &dets[i], p, fs, RF_HZ,
                               &r) != 0)
            continue;
        if (r.payload_len == 8 && memcmp(r.payload, STRONG, 8) == 0)
            (*n_strong)++;
        if (r.payload_len == 8 && memcmp(r.payload, WEAK, 8) == 0)
            (*n_weak)++;
    }
    return 0;
}

/* Decodes of each payload from every streaming detection.  With
 * ``same_packet_rule`` a decode that ends within a symbol of an earlier
 * decode's end is dropped, as the decoder header tells a caller to. */
static int stream_decodes_rule(const scene_t *sc, const lora_params_t *p,
                               uint32_t fs, bool same_packet_rule,
                               int *n_strong, int *n_weak) {
    lora_stream_detect_t *sd = lora_stream_detect_new(p, fs, 0);
    if (!sd)
        return -1;
    const size_t cap = lora_stream_detect_max_window(sd);
    float *wr = malloc(cap * sizeof(float));
    float *wi = malloc(cap * sizeof(float));
    const uint32_t dfs = lora_stream_detect_fs(sd);
    *n_strong = *n_weak = 0;
    size_t last_end = 0; /* end of the last decode, in ring samples */
    bool have_end = false;
    int rc = (wr && wi) ? 0 : -1;
    /* A detection is ready once a worst-case packet's window has arrived,
     * so silence of that length follows the scene. */
    float *zr = calloc(4096, sizeof(float));
    float *zi = calloc(4096, sizeof(float));
    if (!zr || !zi)
        rc = -1;
    const size_t total = sc->n + cap * (fs / dfs);
    for (size_t off = 0; rc == 0 && off < total; off += 4096) {
        size_t k = total - off < 4096 ? total - off : 4096;
        const float *pr = zr, *pi = zi;
        if (off < sc->n) {
            if (k > sc->n - off)
                k = sc->n - off;
            pr = sc->re + off;
            pi = sc->im + off;
        }
        if (lora_stream_detect_push(sd, pr, pi, k) != 0)
            rc = -1;
        lora_detection_t det;
        while (rc == 0 && lora_stream_detect_pop(sd, &det) == 1) {
            const int w = lora_stream_detect_window(sd, &det, wr, wi);
            if (w <= 0)
                continue;
            lora_detection_t d = det;
            d.window_start = 0;
            d.window_end = (size_t)w;
            d.coarse = det.coarse - det.window_start;
            lora_decode_result_t r;
            if (lora_decode_window(wr, wi, (size_t)w, &d, p, dfs, RF_HZ, &r)
                != 0)
                continue;
            const size_t end = det.window_start + r.end;
            const size_t sps = (size_t)(1u << p->sf) * (dfs / p->bw_hz);
            if (same_packet_rule && have_end
                && (end > last_end ? end - last_end : last_end - end) <= sps)
                continue;
            last_end = end;
            have_end = true;
            if (r.payload_len == 8 && memcmp(r.payload, STRONG, 8) == 0)
                (*n_strong)++;
            if (r.payload_len == 8 && memcmp(r.payload, WEAK, 8) == 0)
                (*n_weak)++;
        }
    }
    free(wr);
    free(wi);
    free(zr);
    free(zi);
    lora_stream_detect_free(sd);
    return rc;
}

static int stream_decodes(const scene_t *sc, const lora_params_t *p,
                          uint32_t fs, int *n_strong, int *n_weak) {
    return stream_decodes_rule(sc, p, fs, false, n_strong, n_weak);
}

/* An outside detector places a detection at random inside the weak
 * packet's first preamble symbol.  No run end is given; the decoder must
 * find the frame head in its window. */
static void test_outside_detection_decodes_covered_preamble(void) {
    TEST_BEGIN("frame head: covered preamble decodes from an outside detection");
    static const uint8_t SFS[3] = {5, 7, 10};
    static const int CLEAN[3] = {1, 2, 4};
    bool ok = true;
    for (int s = 0; s < 3; s++) {
        for (int c = 0; c < 3; c++) {
            const uint8_t sf = SFS[s];
            const uint32_t fs = 125000 * 8;
            const size_t sps = (size_t)(1u << sf) * 8;
            const int pre = sf <= 6 ? 12 : 8;
            scene_t sc;
            if (make_pair(sf, fs, (double)(pre - CLEAN[c]), 0.0, 0.0, 6.0,
                          LORA_SYNC_WORD, &sc) != 0) {
                ok = false;
                TEST_FAIL("sf%u: scene", sf);
                continue;
            }
            const lora_params_t p = lora_params(sf, 125000, 1);
            lora_detection_t det = {0};
            det.coarse = sc.weak_start + (size_t)(rng_uniform() * (double)sps);
            det.window_start = det.coarse - sps;
            det.window_end = sc.n;
            lora_decode_result_t r;
            const int rc = lora_decode_window(sc.re, sc.im, sc.n, &det, &p, fs,
                                              RF_HZ, &r);
            if (rc != 0 || r.payload_len != 8 || memcmp(r.payload, WEAK, 8)) {
                ok = false;
                TEST_FAIL("sf%u, %d clean symbols: rc=%d", sf, CLEAN[c], rc);
            }
            scene_free(&sc);
        }
    }
    if (ok)
        TEST_PASS();
}

static const double COVERED[3] = {3.5, 5.5, 7.2};
static const double PPM[4][2] = {{0, 0}, {30, -30}, {-30, 30}, {25, 25}};

static void test_batch_case_c_decodes_both_once(void) {
    TEST_BEGIN("frame head: batch case C decodes both packets once, +/-30 ppm");
    bool ok = true;
    for (int c = 0; c < 3; c++) {
        for (int k = 0; k < 4; k++) {
            const uint32_t fs = 125000 * 8;
            scene_t sc;
            if (make_pair(7, fs, COVERED[c], PPM[k][0], PPM[k][1], 6.0,
                          LORA_SYNC_WORD, &sc) != 0) {
                ok = false;
                TEST_FAIL("scene");
                continue;
            }
            const lora_params_t p = lora_params(7, 125000, 1);
            int ns = 0, nw = 0;
            if (batch_decodes(&sc, &p, fs, &ns, &nw) != 0 || ns != 1
                || nw != 1) {
                ok = false;
                TEST_FAIL("covered %.1f, ppm %+.0f/%+.0f: strong %d weak %d",
                          COVERED[c], PPM[k][0], PPM[k][1], ns, nw);
            }
            scene_free(&sc);
        }
    }
    if (ok)
        TEST_PASS();
}

static void test_stream_case_c_decodes_both_once(void) {
    TEST_BEGIN("frame head: streaming case C decodes both packets once");
    bool ok = true;
    for (int c = 0; c < 3; c++) {
        for (int k = 0; k < 4; k += 3) {
            const uint32_t fs = 2500000;
            scene_t sc;
            if (make_pair(7, fs, COVERED[c], PPM[k][0], PPM[k][1], 6.0,
                          LORA_SYNC_WORD, &sc) != 0) {
                ok = false;
                TEST_FAIL("scene");
                continue;
            }
            const lora_params_t p = lora_params(7, 125000, 1);
            int ns = 0, nw = 0;
            if (stream_decodes(&sc, &p, fs, &ns, &nw) != 0 || ns != 1
                || nw != 1) {
                ok = false;
                TEST_FAIL("covered %.1f, ppm %+.0f/%+.0f: strong %d weak %d",
                          COVERED[c], PPM[k][0], PPM[k][1], ns, nw);
            }
            /* The same-packet rule must keep both packets. */
            if (stream_decodes_rule(&sc, &p, fs, true, &ns, &nw) != 0
                || ns != 1 || nw != 1) {
                ok = false;
                TEST_FAIL("covered %.1f, same-packet rule: strong %d weak %d",
                          COVERED[c], ns, nw);
            }
            scene_free(&sc);
        }
    }
    if (ok)
        TEST_PASS();
}

static void test_frame_head_during_calibration(void) {
    TEST_BEGIN("frame head: case C pair inside the calibration window");
    /* At SF12 the 80-slot calibration window is longer than a capture's
     * key-up lead, so both packets land while the detector calibrates.  The
     * covered weak packet must still be found by its frame head. */
    const uint32_t fs = 500000;
    const uint32_t bw = 125000;
    const size_t sps = (size_t)(1u << 12) * (fs / bw);
    scene_t sc;
    if (make_pair_at(12, fs, 3.2, 0.0, 0.0, 8.0, LORA_SYNC_WORD,
                     2 * sps + sps / 2, &sc) != 0) {
        TEST_FAIL("scene");
        return;
    }
    const lora_params_t p = lora_params(12, bw, 1);
    int ns = 0, nw = 0;
    if (stream_decodes_rule(&sc, &p, fs, true, &ns, &nw) != 0
        || ns != 1 || nw != 1) {
        TEST_FAIL("streaming: strong %d weak %d", ns, nw);
        scene_free(&sc);
        return;
    }
    scene_free(&sc);
    TEST_PASS();
}

static void test_later_strong_inside_calibration(void) {
    TEST_BEGIN("frame head: later strong packet inside calibration");
    /* The weak preamble is detected first and its run suppresses the strong
     * preamble during the replay.  The strong frame head must find it. */
    const uint32_t fs = 500000;
    const uint32_t bw = 125000;
    const size_t sps = (size_t)(1u << 12) * (fs / bw);
    scene_t sc;
    if (make_strong_later(12, fs, 10.0, 8.0, 2 * sps + sps / 2, &sc) != 0) {
        TEST_FAIL("scene");
        return;
    }
    const lora_params_t p = lora_params(12, bw, 1);
    int ns = 0, nw = 0;
    if (stream_decodes_rule(&sc, &p, fs, true, &ns, &nw) != 0
        || ns != 1 || nw > 1) {
        TEST_FAIL("streaming: strong %d weak %d", ns, nw);
        scene_free(&sc);
        return;
    }
    scene_free(&sc);
    TEST_PASS();
}

static void test_case_c_follows_the_sync_word(void) {
    TEST_BEGIN("frame head: case C with sync 0x2B, batch and streaming");
    const uint32_t fs = 125000 * 8;
    scene_t sc;
    bool ok = make_pair(7, fs, 5.5, 0.0, 0.0, 6.0, 0x2B, &sc) == 0;
    if (ok) {
        lora_params_t p = lora_params(7, 125000, 1);
        memset(p.sync_accept, 0, sizeof(p.sync_accept));
        lora_sync_accept_add(&p, 0x2B);
        int ns = 0, nw = 0;
        if (batch_decodes(&sc, &p, fs, &ns, &nw) != 0 || nw != 1) {
            ok = false;
            TEST_FAIL("batch: weak %d", nw);
        }
        if (stream_decodes(&sc, &p, fs, &ns, &nw) != 0 || nw != 1) {
            ok = false;
            TEST_FAIL("streaming: weak %d", nw);
        }
        scene_free(&sc);
    }
    if (ok)
        TEST_PASS();
}

/* Above four distinct sync chirp pairs the receiver is preamble-only, as it
 * was before the frame path.  Its cost grows with each distinct pair. */
static void wide_set(lora_params_t *p) {
    static const uint8_t W[5] = {0x12, 0x34, 0x2B, 0x56, 0x78};
    for (int i = 0; i < 5; i++)
        lora_sync_accept_add(p, W[i]);
}

static void test_wide_sync_set_is_preamble_only(void) {
    TEST_BEGIN("frame head: off for a sync set over four chirp pairs");
    const uint32_t fs = 125000 * 8;
    scene_t sc;
    bool ok = make_pair(7, fs, 5.5, 0.0, 0.0, 6.0, LORA_SYNC_WORD, &sc) == 0;
    if (ok) {
        lora_params_t four = lora_params(7, 125000, 1);
        lora_sync_accept_add(&four, 0x34);
        lora_sync_accept_add(&four, 0x2B);
        lora_sync_accept_add(&four, 0x56);
        lora_params_t five = lora_params(7, 125000, 1);
        wide_set(&five);
        int ns = 0, nw = 0;
        if (batch_decodes(&sc, &four, fs, &ns, &nw) != 0 || nw != 1) {
            ok = false;
            TEST_FAIL("four pairs, batch: weak %d", nw);
        }
        if (batch_decodes(&sc, &five, fs, &ns, &nw) != 0 || ns != 1
            || nw != 0) {
            ok = false;
            TEST_FAIL("five pairs, batch: strong %d weak %d", ns, nw);
        }
        if (stream_decodes(&sc, &five, fs, &ns, &nw) != 0 || ns != 1
            || nw != 0) {
            ok = false;
            TEST_FAIL("five pairs, streaming: strong %d weak %d", ns, nw);
        }
        scene_free(&sc);
    }
    if (ok)
        TEST_PASS();
}

/* White noise must give the same detections with the frame path on as off.
 * The wide sync set turns it off without touching the preamble path. */
static void test_frame_path_adds_no_noise_detections(void) {
    TEST_BEGIN("frame head: no extra detections on noise, SF5 and SF7");
    bool ok = true;
    static const uint8_t SFS[2] = {5, 7};
    for (int s = 0; s < 2; s++) {
        const uint8_t sf = SFS[s];
        const uint32_t fs = 125000;  /* one sample per chip */
        const size_t n = 2000 * ((size_t)1u << sf);
        float *re = malloc(n * sizeof(float));
        float *im = malloc(n * sizeof(float));
        if (!re || !im) {
            free(re);
            free(im);
            ok = false;
            continue;
        }
        const lora_params_t on = lora_params(sf, 125000, 1);
        lora_params_t off = lora_params(sf, 125000, 1);
        wide_set(&off);
        long n_extra = 0, n_changed = 0;
        for (int chunk = 0; chunk < 50; chunk++) {
            for (size_t i = 0; i < n; i++) {
                re[i] = (float)rng_gauss();
                im[i] = (float)rng_gauss();
            }
            lora_detection_t don[16], doff[16];
            const int non = lora_detect(re, im, n, &on, fs, don, 16);
            const int noff = lora_detect(re, im, n, &off, fs, doff, 16);
            if (non < 0 || noff < 0) {
                n_changed++;
                continue;
            }
            const int shared = non < noff ? non : noff;
            if (non != noff)
                n_extra += non > noff ? non - noff : noff - non;
            for (int i = 0; i < shared; i++)
                if (don[i].window_start != doff[i].window_start
                    || don[i].window_end != doff[i].window_end
                    || don[i].coarse != doff[i].coarse
                    || don[i].cfo_bin != doff[i].cfo_bin)
                    n_changed++;
        }
        if (n_extra != 0 || n_changed != 0) {
            ok = false;
            TEST_FAIL("sf%u: %ld extra, %ld changed detections", sf, n_extra,
                      n_changed);
        }
        free(re);
        free(im);
    }
    if (ok)
        TEST_PASS();
}

/* The weak packet starts first and both preambles share one bin.  One
 * preamble run then spans both, and its detection decodes the strong
 * packet.  The strong packet's frame head lies inside that run, so it is
 * the run's packet and must not decode a second time. */
static void test_frame_head_inside_a_run_adds_no_decode(void) {
    TEST_BEGIN("frame head: none inside a preamble run, batch and streaming");
    static const double LEAD[2] = {3.0, 5.4};
    bool ok = true;
    for (int l = 0; l < 2; l++) {
        const uint32_t fs = 2500000;
        /* The weak packet first: a negative cover puts the strong packet
         * LEAD symbols after the weak one's start. */
        lora_params_t p = lora_params(7, 125000, 1);
        float *sr = NULL, *si = NULL, *wr = NULL, *wi = NULL;
        const size_t ns = make_packet(&p, fs, STRONG, 0.0, &sr, &si);
        const size_t nw = make_packet(&p, fs, WEAK, 0.0, &wr, &wi);
        const size_t sps = 128 * (fs / 125000);
        const size_t w0 = 100 * sps + (size_t)(rng_uniform() * (double)sps);
        const size_t s0 = w0 + (size_t)llround(LEAD[l] * (double)sps);
        scene_t sc = {0};
        sc.n = s0 + ns + 90 * sps;
        sc.re = calloc(sc.n, sizeof(float));
        sc.im = calloc(sc.n, sizeof(float));
        if (!ns || !nw || !sc.re || !sc.im) {
            ok = false;
            TEST_FAIL("scene");
        } else {
            const float a = (float)pow(10.0, -6.0 / 20.0);
            const double sigma = a / 10.0 * sqrt(20.0 / 2.0);
            for (size_t i = 0; i < ns; i++) {
                sc.re[s0 + i] += sr[i];
                sc.im[s0 + i] += si[i];
            }
            for (size_t i = 0; i < nw; i++) {
                sc.re[w0 + i] += a * wr[i];
                sc.im[w0 + i] += a * wi[i];
            }
            for (size_t i = 0; i < sc.n; i++) {
                sc.re[i] += (float)(sigma * rng_gauss());
                sc.im[i] += (float)(sigma * rng_gauss());
            }
            int n_s = 0, n_w = 0;
            if (batch_decodes(&sc, &p, fs, &n_s, &n_w) != 0 || n_s != 1) {
                ok = false;
                TEST_FAIL("lead %.1f, batch: strong %d", LEAD[l], n_s);
            }
            /* At lead 3.0 the preambles share one bin, so one run spans
             * both and the head must be suppressed.  At 5.4 they do not:
             * the weak preamble run ends well before the strong frame head,
             * and the duplicate decode of the strong packet is the caller's
             * same-packet rule to drop. */
            const bool rule = LEAD[l] > 4.0;
            if (stream_decodes_rule(&sc, &p, fs, rule, &n_s, &n_w) != 0
                || n_s != 1) {
                ok = false;
                TEST_FAIL("lead %.1f, streaming%s: strong %d", LEAD[l],
                          rule ? " with rule" : "", n_s);
            }
        }
        free(sr); free(si); free(wr); free(wi);
        scene_free(&sc);
    }
    if (ok)
        TEST_PASS();
}

/* A detection whose decode lands on the next packet.  Two faint chirps on
 * the weak preamble's bin give a five-symbol weak preamble the quorum, as
 * stray noise slots did on a hardware capture.  The decoder's search from
 * that detection slides into the strong preamble that follows and decodes
 * the strong packet; its frame head decodes it again.  The header contract
 * covers this: two decodes that end within a symbol are one packet.  This
 * checks that the rule removes the copy and only the copy. */
static void test_same_packet_rule_drops_a_second_decode(void) {
    TEST_BEGIN("frame head: the same-packet rule drops a second decode");
    const uint32_t fs = 2500000;
    const uint32_t N = 128, os = fs / 125000;
    const size_t sps = (size_t)N * os;
    lora_params_t p = lora_params(7, 125000, 1);
    float *sr = NULL, *si = NULL;
    const size_t ns = make_packet(&p, fs, STRONG, 0.0, &sr, &si);
    lora_params_t pw = p;
    pw.preamble_len = 5;
    float *wr = NULL, *wi = NULL;
    const size_t nw = make_packet(&pw, fs, WEAK, 0.0, &wr, &wi);
    scene_t sc = {0};
    const size_t w0 = 100 * sps + sps / 3;
    const size_t s0 = w0 + 5 * sps + (size_t)(0.4 * (double)sps);
    sc.n = s0 + ns + 90 * sps;
    sc.re = calloc(sc.n, sizeof(float));
    sc.im = calloc(sc.n, sizeof(float));
    bool ok = ns && nw && sc.re && sc.im;
    if (ok) {
        const float a = (float)pow(10.0, -9.0 / 20.0);
        for (size_t i = 0; i < ns; i++) {
            sc.re[s0 + i] += sr[i];
            sc.im[s0 + i] += si[i];
        }
        for (size_t i = 0; i < nw; i++) {
            sc.re[w0 + i] += a * wr[i];
            sc.im[w0 + i] += a * wi[i];
        }
        /* Two faint copies of the weak preamble chirp, at slots -3 and -1. */
        for (int c = 1; c <= 3; c += 2)
            for (size_t i = 0; i < sps; i++) {
                sc.re[w0 - (size_t)c * sps + i] += 0.2f * a * wr[i];
                sc.im[w0 - (size_t)c * sps + i] += 0.2f * a * wi[i];
            }
        const double sigma = a / 30.0 * sqrt((double)os / 2.0);
        for (size_t i = 0; i < sc.n; i++) {
            sc.re[i] += (float)(sigma * rng_gauss());
            sc.im[i] += (float)(sigma * rng_gauss());
        }
        int n_s = 0, n_w = 0;
        if (stream_decodes_rule(&sc, &p, fs, true, &n_s, &n_w) != 0
            || n_s != 1) {
            ok = false;
            TEST_FAIL("streaming, same-packet rule: strong decoded %d times",
                      n_s);
        }
    } else {
        TEST_FAIL("scene");
    }
    free(sr); free(si); free(wr); free(wi);
    scene_free(&sc);
    if (ok)
        TEST_PASS();
}


/* A near-equal overlapping pair at a controlled placement, phase and gap. */
static int make_overlap_pair(double placement, double gap_db, double phase,
                             scene_t *sc) {
    const uint32_t fs = 2500000;
    const lora_params_t p = lora_params(7, 125000, 1);
    float *sr = NULL, *si = NULL, *wr = NULL, *wi = NULL;
    const size_t ns = make_packet(&p, fs, STRONG, 0.0, &sr, &si);
    const size_t nw = make_packet(&p, fs, WEAK, 0.0, &wr, &wi);
    if (ns == 0 || nw == 0) {
        free(sr); free(si); free(wr); free(wi);
        return -1;
    }
    const size_t os = fs / 125000;
    const size_t sps = 128 * os;
    const size_t lead = 100 * sps + (size_t)(phase * (double)sps);
    const long long wll = (long long)lead
                        + (long long)llround(placement * (double)sps);
    if (wll < 0) {
        free(sr); free(si); free(wr); free(wi);
        return -1;
    }
    const size_t s0 = lead, w0 = (size_t)wll;
    const size_t n = (s0 + ns > w0 + nw ? s0 + ns : w0 + nw) + 90 * sps;
    float *re = calloc(n, sizeof(float));
    float *im = calloc(n, sizeof(float));
    if (!re || !im) {
        free(sr); free(si); free(wr); free(wi); free(re); free(im);
        return -1;
    }
    const float a = (float)pow(10.0, -gap_db / 20.0);
    for (size_t i = 0; i < ns; i++) {
        re[s0 + i] += sr[i];
        im[s0 + i] += si[i];
    }
    for (size_t i = 0; i < nw; i++) {
        re[w0 + i] += a * wr[i];
        im[w0 + i] += a * wi[i];
    }
    const double sigma = a / 10.0 * sqrt((double)os / 4.0);
    for (size_t i = 0; i < n; i++) {
        re[i] += (float)(sigma * rng_gauss());
        im[i] += (float)(sigma * rng_gauss());
    }
    free(sr); free(si); free(wr); free(wi);
    sc->re = re;
    sc->im = im;
    sc->n = n;
    sc->weak_start = w0;
    return 0;
}

static void test_near_equal_overlap_decodes(void) {
    TEST_BEGIN("frame head: near-equal overlap decodes through a tied sync");
    static const struct {
        double placement, gap_db, phase;
        int strong, weak;
    } CASES[] = {
        {-5.28, 1.41, 0.33, 1, 0},
        {5.0, 1.7, 0.4, 1, 0},
        {22.87, 1.7, 0.0, 1, 1},
    };
    const uint32_t fs = 2500000;
    const lora_params_t p = lora_params(7, 125000, 1);
    bool ok = true;
    for (size_t c = 0; c < sizeof(CASES) / sizeof(CASES[0]) && ok; c++) {
        scene_t sc;
        if (make_overlap_pair(CASES[c].placement, CASES[c].gap_db,
                              CASES[c].phase, &sc) != 0) {
            ok = false;
            TEST_FAIL("case %zu: scene", c);
            break;
        }
        int ns = 0, nw = 0;
        if (batch_decodes(&sc, &p, fs, &ns, &nw) != 0
            || ns < CASES[c].strong || nw < CASES[c].weak) {
            ok = false;
            TEST_FAIL("case %zu batch: strong %d weak %d", c, ns, nw);
        }
        if (ok && (stream_decodes(&sc, &p, fs, &ns, &nw) != 0
                   || ns < CASES[c].strong || nw < CASES[c].weak)) {
            ok = false;
            TEST_FAIL("case %zu streaming: strong %d weak %d", c, ns, nw);
        }
        if (ok && (stream_decodes_rule(&sc, &p, fs, true, &ns, &nw) != 0
                   || ns != CASES[c].strong || nw != CASES[c].weak)) {
            ok = false;
            TEST_FAIL("case %zu streaming rule: strong %d weak %d", c, ns, nw);
        }
        scene_free(&sc);
    }
    if (ok)
        TEST_PASS();
}

int main(void) {
    test_near_equal_overlap_decodes();
    test_same_packet_rule_drops_a_second_decode();
    test_frame_head_inside_a_run_adds_no_decode();
    test_outside_detection_decodes_covered_preamble();
    test_batch_case_c_decodes_both_once();
    test_stream_case_c_decodes_both_once();
    test_frame_head_during_calibration();
    test_later_strong_inside_calibration();
    test_case_c_follows_the_sync_word();
    test_wide_sync_set_is_preamble_only();
    test_frame_path_adds_no_noise_detections();
    TEST_SUMMARY();
    return TEST_EXIT();
}
