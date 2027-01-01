/* test_stream.c -- streaming detector round-trips, detection, calibration.
 *
 * Generates a waveform via lora_encode_symbols + lora_modulate, prepends
 * silence for calibration, pushes the whole thing through the streaming
 * detector in small chunks, pops a detection, extracts the window, and
 * decodes it with lora_decode_window using that detection.  The window, ring,
 * and history tests live in test_stream_window.c. */

#include "liblora/acquire.h"
#include "liblora/mod.h"
#include "test_stream_util.h"
#include "test_util.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Full streaming round-trip: silence -> modulated packet -> trailing zeros.
 * Returns 0 on success (payload match), negative on failure.  A nonzero
 * crystal_ppm shifts the carrier and sample clock together. */
static int stream_roundtrip_at(uint8_t sf, uint32_t bw_hz, uint8_t cr,
                               size_t payload_len, uint32_t fs,
                               size_t silence_slots, double crystal_ppm) {
    uint8_t payload[LORA_PAYLOAD_MAX];
    test_fill_payload(payload, payload_len);

    const lora_params_t p = lora_params(sf, bw_hz, cr);
    const size_t total = test_packet_samples(&p, fs, payload_len);
    if (total == 0)
        return -2;

    /* Trailing zeros: the streaming detector defers a detection until the
     * full worst-case window (max_syms + margin slots past coarse) is in the
     * ring.  The test must push enough trailing silence to reach that point.
     * Compute the worst-case window for the *configured* CR (matching what
     * lora_stream_detect_new uses for readiness). */
    const uint32_t os_full = fs / bw_hz;
    const size_t Nf = (size_t)(1u << sf);
    const size_t sps_full = Nf * os_full;
    const bool ldro = lora_ldro(&p);
    const size_t max_syms =
        lora_total_symbol_count(sf, cr, LORA_PAYLOAD_MAX, true, ldro) + 16;
    const size_t window_slots = 8 + max_syms + 64; /* pre + packet + post (match SD_WINDOW_POST) */
    /* We need: silence + packet + trailing >= silence + window_slots * sps_full.
     * So trailing >= window_slots * sps_full - total (the packet).
     * Add 10 extra slots for margin. */
    const size_t trailing_slots = (window_slots + 10 > total / sps_full)
        ? window_slots + 10 - total / sps_full : 10;
    const size_t trailing = trailing_slots * sps_full;

    /* Silence before the packet.  The default 100 slots let the 80-slot
     * calibration finish; a smaller value puts the packet inside the
     * calibration window. */
    const size_t silence = silence_slots * sps_full;

    const size_t full_len = silence + total + trailing;
    float *re = calloc(full_len, sizeof(float));
    float *im = calloc(full_len, sizeof(float));
    if (!re || !im) {
        free(re);
        free(im);
        return -3;
    }

    /* Modulate into the region after the silence. */
    if (test_synth_packet(&p, fs, payload, payload_len, re + silence,
                          im + silence, total) != total) {
        free(re);
        free(im);
        return -4;
    }
    if (crystal_ppm != 0.0
        && test_apply_crystal(re, im, full_len, crystal_ppm, fs, RF_HZ) != 0) {
        free(re);
        free(im);
        return -4;
    }
    /* Trailing zeros are already zero from calloc. */

    /* Create streaming detector. */
    lora_stream_detect_t *sd = lora_stream_detect_new(&p, fs, 0);
    if (!sd) {
        free(re);
        free(im);
        return -5;
    }

    /* Push in small chunks. */
    const int prc = test_stream_push_chunked(sd, re, im, full_len, 4096);
    free(re);
    free(im);
    if (prc != 0) {
        lora_stream_detect_free(sd);
        return -6;
    }

    /* The detector should be calibrated. */
    if (!lora_stream_detect_calibrated(sd)) {
        lora_stream_detect_free(sd);
        return -7;
    }

    /* Pop a detection. */
    lora_detection_t det;
    const int pop = lora_stream_detect_pop(sd, &det);
    if (pop != 1) {
        lora_stream_detect_free(sd);
        return -8;
    }

    /* Extract the window.  The detection's window_end may exceed available
     * ring data; _window() clips and returns the actual count.  The actual
     * window is at most (full_len / decim) decimated samples, where decim is
     * fs / (fs_dec returned by the detector).  Allocate accordingly. */
    const uint32_t fs_dec = lora_stream_detect_fs(sd);
    const uint32_t decim_t = (fs_dec > 0) ? fs / fs_dec : 1;
    const size_t max_dec_samples = full_len / decim_t + 1;
    float *wre = malloc(max_dec_samples * sizeof(float));
    float *wim = malloc(max_dec_samples * sizeof(float));
    if (!wre || !wim) {
        free(wre);
        free(wim);
        lora_stream_detect_free(sd);
        return -9;
    }
    const int wrc = lora_stream_detect_window(sd, &det, wre, wim);
    lora_stream_detect_free(sd);

    if (wrc < 0) {
        free(wre);
        free(wim);
        return -10;
    }

    /* Decode the extracted window using its streamed detection. */
    lora_decode_result_t r;
    const int drc = test_stream_decode_windowed(
        wre, wim, (size_t)wrc, &det, &p, fs_dec, &r);
    free(wre);
    free(wim);

    if (drc != 0)
        return -11;
    if (r.payload_len != payload_len)
        return -12;
    if (memcmp(r.payload, payload, payload_len) != 0)
        return -13;
    if (!r.crc_ok)
        return -14;
    return 0;
}

static int stream_roundtrip(uint8_t sf, uint32_t bw_hz, uint8_t cr,
                            size_t payload_len, uint32_t fs) {
    return stream_roundtrip_at(sf, bw_hz, cr, payload_len, fs, 100, 0.0);
}

static void test_stream_roundtrip_sf7_bw125(void) {
    TEST_BEGIN("stream round-trip SF7/BW125/CR1 32B @ 2.5 MSPS");
    const int rc = stream_roundtrip(7, 125000, 1, 32, 2500000);
    if (rc == 0)
        TEST_PASS();
    else
        TEST_FAIL("rc=%d", rc);
}

static void test_stream_packet_during_calibration(void) {
    TEST_BEGIN("stream detects a packet inside the calibration window");
    /* The receiver can start while a packet is already on air.  The first
     * two slots are silence, then the packet; the 80-slot noise calibration
     * must not discard the preamble.  SF10/BW250 at 2.5 MSPS is os=2. */
    const int rc = stream_roundtrip_at(10, 250000, 1, 32, 2500000, 2, 0.0);
    if (rc == 0)
        TEST_PASS();
    else
        TEST_FAIL("rc=%d", rc);
}

static void test_stream_multi_config(void) {
    TEST_BEGIN("stream round-trip, multiple configs");
    struct {
        uint8_t sf;
        uint32_t bw;
        uint8_t cr;
        uint32_t fs;
    } cases[] = {
        {5,  125000, 1, 2500000},
        {6,  500000, 4, 2500000},
        {7,  125000, 1, 2500000},
        {9,  250000, 2, 2500000},
        {12, 125000, 4, 2500000},
    };
    bool ok = true;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const int rc = stream_roundtrip(cases[c].sf, cases[c].bw,
                                        cases[c].cr, 32, cases[c].fs);
        if (rc != 0) {
            ok = false;
            TEST_FAIL("sf%u bw%u cr%u fs%u rc=%d",
                      cases[c].sf, cases[c].bw, cases[c].cr, cases[c].fs, rc);
        }
    }
    if (ok)
        TEST_PASS();
}

static void test_stream_chunk_sizes(void) {
    TEST_BEGIN("stream round-trip with varying chunk sizes");
    /* Verify that different push chunk sizes all produce the same result.
     * This exercises the slot-boundary-crossing logic. */
    const size_t chunks[] = {1, 37, 128, 1024, 4096, 65536};
    bool ok = true;
    for (size_t ci = 0; ci < sizeof(chunks) / sizeof(chunks[0]); ci++) {
        /* Build the waveform fresh for each chunk size since the detector is
         * stateful. */
        const uint8_t sf = 7;
        const uint32_t bw = 125000;
        const uint32_t fs = 2500000;
        const lora_params_t p = lora_params(sf, bw, 1);
        uint8_t payload[32];
        test_fill_payload(payload, sizeof(payload));
        const size_t total = test_packet_samples(&p, fs, sizeof(payload));
        const size_t sps_f = (size_t)(1u << sf) * (fs / bw);
        const size_t silence = 100 * sps_f;
        const bool ldro_c = lora_ldro(&p);
        const size_t max_syms_c =
            lora_total_symbol_count(sf, 1, LORA_PAYLOAD_MAX, true, ldro_c) + 16;
        const size_t wslots = 8 + max_syms_c + 64;
        const size_t tr_slots = (wslots + 10 > total / sps_f)
            ? wslots + 10 - total / sps_f : 10;
        const size_t trailing = tr_slots * sps_f;
        const size_t full_len = silence + total + trailing;
        float *re = calloc(full_len, sizeof(float));
        float *im = calloc(full_len, sizeof(float));
        if (!re || !im) {
            free(re); free(im);
            TEST_FAIL("alloc chunk=%zu", chunks[ci]);
            return;
        }
        if (test_synth_packet(&p, fs, payload, sizeof(payload), re + silence,
                              im + silence, total) != total) {
            free(re); free(im);
            TEST_FAIL("synthesize chunk=%zu", chunks[ci]);
            return;
        }

        lora_stream_detect_t *sd = lora_stream_detect_new(&p, fs, 0);
        if (!sd) {
            free(re); free(im);
            TEST_FAIL("new chunk=%zu", chunks[ci]);
            return;
        }

        /* Push in the specified chunk size. */
        const int prc = test_stream_push_chunked(sd, re, im, full_len, chunks[ci]);
        free(re);
        free(im);
        if (prc != 0) {
            lora_stream_detect_free(sd);
            ok = false;
            TEST_FAIL("push chunk=%zu rc=%d", chunks[ci], prc);
            continue;
        }

        lora_detection_t det;
        const int pop = lora_stream_detect_pop(sd, &det);
        if (pop != 1) {
            lora_stream_detect_free(sd);
            ok = false;
            TEST_FAIL("pop chunk=%zu ret=%d", chunks[ci], pop);
            continue;
        }

        const size_t wlen_alloc = full_len / 2 + 1; /* max possible dec samples */
        float *wre = malloc(wlen_alloc * sizeof(float));
        float *wim = malloc(wlen_alloc * sizeof(float));
        const uint32_t fs_dec = lora_stream_detect_fs(sd);
        const int wrc = lora_stream_detect_window(sd, &det, wre, wim);
        lora_stream_detect_free(sd);

        lora_decode_result_t r;
        const int drc = test_stream_decode_windowed(
            wre, wim, (size_t)wrc, &det, &p, fs_dec, &r);
        free(wre);
        free(wim);

        if (drc != 0 || r.payload_len != 32
            || memcmp(r.payload, payload, 32) != 0 || !r.crc_ok) {
            ok = false;
            TEST_FAIL("decode chunk=%zu drc=%d", chunks[ci], drc);
        }
    }
    if (ok)
        TEST_PASS();
}

/* Helper for the multi-packet tests.  Builds a two-packet IQ stream,
 * pushes it through the streaming detector in chunks -- popping and
 * decoding detections as they become available (matching the real-time
 * monitor pattern where the caller drains the queue between frames).
 *
 * If `noisy_gap` is true the inter-packet gap is filled with low-level
 * Gaussian noise; otherwise it is silence. */
static void multi_packet_inner(bool noisy_gap) {
    const uint8_t sf = 7;
    const uint32_t bw = 125000;
    const uint8_t cr = 1;
    const uint32_t fs = 2500000;
    const size_t plen = 32;

    /* Payloads. */
    uint8_t pay1[32], pay2[32];
    for (size_t i = 0; i < plen; i++) pay1[i] = (uint8_t)i;
    memset(pay2, 0xFF, plen);

    /* Modulate both packets into temp buffers. */
    const lora_params_t p = lora_params(sf, bw, cr);
    const size_t mod_cap = test_packet_samples(&p, fs, plen);
    if (mod_cap == 0) {
        TEST_FAIL("mod_count"); return;
    }

    float *m1re = calloc(mod_cap, sizeof(float));
    float *m1im = calloc(mod_cap, sizeof(float));
    float *m2re = calloc(mod_cap, sizeof(float));
    float *m2im = calloc(mod_cap, sizeof(float));
    if (!m1re || !m1im || !m2re || !m2im) {
        free(m1re); free(m1im); free(m2re); free(m2im);
        TEST_FAIL("alloc mod"); return;
    }
    const size_t pkt1_n = test_synth_packet(&p, fs, pay1, plen,
                                            m1re, m1im, mod_cap);
    const size_t pkt2_n = test_synth_packet(&p, fs, pay2, plen,
                                            m2re, m2im, mod_cap);
    if (pkt1_n == 0 || pkt2_n == 0) {
        free(m1re); free(m1im); free(m2re); free(m2im);
        TEST_FAIL("synthesize"); return;
    }

    /* Stream layout:
     *   200 ms silence | packet 1 | 500 ms gap | packet 2 | trailing
     * Trailing must be long enough for the detector to emit the second
     * detection -- it waits for the full worst-case window past coarse. */
    const size_t silence_pre  = (size_t)(fs * 0.2);    /* 500,000 */
    const size_t gap          = (size_t)(fs * 0.5);     /* 1,250,000 */
    const uint32_t os = fs / bw;
    const size_t Nf = (size_t)(1u << sf);
    const size_t sps_full = Nf * os;
    const bool ldro = lora_ldro(&p);
    const size_t max_syms =
        lora_total_symbol_count(sf, cr, LORA_PAYLOAD_MAX, true, ldro) + 16;
    const size_t window_slots = 8 + max_syms + 64;
    const size_t trailing_slots = (window_slots + 10 > pkt2_n / sps_full)
        ? window_slots + 10 - pkt2_n / sps_full : 10;
    const size_t trailing = trailing_slots * sps_full;
    const size_t total = silence_pre + pkt1_n + gap + pkt2_n + trailing;

    float *re = calloc(total, sizeof(float));
    float *im = calloc(total, sizeof(float));
    if (!re || !im) {
        free(m1re); free(m1im); free(m2re); free(m2im);
        free(re); free(im);
        TEST_FAIL("alloc stream"); return;
    }

    /* Place packet 1. */
    size_t off = silence_pre;
    memcpy(re + off, m1re, pkt1_n * sizeof(float));
    memcpy(im + off, m1im, pkt1_n * sizeof(float));
    off += pkt1_n;

    /* Fill the inter-packet gap (noise or silence via calloc). */
    if (noisy_gap) {
        test_rng_t rng;
        test_rng_seed(&rng, 0x12345678u);  /* reset for determinism */
        const float amp = 0.01f;
        for (size_t i = 0; i < gap; i++) {
            float g0 = 0.0f, g1 = 0.0f;
            test_rng_gaussian_pair(&rng, &g0, &g1);
            re[off + i] = amp * g0;
            im[off + i] = amp * g1;
        }
    }
    off += gap;

    /* Place packet 2. */
    memcpy(re + off, m2re, pkt2_n * sizeof(float));
    memcpy(im + off, m2im, pkt2_n * sizeof(float));

    free(m1re); free(m1im); free(m2re); free(m2im);

    /* Create streaming detector and push in chunks, draining the detection
     * queue between chunks, as a live receiver does. */
    lora_stream_detect_t *sd = lora_stream_detect_new(&p, fs, 0);
    if (!sd) {
        free(re); free(im);
        TEST_FAIL("sd_new"); return;
    }

    const uint32_t fs_dec = lora_stream_detect_fs(sd);
    const uint32_t decim_t = (fs_dec > 0) ? fs / fs_dec : 1;
    const size_t wbuf_cap = total / decim_t + 1;
    float *wre = malloc(wbuf_cap * sizeof(float));
    float *wim = malloc(wbuf_cap * sizeof(float));
    if (!wre || !wim) {
        free(re); free(im); free(wre); free(wim);
        lora_stream_detect_free(sd);
        TEST_FAIL("alloc win"); return;
    }

    const uint8_t *expected[2] = {pay1, pay2};
    bool ok = true;
    int n_decoded = 0;
    const size_t chunk = 4096;

    for (size_t pos = 0; pos < total && ok; ) {
        size_t k = total - pos;
        if (k > chunk) k = chunk;
        if (lora_stream_detect_push(sd, re + pos, im + pos, k) != 0) {
            ok = false;
            TEST_FAIL("push"); break;
        }
        pos += k;

        /* Drain available detections after each push (real-time pattern). */
        lora_detection_t det;
        while (lora_stream_detect_pop(sd, &det) == 1 && n_decoded < 2) {
            const int wrc = lora_stream_detect_window(sd, &det, wre, wim);
            if (wrc < 0) {
                ok = false;
                TEST_FAIL("window pkt%d rc=%d", n_decoded + 1, wrc);
                break;
            }
            lora_decode_result_t r;
            const int drc = test_stream_decode_windowed(
                wre, wim, (size_t)wrc, &det, &p, fs_dec, &r);
            if (drc != 0) {
                ok = false;
                TEST_FAIL("decode pkt%d drc=%d", n_decoded + 1, drc);
                break;
            }
            if (r.payload_len != plen
                || memcmp(r.payload, expected[n_decoded], plen) != 0) {
                ok = false;
                TEST_FAIL("pkt%d payload mismatch", n_decoded + 1);
                break;
            }
            if (!r.crc_ok) {
                ok = false;
                TEST_FAIL("pkt%d crc bad", n_decoded + 1);
                break;
            }
            n_decoded++;
        }
    }

    free(re); free(im); free(wre); free(wim);

    if (ok && n_decoded != 2) {
        ok = false;
        TEST_FAIL("expected 2 decodes, got %d", n_decoded);
    }

    /* Verify no spurious third detection. */
    if (ok) {
        lora_detection_t det3;
        const int pop3 = lora_stream_detect_pop(sd, &det3);
        if (pop3 != 0) {
            ok = false;
            TEST_FAIL("unexpected 3rd detection (pop=%d)", pop3);
        }
    }

    lora_stream_detect_free(sd);
    if (ok)
        TEST_PASS();
}

/* A single corrupted preamble symbol must not stop the streaming detector.
 * The old rule required six consecutive agreeing slots, so the corrupted
 * symbol split the preamble into two short runs. */
static void test_stream_detects_one_flipped_preamble_symbol(void) {
    TEST_BEGIN("stream detector survives one flipped preamble symbol");
    const uint8_t sf = 12;
    const uint32_t bw = 500000;
    const uint8_t cr = 1;
    const uint32_t fs = 2500000;
    const size_t plen = 32;

    uint8_t payload[LORA_PAYLOAD_MAX];
    test_fill_payload(payload, plen);
    const lora_params_t p = lora_params(sf, bw, cr);
    const size_t total = test_packet_samples(&p, fs, plen);
    const size_t sps = (size_t)(1u << sf) * (fs / bw);
    const size_t silence = 100 * sps;
    const bool ldro = lora_ldro(&p);
    const size_t max_syms =
        lora_total_symbol_count(sf, cr, LORA_PAYLOAD_MAX, true, ldro) + 16;
    const size_t window_slots = 8 + max_syms + 64;
    const size_t trailing_slots = (window_slots + 10 > total / sps)
        ? window_slots + 10 - total / sps : 10;
    const size_t trailing = trailing_slots * sps;
    const size_t full_len = silence + total + trailing;

    float *re = calloc(full_len, sizeof(float));
    float *im = calloc(full_len, sizeof(float));
    if (!re || !im) {
        free(re);
        free(im);
        TEST_FAIL("alloc");
        return;
    }

    if (test_synth_packet(&p, fs, payload, plen, re + silence, im + silence,
                          total) != total) {
        free(re);
        free(im);
        TEST_FAIL("synthesize");
        return;
    }

    /* Corrupt preamble symbol 3 with the first SFD down-chirp. */
    const size_t preamble = silence;
    const size_t sfd = silence + 10 * sps;
    memcpy(re + preamble + 3 * sps, re + sfd, sps * sizeof(float));
    memcpy(im + preamble + 3 * sps, im + sfd, sps * sizeof(float));

    lora_stream_detect_t *sd = lora_stream_detect_new(&p, fs, 0);
    if (!sd) {
        free(re);
        free(im);
        TEST_FAIL("new");
        return;
    }
    const int prc = test_stream_push_chunked(sd, re, im, full_len, 4096);
    free(re);
    free(im);
    if (prc != 0) {
        lora_stream_detect_free(sd);
        TEST_FAIL("push rc=%d", prc);
        return;
    }

    lora_detection_t det;
    const int pop = lora_stream_detect_pop(sd, &det);
    lora_stream_detect_free(sd);
    if (pop == 1)
        TEST_PASS();
    else
        TEST_FAIL("pop=%d", pop);
}

/* Detections for one packet whose preamble carries ``extra`` up-chirps beyond
 * the modulator's default.  The extra chirps repeat the frame's first symbol,
 * which is itself a preamble up-chirp. */
static int count_stream_detections_pre(uint8_t sf, uint32_t bw, uint8_t cr,
                                       size_t extra);

static int count_stream_detections(uint8_t sf, uint32_t bw, uint8_t cr) {
    return count_stream_detections_pre(sf, bw, cr, 0);
}

static int count_stream_detections_pre(uint8_t sf, uint32_t bw, uint8_t cr,
                                       size_t extra) {
    const uint32_t fs = 2500000;
    const size_t plen = 32;
    uint8_t payload[LORA_PAYLOAD_MAX];
    test_fill_payload(payload, plen);
    const lora_params_t p = lora_params(sf, bw, cr);
    const size_t total = test_packet_samples(&p, fs, plen);
    if (total == 0)
        return -1;
    const size_t sps = (size_t)(1u << sf) * (fs / bw);
    const size_t silence = 100 * sps;
    const size_t max_syms =
        lora_total_symbol_count(sf, cr, LORA_PAYLOAD_MAX, true, lora_ldro(&p))
        + 16;
    const size_t window_slots = 8 + max_syms + 64;
    const size_t trailing_slots = (window_slots + 10 > total / sps)
        ? window_slots + 10 - total / sps : 10;
    const size_t lead = silence + extra * sps;
    const size_t full_len = lead + total + trailing_slots * sps;

    float *re = calloc(full_len, sizeof(float));
    float *im = calloc(full_len, sizeof(float));
    if (!re || !im) {
        free(re);
        free(im);
        return -2;
    }
    int n_det = -3;
    if (test_synth_packet(&p, fs, payload, plen, re + lead, im + lead, total)
        == total) {
        for (size_t k = 0; k < extra; k++) {
            memcpy(re + silence + k * sps, re + lead, sps * sizeof(float));
            memcpy(im + silence + k * sps, im + lead, sps * sizeof(float));
        }
        lora_stream_detect_t *sd = lora_stream_detect_new(&p, fs, 0);
        if (sd
            && test_stream_push_chunked(sd, re, im, full_len, 4096) == 0) {
            lora_detection_t det;
            n_det = 0;
            while (lora_stream_detect_pop(sd, &det) == 1)
                n_det++;
        }
        lora_stream_detect_free(sd);
    }
    free(re);
    free(im);
    return n_det;
}

/* A long, strong packet during calibration sets the one-shot energy floor at
 * half its own level.  A later packet 10 dB weaker then sits below that floor
 * and is never presented to the window vote.  The floor must follow the
 * signal down. */
static void test_stream_weak_packet_after_strong_calibration(void) {
    TEST_BEGIN("stream detects a weak packet after a strong calibration packet");
    const uint8_t sf = 7;
    const uint32_t bw = 125000;
    const uint8_t cr = 1;
    const uint32_t fs = 2500000;
    const size_t plen = 255;
    const float weak_gain = 0.31622777f;  /* -10 dB in amplitude */

    uint8_t strong_pay[LORA_PAYLOAD_MAX];
    uint8_t weak_pay[LORA_PAYLOAD_MAX];
    for (size_t i = 0; i < plen; i++) {
        strong_pay[i] = (uint8_t)i;
        weak_pay[i] = (uint8_t)(0xA5u ^ (uint8_t)i);
    }

    const lora_params_t p = lora_params(sf, bw, cr);
    const size_t sps = (size_t)(1u << sf) * (fs / bw);
    const size_t max_syms =
        lora_total_symbol_count(sf, cr, LORA_PAYLOAD_MAX, true, lora_ldro(&p))
        + 16;
    const size_t window_slots = 8 + max_syms + 64;

    const size_t pkt_cap = test_packet_samples(&p, fs, plen);
    float *sre = calloc(pkt_cap, sizeof(float));
    float *sim = calloc(pkt_cap, sizeof(float));
    float *wre_pkt = calloc(pkt_cap, sizeof(float));
    float *wim_pkt = calloc(pkt_cap, sizeof(float));
    if (!sre || !sim || !wre_pkt || !wim_pkt) {
        free(sre); free(sim); free(wre_pkt); free(wim_pkt);
        TEST_FAIL("alloc packets");
        return;
    }
    const size_t strong_n = test_synth_packet(&p, fs, strong_pay, plen,
                                             sre, sim, pkt_cap);
    const size_t weak_n = test_synth_packet(&p, fs, weak_pay, plen,
                                            wre_pkt, wim_pkt, pkt_cap);
    if (strong_n == 0 || weak_n == 0) {
        free(sre); free(sim); free(wre_pkt); free(wim_pkt);
        TEST_FAIL("synthesize packets");
        return;
    }
    for (size_t i = 0; i < weak_n; i++) {
        wre_pkt[i] *= weak_gain;
        wim_pkt[i] *= weak_gain;
    }

    /* The strong packet starts at sample 0 so it fills the 80-slot
     * calibration window.  A 255 B SF7 packet spans far more than 80 slots. */
    const size_t gap = 100 * sps;
    const size_t trailing_slots = (window_slots + 10 > weak_n / sps)
        ? window_slots + 10 - weak_n / sps : 10;
    const size_t trailing = trailing_slots * sps;
    const size_t total = strong_n + gap + weak_n + trailing;

    float *re = calloc(total, sizeof(float));
    float *im = calloc(total, sizeof(float));
    if (!re || !im) {
        free(sre); free(sim); free(wre_pkt); free(wim_pkt);
        free(re); free(im);
        TEST_FAIL("alloc stream");
        return;
    }
    memcpy(re, sre, strong_n * sizeof(float));
    memcpy(im, sim, strong_n * sizeof(float));
    size_t off = strong_n;
    /* A low-level noise gap, so the gap is not exact silence. */
    test_rng_t rng;
    test_rng_seed(&rng, 0x12345678u);
    for (size_t i = 0; i < gap; i++) {
        float g0 = 0.0f, g1 = 0.0f;
        test_rng_gaussian_pair(&rng, &g0, &g1);
        re[off + i] = 0.01f * g0;
        im[off + i] = 0.01f * g1;
    }
    off += gap;
    memcpy(re + off, wre_pkt, weak_n * sizeof(float));
    memcpy(im + off, wim_pkt, weak_n * sizeof(float));

    free(sre); free(sim); free(wre_pkt); free(wim_pkt);

    lora_stream_detect_t *sd = lora_stream_detect_new(&p, fs, 0);
    const uint32_t fs_dec = sd ? lora_stream_detect_fs(sd) : 0;
    const uint32_t decim = fs_dec ? fs / fs_dec : 1;
    const size_t wcap = total / decim + 1;
    float *wre = malloc(wcap * sizeof(float));
    float *wim = malloc(wcap * sizeof(float));
    if (!sd || !wre || !wim) {
        lora_stream_detect_free(sd);
        free(re); free(im); free(wre); free(wim);
        TEST_FAIL("init detector");
        return;
    }

    const uint8_t *expected[2] = {strong_pay, weak_pay};
    bool ok = true;
    int n_decoded = 0;
    const size_t chunk = 4096;
    for (size_t pos = 0; pos < total && ok; ) {
        size_t k = total - pos;
        if (k > chunk) k = chunk;
        if (lora_stream_detect_push(sd, re + pos, im + pos, k) != 0) {
            ok = false;
            TEST_FAIL("push");
            break;
        }
        pos += k;

        lora_detection_t det;
        while (lora_stream_detect_pop(sd, &det) == 1 && n_decoded < 2) {
            const int wrc = lora_stream_detect_window(sd, &det, wre, wim);
            if (wrc < 0) {
                ok = false;
                TEST_FAIL("window pkt%d rc=%d", n_decoded + 1, wrc);
                break;
            }
            lora_decode_result_t r;
            const int drc = test_stream_decode_windowed(
                wre, wim, (size_t)wrc, &det, &p, fs_dec, &r);
            if (drc != 0 || r.payload_len != plen
                || memcmp(r.payload, expected[n_decoded], plen) != 0
                || !r.crc_ok) {
                ok = false;
                TEST_FAIL("decode pkt%d drc=%d", n_decoded + 1, drc);
                break;
            }
            n_decoded++;
        }
    }

    free(re); free(im); free(wre); free(wim);
    lora_stream_detect_free(sd);

    if (ok && n_decoded != 2) {
        ok = false;
        TEST_FAIL("expected 2 decodes, got %d", n_decoded);
    }
    if (ok)
        TEST_PASS();
}

/* At SF5 the dechirp has only 32 bins, so a low-energy slot often lands within
 * the one-bin vote tolerance of the preamble bin.  Those slots voted and, under
 * the old first-agreeing rule, pulled the coarse start several symbols early.
 * The decoder cannot reach that far, so the packet was missed even though it
 * was captured and "detected".  A weak preamble-like prefix reproduces the
 * exact failure deterministically: the strong packet must set the coarse. */
static void test_stream_weak_prefix_pins_coarse_sf5(void) {
    TEST_BEGIN("stream SF5: weak preamble-like prefix does not bias the coarse");
    const uint8_t sf = 5;
    const uint32_t bw = 500000;
    const uint8_t cr = 4;
    const uint32_t fs = 2500000;
    const size_t plen = 32;
    const size_t n_low = 5;          /* below the 6-of-8 quorum on their own */
    const float low_gain = 0.002f;

    uint8_t payload[LORA_PAYLOAD_MAX];
    test_fill_payload(payload, plen);
    const lora_params_t p = lora_params(sf, bw, cr);

    const size_t cap = test_packet_samples(&p, fs, plen);
    float *pre = calloc(cap, sizeof(float));
    float *pim = calloc(cap, sizeof(float));
    if (!pre || !pim) {
        free(pre); free(pim);
        TEST_FAIL("alloc packet");
        return;
    }
    const size_t pn = test_synth_packet(&p, fs, payload, plen, pre, pim, cap);
    if (pn == 0) {
        free(pre); free(pim);
        TEST_FAIL("synthesize packet");
        return;
    }

    const size_t sps = (size_t)(1u << sf) * (fs / bw);
    const size_t silence = 100 * sps;
    const size_t low_len = n_low * sps;
    const size_t pkt_off = silence + low_len;
    const size_t max_syms =
        lora_total_symbol_count(sf, cr, LORA_PAYLOAD_MAX, true, lora_ldro(&p))
        + 16;
    const size_t window_slots = 8 + max_syms + 64;
    const size_t trailing_slots = (window_slots + 10 > pn / sps)
        ? window_slots + 10 - pn / sps : 10;
    const size_t trailing = trailing_slots * sps;
    const size_t total = pkt_off + pn + trailing;

    float *re = calloc(total, sizeof(float));
    float *im = calloc(total, sizeof(float));
    if (!re || !im) {
        free(pre); free(pim); free(re); free(im);
        TEST_FAIL("alloc stream");
        return;
    }
    /* The packet starts with its preamble; one symbol is a clean up-chirp. */
    for (size_t k = 0; k < n_low; k++) {
        for (size_t i = 0; i < sps; i++) {
            re[silence + k * sps + i] = low_gain * pre[i];
            im[silence + k * sps + i] = low_gain * pim[i];
        }
    }
    memcpy(re + pkt_off, pre, pn * sizeof(float));
    memcpy(im + pkt_off, pim, pn * sizeof(float));
    free(pre);
    free(pim);

    lora_stream_detect_t *sd = lora_stream_detect_new(&p, fs, 0);
    const uint32_t fs_dec = sd ? lora_stream_detect_fs(sd) : 0;
    const size_t max_win = sd ? lora_stream_detect_max_window(sd) : 0;
    float *wre = malloc(max_win * sizeof(float));
    float *wim = malloc(max_win * sizeof(float));
    if (!sd || !wre || !wim) {
        lora_stream_detect_free(sd);
        free(re); free(im); free(wre); free(wim);
        TEST_FAIL("init detector");
        return;
    }

    const int prc = test_stream_push_chunked(sd, re, im, total, 4096);
    free(re);
    free(im);
    bool ok = prc == 0;
    if (!ok)
        TEST_FAIL("push rc=%d", prc);

    lora_detection_t det;
    const int pop = ok ? lora_stream_detect_pop(sd, &det) : 0;
    if (ok && pop != 1) {
        ok = false;
        TEST_FAIL("no detection");
    }
    if (ok) {
        const long err = (long)det.coarse - (long)pkt_off;
        if (labs(err) > (long)sps) {
            ok = false;
            TEST_FAIL("coarse off by %ld slots", err / (long)sps);
        }
    }
    if (ok) {
        const int wrc = lora_stream_detect_window(sd, &det, wre, wim);
        lora_decode_result_t r;
        const int drc = (wrc > 0)
            ? test_stream_decode_windowed(wre, wim, (size_t)wrc, &det, &p,
                                          fs_dec, &r)
            : -1;
        if (drc != 0 || !r.crc_ok
            || r.payload_len != plen
            || memcmp(r.payload, payload, plen) != 0) {
            ok = false;
            TEST_FAIL("decode rc=%d", drc);
        }
    }

    free(wre);
    free(wim);
    lora_stream_detect_free(sd);
    if (ok)
        TEST_PASS();
}

/* The streaming path must handle a coherent crystal offset at the range ends,
 * over the streaming oversampling ratios the product uses (os 2, 4, 5). */
static void test_stream_crystal_offset(void) {
    TEST_BEGIN("stream round-trip at crystal range ends across streaming os");
    struct {
        uint8_t sf;
        uint32_t bw;
        uint8_t cr;
        size_t len;
        uint32_t want_os;
    } cases[] = {
        {7, 250000, 1, 32, 2},
        {7, 125000, 1, 32, 4},
        {7, 500000, 1, 32, 5},
        {12, 500000, 1, 255, 5},
    };
    static const double ppms[] = {-30.0, 30.0};
    bool ok = true;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const lora_params_t p = lora_params(cases[c].sf, cases[c].bw, cases[c].cr);
        lora_stream_detect_t *sd = lora_stream_detect_new(&p, 2500000, 0);
        const uint32_t fs_dec = sd ? lora_stream_detect_fs(sd) : 0;
        lora_stream_detect_free(sd);
        const uint32_t os = fs_dec ? fs_dec / cases[c].bw : 0;
        if (os != cases[c].want_os) {
            ok = false;
            TEST_FAIL("sf%u bw%u: streaming os %u (want %u)", cases[c].sf,
                      cases[c].bw, os, cases[c].want_os);
            continue;
        }
        for (size_t i = 0; i < sizeof(ppms) / sizeof(ppms[0]); i++) {
            const int rc = stream_roundtrip_at(
                cases[c].sf, cases[c].bw, cases[c].cr, cases[c].len, 2500000,
                100, ppms[i]);
            if (rc != 0) {
                ok = false;
                TEST_FAIL("sf%u bw%u len%zu %+.0f ppm rc=%d", cases[c].sf,
                          cases[c].bw, cases[c].len, ppms[i], rc);
            }
        }
    }
    if (ok)
        TEST_PASS();
}

static void test_stream_multi_packet(void) {
    TEST_BEGIN("stream multi-packet (silent gap)");
    multi_packet_inner(false);
}

static void test_stream_noisy_gap(void) {
    TEST_BEGIN("stream multi-packet (noisy gap)");
    multi_packet_inner(true);
}

static void test_stream_one_detection_per_packet(void) {
    TEST_BEGIN("stream detector emits one detection per packet, SF5-12");
    static const uint32_t BWS[3] = {125000, 250000, 500000};
    bool ok = true;
    for (uint8_t sf = 5; sf <= 12; sf++) {
        /* High SF at BW125 is slow to synthesize; SF7-12 is covered at the
         * fast bandwidths, where the window geometry is the same. */
        for (size_t b = (sf >= 11 ? 1 : 0); b < 3; b++) {
            const int n = count_stream_detections(sf, BWS[b], 1);
            if (n != 1) {
                ok = false;
                TEST_FAIL("sf%u bw%u: %d detections", sf, BWS[b], n);
            }
        }
    }
    if (ok)
        TEST_PASS();
}

/* The preamble may be any length (D11).  A detector that holds for a fixed
 * count after a detection fires again inside a long preamble. */
static void test_stream_one_detection_at_any_preamble_length(void) {
    TEST_BEGIN("stream detector emits one detection at preambles 8-64");
    static const size_t EXTRA[3] = {4, 8, 56};
    static const uint8_t SFS[3] = {5, 7, 9};
    bool ok = true;
    for (size_t s = 0; s < 3; s++) {
        for (size_t e = 0; e < 3; e++) {
            const int n = count_stream_detections_pre(SFS[s], 500000, 1,
                                                      EXTRA[e]);
            if (n != 1) {
                ok = false;
                TEST_FAIL("sf%u +%zu preamble: %d detections", SFS[s],
                          EXTRA[e], n);
            }
        }
    }
    if (ok)
        TEST_PASS();
}

int main(void) {
    test_stream_roundtrip_sf7_bw125();
    test_stream_packet_during_calibration();
    test_stream_multi_config();
    test_stream_chunk_sizes();
    test_stream_multi_packet();
    test_stream_noisy_gap();
    test_stream_detects_one_flipped_preamble_symbol();
    test_stream_weak_packet_after_strong_calibration();
    test_stream_weak_prefix_pins_coarse_sf5();
    test_stream_one_detection_per_packet();
    test_stream_one_detection_at_any_preamble_length();
    test_stream_crystal_offset();
    TEST_SUMMARY();
    return TEST_EXIT();
}
