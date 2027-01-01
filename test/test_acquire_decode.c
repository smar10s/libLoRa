/* test_acquire_decode.c -- split decoder, windows, sync, and metadata.
 *
 * The full receiver round-trips live in test_acquire.c.  These tests drive
 * lora_detect and lora_decode_window directly, plus frame fields the full path
 * reports. */

#include "liblora/acquire.h"
#include "liblora/mod.h"
#include "test_util.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Nominal carrier for synthesized frames. */
#define RF_HZ 915000000u

/* Modulate a payload and decode it back through the detector/decoder split.
 *
 * A carrier-only offset predicts a clock ratio that is not there, so the
 * predicted decode fails and the zero retry decodes it.  This exercises the
 * D8 fallback on the split path. */
static int roundtrip_window(uint8_t sf, uint32_t bw_hz, uint8_t cr, size_t len,
                            uint32_t fs, double cfo_hz) {
    uint8_t payload[LORA_PAYLOAD_MAX];
    test_fill_payload(payload, len);

    const lora_params_t p = lora_params(sf, bw_hz, cr);
    const uint32_t os = fs / bw_hz;
    const size_t pad = 20 * (size_t)(1u << sf) * os;
    float *re = NULL, *im = NULL;
    size_t n = 0;
    if (test_synth_padded(&p, fs, payload, len, 0, pad, &re, &im, &n) != 0)
        return -2;
    test_apply_cfo(re, im, n, cfo_hz, fs);

    lora_detection_t dets[8];
    const int nd = lora_detect(re, im, n, &p, fs, dets, 8);
    int rc = -4;
    lora_decode_result_t r;
    memset(&r, 0, sizeof(r));
    if (nd >= 1)
        rc = lora_decode_window(re, im, n, &dets[0], &p, fs, RF_HZ, &r);
    free(re);
    free(im);
    if (nd < 1)
        return -7;
    if (rc != 0)
        return -4;
    if (r.payload_len != len || memcmp(r.payload, payload, len) != 0)
        return -5;
    if (!r.crc_ok)
        return -6;
    return 0;
}

static void test_roundtrip_cfo(void) {
    TEST_BEGIN("acquire round-trip with a frequency offset (signed)");
    /* Both signs, and offsets past one bin.  An FFT bin index is unsigned, so a
     * negative offset is the case a sign error hides in -- and no golden capture
     * can catch it, because every vector was recorded at a positive
     * lo_offset_hz.  This is that coverage (D3). */
    struct {
        uint8_t sf;
        uint32_t bw;
        uint8_t cr;
        double cfo_hz;
    } cases[] = {
        {7, 125000, 1, 0.0},      {7, 125000, 1, 3000.0},
        {7, 125000, 1, -3000.0},  {7, 125000, 1, -5000.0},
        {9, 250000, 3, 8000.0},   {9, 250000, 3, -8000.0},
        {12, 500000, 4, 20000.0}, {12, 500000, 4, -20000.0},
    };
    bool ok = true;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const int rc = roundtrip_window(cases[c].sf, cases[c].bw, cases[c].cr, 32,
                                        cases[c].bw * 8, cases[c].cfo_hz);
        if (rc != 0) {
            ok = false;
            TEST_FAIL("sf%u bw%u cr%u cfo=%.0f rc=%d", cases[c].sf, cases[c].bw,
                      cases[c].cr, cases[c].cfo_hz, rc);
        }
    }
    if (ok)
        TEST_PASS();
}

static void test_detect_decode_window(void) {
    TEST_BEGIN("detector/decoder split round-trip (D6)");
    const uint8_t sf = 7;
    const uint32_t bw_hz = 125000;
    const uint8_t cr = 1;
    const uint32_t fs = bw_hz * 8;
    const size_t len = 32;
    uint8_t payload[LORA_PAYLOAD_MAX];
    test_fill_payload(payload, len);
    const lora_params_t p = lora_params(sf, bw_hz, cr);
    const uint32_t os = fs / bw_hz;
    const size_t pad = 20 * (size_t)(1u << sf) * os;
    float *re = NULL, *im = NULL;
    size_t n = 0;
    if (test_synth_padded(&p, fs, payload, len, 0, pad, &re, &im, &n) != 0) {
        TEST_FAIL("synthesize");
        return;
    }

    lora_detection_t dets[8];
    const int nd = lora_detect(re, im, n, &p, fs, dets, 8);
    lora_decode_result_t r;
    memset(&r, 0, sizeof(r));
    const int rc =
        (nd >= 1) ? lora_decode_window(re, im, n, &dets[0], &p, fs, RF_HZ, &r) : -1;
    const bool ok = (nd >= 1) && (rc == 0) && r.payload_len == len
                    && memcmp(r.payload, payload, len) == 0 && r.crc_ok;
    free(re);
    free(im);
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("nd=%d rc=%d crc=%d len=%zu", nd, rc, r.crc_ok, r.payload_len);
}

/* One preamble, one detection, at any length (D11).  The decoder measures
 * the length, reports it, and finds the packet's end.  The C modulator sends
 * the default preamble, so longer ones repeat its first up-chirp.  An SF5/6
 * frame carries twelve by default. */
static void test_any_preamble_length(void) {
    TEST_BEGIN("one detection and a decode at preambles 8-64 (D11)");
    static const uint8_t SFS[3] = {5, 7, 12};
    static const size_t PRE[4] = {8, 12, 16, 64};
    const uint32_t bw_hz = 125000, fs = 500000;
    bool ok = true;
    for (size_t si = 0; si < 3; si++) {
        const uint8_t sf = SFS[si];
        const size_t base = (sf <= 6) ? 12 : 8;
        const lora_params_t p = lora_params(sf, bw_hz, 1);
        uint8_t payload[32];
        test_fill_payload(payload, sizeof(payload));
        const size_t sps = (size_t)(1u << sf) * (fs / bw_hz);
        const size_t total = test_packet_samples(&p, fs, sizeof(payload));
        for (size_t pi = 0; pi < 4; pi++) {
            if (PRE[pi] < base)
                continue;
            const size_t extra = PRE[pi] - base;
            const size_t lead = 777;
            const size_t n = lead + extra * sps + total + 10 * sps;
            float *re = calloc(n, sizeof(float));
            float *im = calloc(n, sizeof(float));
            const size_t off = lead + extra * sps;
            if (!re || !im
                || test_synth_packet(&p, fs, payload, sizeof(payload),
                                     re + off, im + off, n - off) != total) {
                free(re);
                free(im);
                TEST_FAIL("sf%u pre%zu: synthesize", sf, PRE[pi]);
                ok = false;
                continue;
            }
            for (size_t k = 0; k < extra; k++) {
                memcpy(re + lead + k * sps, re + off, sps * sizeof(float));
                memcpy(im + lead + k * sps, im + off, sps * sizeof(float));
            }
            lora_detection_t dets[8];
            const int nd = lora_detect(re, im, n, &p, fs, dets, 8);
            lora_decode_result_t r;
            memset(&r, 0, sizeof(r));
            const int rc = (nd >= 1) ? lora_decode_window(re, im, n, &dets[0],
                                                          &p, fs, RF_HZ, &r)
                                     : -1;
            const size_t want_end = lead + extra * sps + total;
            const long end_err = (long)r.end - (long)want_end;
            free(re);
            free(im);
            if (nd != 1 || rc != 0 || memcmp(r.payload, payload, 32) != 0
                || r.preamble_len != (int)PRE[pi] || labs(end_err) > 1) {
                TEST_FAIL("sf%u pre%zu: nd=%d rc=%d pl=%d end_err=%ld", sf,
                          PRE[pi], nd, rc, r.preamble_len, end_err);
                ok = false;
            }
        }
    }
    if (ok)
        TEST_PASS();
}

/* A detection window is caller-supplied, so the decoder must reject one too
 * short to hold a frame instead of reading past it.
 *
 * The SFD search scans candidate positions between six and fourteen symbols
 * past the coarse offset, bounded by the window end.  When the window ends
 * before that range opens, the range is empty and the loop body never runs --
 * and the search used to keep its unscored initial guess and dechirp it
 * anyway, reading a whole symbol past the buffer.  A coarse offset six symbols
 * into a twelve-symbol window puts the guess exactly at the end. */
static void test_decode_window_too_short_is_rejected(void) {
    TEST_BEGIN("decode_window rejects a window too short for the SFD scan");
    const uint8_t sf = 7;
    const uint32_t bw_hz = 125000;
    const uint32_t fs = bw_hz * 8;
    const lora_params_t p = lora_params(sf, bw_hz, 1);
    const size_t sps = (size_t)(1u << sf) * (fs / bw_hz);
    const size_t n = 12 * sps;

    float *re = calloc(n, sizeof(float));
    float *im = calloc(n, sizeof(float));
    if (!re || !im) {
        free(re);
        free(im);
        TEST_FAIL("alloc");
        return;
    }
    /* Non-trivial samples: a zero buffer could be rejected for being silent
     * rather than for being short. */
    for (size_t i = 0; i < n; i++) {
        const double ph = 0.05 * (double)i;
        re[i] = (float)cos(ph);
        im[i] = (float)sin(ph);
    }

    /* Satisfies every documented precondition: inside the buffer, non-empty,
     * and coarse >= window_start. */
    lora_detection_t det;
    det.window_start = 0;
    det.window_end = n;
    det.coarse = 6 * sps;
    det.cfo_bin = 0;
    det.band_limited = false;

    lora_decode_result_t r;
    memset(&r, 0, sizeof(r));
    const int rc = lora_decode_window(re, im, n, &det, &p, fs, RF_HZ, &r);
    free(re);
    free(im);

    /* No packet is present, so a decode (0) would be a false positive. */
    if (rc != 0)
        TEST_PASS();
    else
        TEST_FAIL("expected no decode, got rc=%d", rc);
}

/* When n_samples is not a multiple of decim, ceiling division in
 * lora_detect's decimated domain used to scale window_end past n_samples.
 * Verify window_end <= n_samples and that lora_decode_window accepts the
 * detection. */
static void test_detect_odd_length_clamps_window(void) {
    TEST_BEGIN("lora_detect clamps window_end when n_samples % decim != 0");
    const uint8_t sf = 7;
    const uint32_t bw_hz = 125000;
    const uint8_t cr = 1;
    const uint32_t fs = 2500000;   /* decim = 20 */
    const size_t len = 32;

    uint8_t payload[LORA_PAYLOAD_MAX];
    test_fill_payload(payload, len);
    const lora_params_t p = lora_params(sf, bw_hz, cr);
    const uint32_t os = fs / bw_hz;
    const size_t pad = 20 * (size_t)(1u << sf) * os;
    float *re = NULL, *im = NULL;
    size_t n = 0;
    if (test_synth_padded(&p, fs, payload, len, 0, pad, &re, &im, &n) != 0) {
        TEST_FAIL("synthesize");
        return;
    }

    /* Trim to an odd length that is not a multiple of decim. */
    if (n % 20 == 0)
        n -= 1;

    lora_detection_t dets[8];
    const int nd = lora_detect(re, im, n, &p, fs, dets, 8);
    bool ok = true;
    if (nd < 1) {
        ok = false;
        TEST_FAIL("no detections (nd=%d)", nd);
    }
    for (int i = 0; i < nd; i++) {
        if (dets[i].window_end > n) {
            ok = false;
            TEST_FAIL("det[%d] window_end=%llu > n_samples=%zu",
                      i, (unsigned long long)dets[i].window_end, n);
        }
    }
    /* The clamped window must still decode. */
    lora_decode_result_t r;
    memset(&r, 0, sizeof(r));
    if (nd >= 1) {
        const int rc = lora_decode_window(re, im, n, &dets[0], &p, fs, RF_HZ, &r);
        if (rc != 0) {
            ok = false;
            TEST_FAIL("decode_window failed (rc=%d) on clamped window", rc);
        } else if (r.payload_len != len || memcmp(r.payload, payload, len) != 0) {
            ok = false;
            TEST_FAIL("payload mismatch after clamped-window decode");
        }
    }
    free(re);
    free(im);
    if (ok)
        TEST_PASS();
}

static void test_crc_off_is_opt_in(void) {
    TEST_BEGIN("CRC-off frames need explicit receiver consent");
    const uint8_t sf = 7, cr = 1;
    const uint32_t bw_hz = 125000, fs = 125000 * 8;
    const size_t len = 17;
    uint8_t payload[LORA_PAYLOAD_MAX];
    for (size_t i = 0; i < len; i++)
        payload[i] = (uint8_t)(i * 7 + 3);

    lora_params_t enc = lora_params(sf, bw_hz, cr);
    enc.has_crc = false;
    const uint32_t os = fs / bw_hz;
    const size_t pad = 20 * (size_t)(1u << sf) * os;
    float *re = NULL, *im = NULL;
    size_t n = 0;
    if (test_synth_padded(&enc, fs, payload, len, 0, pad, &re, &im, &n) != 0) {
        TEST_FAIL("synthesize");
        return;
    }

    lora_detection_t dets[8];
    const int nd = lora_detect(re, im, n, &enc, fs, dets, 8);
    bool ok = true;
    if (nd < 1) {
        ok = false;
        TEST_FAIL("no detections (nd=%d)", nd);
    }

    lora_decode_result_t r;
    lora_params_t reject = lora_params(sf, bw_hz, cr);
    reject.has_crc = false;
    if (ok) {
        memset(&r, 0, sizeof(r));
        if (lora_decode_window(re, im, n, &dets[0], &reject, fs, RF_HZ, &r)
            == 0) {
            ok = false;
            TEST_FAIL("CRC-off frame accepted without opt-in");
        }
    }

    lora_params_t allow = lora_params(sf, bw_hz, cr);

    allow.has_crc = false;

    allow.allow_crc_off = true;
    if (ok) {
        memset(&r, 0, sizeof(r));
        const int rc =
            lora_decode_window(re, im, n, &dets[0], &allow, fs, RF_HZ, &r);
        if (rc != 0) {
            ok = false;
            TEST_FAIL("opt-in decode failed (rc=%d)", rc);
        } else if (r.payload_len != len || memcmp(r.payload, payload, len) != 0) {
            ok = false;
            TEST_FAIL("payload mismatch");
        } else if (r.has_crc || r.crc_ok) {
            ok = false;
            TEST_FAIL("CRC-off result claimed verification");
        }
    }

    free(re);
    free(im);
    if (ok)
        TEST_PASS();
}

/* Modulate a 32-byte frame with sync byte ``tx_sync`` and decode it with the
 * receiver's ``rx`` params.  Returns lora_decode_iq's code; fills ``*r``. */
static int sync_roundtrip(uint8_t sf, uint8_t tx_sync, const lora_params_t *rx,
                          lora_decode_result_t *r) {
    uint8_t payload[32];
    test_fill_payload(payload, sizeof(payload));
    lora_params_t tx = lora_params(sf, rx->bw_hz, 1);
    tx.sync_word = tx_sync;
    const uint32_t fs = rx->bw_hz * 8;
    const size_t pad = 20 * (size_t)(1u << sf) * 8;
    float *re = NULL, *im = NULL;
    size_t n = 0;
    if (test_synth_padded(&tx, fs, payload, sizeof(payload), pad, pad, &re, &im,
                          &n) != 0)
        return -11;
    memset(r, 0, sizeof(*r));
    const int rc = lora_decode_iq(re, im, n, rx, fs, RF_HZ, r, 1);
    free(re);
    free(im);
    if (rc == 1 && (r->payload_len != 32 || memcmp(r->payload, payload, 32)))
        return -12;
    return rc;
}

static void test_sync_word_accept_set(void) {
    TEST_BEGIN("sync byte: named set accepts, others reject, all accepts any");
    bool ok = true;
    lora_decode_result_t r;

    /* The default accepts the private byte and reports it. */
    lora_params_t rx = lora_params(7, 125000, 1);
    int rc = sync_roundtrip(7, 0x12, &rx, &r);
    if (rc != 1 || r.sync_word != 0x12) {
        ok = false;
        TEST_FAIL("default 0x12: rc=%d sync=0x%02X", rc, r.sync_word);
    }
    /* The default rejects LoRaWAN's byte. */
    rc = sync_roundtrip(7, 0x34, &rx, &r);
    if (rc != 0) {
        ok = false;
        TEST_FAIL("default accepted 0x34: rc=%d", rc);
    }
    /* A set of three names the member that matched. */
    lora_sync_accept_add(&rx, 0x34);
    lora_sync_accept_add(&rx, 0x2B);
    rc = sync_roundtrip(7, 0x2B, &rx, &r);
    if (rc != 1 || r.sync_word != 0x2B) {
        ok = false;
        TEST_FAIL("set 0x2B: rc=%d sync=0x%02X", rc, r.sync_word);
    }
    /* Every byte accepts any. */
    lora_sync_accept_all(&rx);
    rc = sync_roundtrip(7, 0xA7, &rx, &r);
    if (rc != 1 || r.sync_word != 0xA7) {
        ok = false;
        TEST_FAIL("all 0xA7: rc=%d sync=0x%02X", rc, r.sync_word);
    }
    /* An empty set is a caller error. */
    memset(rx.sync_accept, 0, sizeof(rx.sync_accept));
    rc = sync_roundtrip(7, 0x12, &rx, &r);
    if (rc >= 0) {
        ok = false;
        TEST_FAIL("empty set: rc=%d (want negative)", rc);
    }
    if (ok)
        TEST_PASS();
}

/* A zero nibble is a bin-0 chirp, the same as a preamble symbol.  At SF5
 * nibble 4 wraps to bin 0 as well, so LoRaWAN's 0x34 is one of these.  The
 * decoder must still place the SFD and report the preamble that was sent. */
static void test_sync_word_sweep(void) {
    TEST_BEGIN("sync byte round-trip, SF5-12 x BW, incl. zero-nibble bytes");
    static const uint8_t WORDS[] = {0x12, 0x34, 0x2B, 0x00, 0x44, 0xFF};
    static const uint32_t BWS[3] = {125000, 250000, 500000};
    bool ok = true;
    for (uint8_t sf = 5; sf <= 12; sf++) {
        for (size_t b = 0; b < 3; b++) {
            for (size_t w = 0; w < sizeof(WORDS); w++) {
                lora_params_t rx = lora_params(sf, BWS[b], 1);
                memset(rx.sync_accept, 0, sizeof(rx.sync_accept));
                lora_sync_accept_add(&rx, WORDS[w]);
                lora_decode_result_t r;
                const int rc = sync_roundtrip(sf, WORDS[w], &rx, &r);
                const int want_pre = sf <= 6 ? 12 : 8;
                if (rc != 1 || r.sync_word != WORDS[w]
                    || r.preamble_len != want_pre) {
                    ok = false;
                    TEST_FAIL("sf%u bw%u 0x%02X: rc=%d sync=0x%02X pre=%d", sf,
                              BWS[b], WORDS[w], rc, r.sync_word,
                              r.preamble_len);
                }
            }
        }
    }
    if (ok)
        TEST_PASS();
}

/* At SF5 two bytes can send the same chirps.  The report names the lowest
 * accepted byte, so it is deterministic. */
static void test_sync_word_sf5_alias(void) {
    TEST_BEGIN("SF5 aliased sync bytes report the lowest member");
    lora_params_t rx = lora_params(5, 125000, 1);
    memset(rx.sync_accept, 0, sizeof(rx.sync_accept));
    lora_sync_accept_add(&rx, 0x6F);
    lora_sync_accept_add(&rx, 0x2B);
    lora_decode_result_t r;
    const int rc = sync_roundtrip(5, 0x6F, &rx, &r);
    if (rc == 1 && r.sync_word == 0x2B)
        TEST_PASS();
    else
        TEST_FAIL("rc=%d sync=0x%02X (want 0x2B)", rc, r.sync_word);
}

/* Decode metadata: SNR tracks an AWGN injection, RSSI matches the mean input
 * power over the reported frame, and the carrier offset is reported in Hz. */
static void test_decode_metadata(void) {
    TEST_BEGIN("decode metadata: SNR, RSSI, frequency offset");
    const uint8_t sf = 7, cr = 1;
    const uint32_t bw_hz = 125000, fs = bw_hz * 8;
    const size_t len = 32;
    const uint32_t N = 1u << sf, os = fs / bw_hz;
    const size_t sps = (size_t)N * os;
    uint8_t payload[LORA_PAYLOAD_MAX];
    test_fill_payload(payload, len);
    lora_params_t tx = lora_params(sf, bw_hz, cr);
    tx.preamble_len = 16;
    tx.sync_word = 0x2B;
    const size_t lead = 20 * sps, pad = 20 * sps;
    float *re = NULL, *im = NULL;
    size_t n = 0;
    if (test_synth_padded(&tx, fs, payload, len, lead, pad, &re, &im, &n)
        != 0) {
        TEST_FAIL("synthesize");
        return;
    }

    const double cfo_hz = 2000.0;
    test_apply_cfo(re, im, n, cfo_hz, fs);
    const double target_snr = 5.0;
    const double p_sig = 1.0;
    const double sigma = sqrt(p_sig * (double)os / pow(10.0, target_snr / 10.0)
                              / 2.0);
    test_rng_t rng;
    test_rng_seed(&rng, 0x12345678u);
    for (size_t i = 0; i < n; i++) {
        re[i] += (float)(sigma * test_rng_gaussian(&rng));
        im[i] += (float)(sigma * test_rng_gaussian(&rng));
    }

    lora_params_t rx = lora_params(sf, bw_hz, cr);
    lora_sync_accept_add(&rx, 0x2B);
    lora_decode_result_t r;
    memset(&r, 0, sizeof(r));
    const int rc = lora_decode_iq(re, im, n, &rx, fs, RF_HZ, &r, 1);
    bool ok = true;
    if (rc != 1 || r.payload_len != len
        || memcmp(r.payload, payload, len) != 0) {
        ok = false;
        TEST_FAIL("decode failed rc=%d", rc);
    } else {
        if (r.preamble_len != 16 || r.sync_word != 0x2B) {
            ok = false;
            TEST_FAIL("frame preamble/sync: %d/0x%02X", r.preamble_len,
                      r.sync_word);
        }
        if (fabs(r.snr_db - target_snr) > 1.5) {
            ok = false;
            TEST_FAIL("snr %.2f dB, want %.2f +/- 1.5", r.snr_db, target_snr);
        }
        double p = 0.0;
        const size_t hi = r.end < n ? r.end : n;
        for (size_t i = r.data_start; i < hi; i++)
            p += (double)re[i] * (double)re[i]
               + (double)im[i] * (double)im[i];
        const double want_rssi =
            (hi > r.data_start) ? 10.0 * log10(p / (double)(hi - r.data_start))
                                : -300.0;
        if (fabs((double)r.rssi_db - want_rssi) > 0.05) {
            ok = false;
            TEST_FAIL("rssi %.2f dB, mean frame power %.2f dB", r.rssi_db,
                      want_rssi);
        }
        if (fabs((double)r.freq_offset_hz - cfo_hz) > 25.0) {
            ok = false;
            TEST_FAIL("freq offset %.1f Hz, want %.1f", r.freq_offset_hz,
                      cfo_hz);
        }
    }
    free(re);
    free(im);
    if (ok)
        TEST_PASS();
}

/* The header-block alias score must stay reliable at the sensitivity edge.
 * A noisy SF9/CR4/255 B frame at -10 dB used to pick a half-symbol-off
 * alias after the SFD solve had placed the frame correctly; the carrier
 * then moved by N/2 bins and decode failed.  The score uses folded symbol
 * dechirp, not a full-rate product whose within-chip phase spread grows
 * with the symbol value. */
static void test_low_snr_header_alias(void) {
    TEST_BEGIN("low-SNR header alias keeps the SFD frame timing");
    const uint8_t sf = 9, cr = 4;
    const uint32_t bw = 125000, fs = 2500000;
    const size_t plen = 255;
    uint8_t payload[LORA_PAYLOAD_MAX];
    test_fill_payload(payload, plen);
    const lora_params_t p = lora_params(sf, bw, cr);
    const uint32_t os = fs / bw;
    const size_t pad = 2 * (size_t)(1u << sf) * os;
    float *re = NULL, *im = NULL;
    size_t n = 0;
    if (test_synth_padded(&p, fs, payload, plen, pad, pad, &re, &im, &n)
        != 0) {
        TEST_FAIL("synthesize");
        return;
    }
    const size_t packet_samples = test_packet_samples(&p, fs, plen);
    double p_sig = 0.0;
    for (size_t i = pad; i < pad + packet_samples; i++)
        p_sig += (double)re[i] * re[i] + (double)im[i] * im[i];
    p_sig /= (double)packet_samples;
    const double p_noise = p_sig * (double)os / pow(10.0, -10.0 / 10.0);
    const float scale = (float)sqrt(p_noise / 2.0);
    test_rng_t rng;
    test_rng_seed(&rng, 12);
    for (size_t i = 0; i < n; i++) {
        float g0, g1;
        test_rng_gaussian_pair(&rng, &g0, &g1);
        re[i] += scale * g0;
        im[i] += scale * g1;
    }
    lora_decode_result_t r;
    memset(&r, 0, sizeof(r));
    const int rc = lora_decode_iq(re, im, n, &p, fs, RF_HZ, &r, 1);
    const bool ok = rc == 1 && r.crc_ok && r.payload_len == plen
                    && memcmp(r.payload, payload, plen) == 0;
    free(re);
    free(im);
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("rc=%d crc=%d len=%zu", rc, r.crc_ok, r.payload_len);
}

/* SF5 sync chirps read on the frame's fractional grid at one sample/chip.
 * The preamble is replaced by unrelated chirps, so the carrier comes from
 * the two sync chirps alone.  Read on the integer grid their wrapped peak
 * is up to 0.7 bins off and the decode fails on the middle phases. */
static void test_covered_preamble_sf5_one_sps_phases(void) {
    TEST_BEGIN("covered SF5 preamble decodes at every one-sps phase");
    const uint8_t sf = 5;
    const uint32_t bw_hz = 125000, fs_hi = 2500000, fs = 125000;
    const uint32_t N = 1u << sf;
    const uint32_t os_hi = fs_hi / bw_hz;
    const lora_params_t p = lora_params(sf, bw_hz, 1);
    const uint8_t payload[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    static const uint16_t pre_vals[12] = {3, 7, 11, 15, 19, 23,
                                          27, 31, 5, 9, 13, 17};

    const size_t total = test_packet_samples(&p, fs_hi, sizeof(payload));
    float *xr = malloc(total * sizeof(float));
    float *xi = malloc(total * sizeof(float));
    if (!xr || !xi) {
        free(xr); free(xi);
        TEST_FAIL("alloc frame");
        return;
    }
    if (test_synth_packet(&p, fs_hi, payload, sizeof(payload), xr, xi, total)
        != total) {
        free(xr); free(xi);
        TEST_FAIL("synthesize");
        return;
    }
    for (size_t k = 0; k < 12; k++)
        test_fill_upchirp(xr + k * N * os_hi, xi + k * N * os_hi, N, os_hi,
                          pre_vals[k]);

    bool ok = true;
    int missed[32];
    int n_missed = 0;
    for (uint32_t q = 0; q < os_hi && ok; q++) {
        const size_t n_y = (total - q + os_hi - 1) / os_hi;
        const size_t lead = 40, trail = 100;
        const size_t n = lead + n_y + trail;
        float *re = calloc(n, sizeof(float));
        float *im = calloc(n, sizeof(float));
        if (!re || !im) {
            free(re); free(im);
            ok = false;
            TEST_FAIL("stage alloc");
            break;
        }
        for (size_t j = 0; j < n_y; j++) {
            re[lead + j] = xr[q + j * os_hi];
            im[lead + j] = xi[q + j * os_hi];
        }
        lora_detection_t dets[8];
        const int nd = lora_detect(re, im, n, &p, fs, dets, 8);
        bool decoded = false;
        for (int i = 0; i < nd && !decoded; i++) {
            lora_decode_result_t r;
            if (lora_decode_window(re, im, n, &dets[i], &p, fs, RF_HZ, &r) == 0
                && r.crc_ok && r.payload_len == sizeof(payload)
                && memcmp(r.payload, payload, sizeof(payload)) == 0)
                decoded = true;
        }
        if (!decoded)
            missed[n_missed++] = (int)q;
        free(re); free(im);
    }
    free(xr); free(xi);
    if (ok && n_missed > 0) {
        ok = false;
        TEST_FAIL("missed phases %d..%d (%d)", missed[0], missed[n_missed - 1],
                  n_missed);
    }
    if (ok)
        TEST_PASS();
}

int main(void) {
    test_decode_metadata();
    test_low_snr_header_alias();
    test_sync_word_accept_set();
    test_sync_word_sweep();
    test_sync_word_sf5_alias();
    test_roundtrip_cfo();
    test_detect_decode_window();
    test_any_preamble_length();
    test_decode_window_too_short_is_rejected();
    test_detect_odd_length_clamps_window();
    test_crc_off_is_opt_in();
    test_covered_preamble_sf5_one_sps_phases();
    TEST_SUMMARY();
    return TEST_EXIT();
}
