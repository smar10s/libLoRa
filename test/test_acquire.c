/* test_acquire.c -- coherent receiver round-trips, clock, drift, and packets.
 *
 * The first gate is a modulate -> acquire -> decode round-trip on clean
 * self-generated waveforms (the encoder and modulator are already gated), which
 * exercises preamble detection, alignment, CFO/timing search and the symbol
 * chain without needing capture files.  The split-decoder, window, sync, and
 * metadata tests live in test_acquire_decode.c. */

#include "liblora/acquire.h"
#include "liblora/mod.h"
#include "test_util.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Nominal carrier for synthesized frames. */
#define RF_HZ 915000000u

/* Modulate a sequential (or discriminative short) payload and decode it back
 * through acquisition.  ``cfo_hz`` adds a complex frequency offset.
 * ``clock_ppm`` also runs the sender's sample clock fast by that much. */
static int roundtrip_full(uint8_t sf, uint32_t bw_hz, uint8_t cr, size_t len,
                          uint32_t fs, double cfo_hz, uint32_t fs_declared,
                          double clock_ppm, double drift_hz, bool *tracked,
                          lora_decode_result_t *out_result) {
    uint8_t payload[LORA_PAYLOAD_MAX];
    test_fill_payload(payload, len);

    const lora_params_t p = lora_params(sf, bw_hz, cr);
    /* Leading and trailing silence, as a real capture has.  Without the lead a
     * clock-compressed frame at sample 0 has no room for the ten-symbol
     * preamble anchor and the geometry guard correctly rejects it. */
    const uint32_t os = fs / bw_hz;
    const size_t slot = 20 * (size_t)(1u << sf) * os;
    float *re = NULL, *im = NULL;
    size_t n = 0;
    if (test_synth_padded(&p, fs, payload, len, slot, slot, &re, &im, &n)
        != 0)
        return -2;
    if (clock_ppm != 0.0
        && test_compress_clock(re, im, n, clock_ppm * 1e-6) != 0) {
        free(re);
        free(im);
        return -2;
    }
    if (cfo_hz != 0.0)
        test_apply_cfo(re, im, n, cfo_hz, fs);
    /* A linear carrier ramp over the packet: zero at the first sample, rising
     * to drift_hz at the last, then held.  Phase stays continuous. */
    if (drift_hz != 0.0) {
        const size_t start = slot;
        const size_t total = n - 2 * slot;
        const double dur = (double)total / (double)fs;
        for (size_t i = start; i < n; i++) {
            const double t = (double)(i - start) / (double)fs;
            const double cycles = (t < dur)
                ? 0.5 * drift_hz * t * t / dur
                : drift_hz * (t - 0.5 * dur);
            const double ph = 2.0 * M_PI * cycles;
            const float c = (float)cos(ph), s = (float)sin(ph);
            const float xr = re[i], xi = im[i];
            re[i] = xr * c - xi * s;
            im[i] = xr * s + xi * c;
        }
    }

    lora_decode_result_t r;
    const int rc = lora_decode_iq(re, im, n, &p, fs_declared, RF_HZ, &r,
                                  1);
    free(re);
    free(im);
    if (rc != 1)
        return -4;
    if (r.payload_len != len || memcmp(r.payload, payload, len) != 0)
        return -5;
    if (!r.crc_ok)
        return -6;
    if (tracked)
        *tracked = r.tracked;
    if (out_result)
        *out_result = r;
    return 0;
}

static int roundtrip_clock(uint8_t sf, uint32_t bw_hz, uint8_t cr, size_t len,
                           uint32_t fs, double cfo_hz, uint32_t fs_declared,
                           double clock_ppm) {
    return roundtrip_full(sf, bw_hz, cr, len, fs, cfo_hz, fs_declared, clock_ppm,
                          0.0, NULL, NULL);
}

static int roundtrip_at(uint8_t sf, uint32_t bw_hz, uint8_t cr, size_t len,
                        uint32_t fs, double cfo_hz, uint32_t fs_declared) {
    return roundtrip_clock(sf, bw_hz, cr, len, fs, cfo_hz, fs_declared, 0.0);
}

static int roundtrip(uint8_t sf, uint32_t bw_hz, uint8_t cr, size_t len,
                     uint32_t fs, double cfo_hz) {
    return roundtrip_at(sf, bw_hz, cr, len, fs, cfo_hz, fs);
}

/* A real crystal offset: carrier and sample clock off by the same ppm. */
static int roundtrip_crystal(uint8_t sf, uint32_t bw_hz, uint8_t cr, size_t len,
                             double ppm) {
    const uint32_t fs = bw_hz * 8;
    return roundtrip_clock(sf, bw_hz, cr, len, fs, ppm * 1e-6 * RF_HZ, fs, ppm);
}

/* SX1261/2 drift allowance: BW/(3*2^SF) over a packet, 16x with LDRO. */
static double drift_bound_hz(uint8_t sf, uint32_t bw_hz) {
    double bound = (double)bw_hz / (3.0 * (double)(1u << sf));
    if ((sf == 11 && bw_hz == 125000)
        || (sf == 12 && (bw_hz == 125000 || bw_hz == 250000)))
        bound *= 16.0;
    return bound;
}

static int roundtrip_drift(uint8_t sf, uint32_t bw_hz, uint8_t cr, size_t len,
                           double factor, bool *tracked) {
    const uint32_t fs = bw_hz * 8;
    return roundtrip_full(sf, bw_hz, cr, len, fs, 0.0, fs, 0.0,
                          drift_bound_hz(sf, bw_hz) * factor, tracked, NULL);
}

/* A corrected radio clock reports a rate a hair off nominal.  It is still a
 * whole multiple of BW to within the clock tolerance, so it must decode. */
static void test_rate_near_nominal_decodes(void) {
    TEST_BEGIN("decode when the declared rate is 1 Hz off 2.5 MSPS");
    static const uint32_t BWS[3] = {125000, 250000, 500000};
    static const uint32_t RATES[2] = {2499999, 2500001};
    bool ok = true;
    for (size_t b = 0; b < 3; b++) {
        for (size_t k = 0; k < 2; k++) {
            const int rc = roundtrip_at(7, BWS[b], 1, 32, 2500000, 0.0, RATES[k]);
            if (rc != 0) {
                ok = false;
                TEST_FAIL("bw%u fs=%u rc=%d", BWS[b], RATES[k], rc);
            }
        }
    }
    if (ok)
        TEST_PASS();
}

/* A rate far from any multiple of BW is a caller error, not a decode. */
static void test_non_integer_oversampling_is_rejected(void) {
    TEST_BEGIN("reject a rate that is not a whole multiple of BW");
    float re[64] = {0}, im[64] = {0};
    const lora_params_t p = lora_params(7, 125000, 1);
    lora_decode_result_t r;
    const int rc =
        lora_decode_iq(re, im, 64, &p, 2437500, RF_HZ, &r, 1); /* os = 19.5 */
    if (rc < 0)
        TEST_PASS();
    else
        TEST_FAIL("rc=%d (want negative)", rc);
}

/* The snapped rate is (uint32_t)os * bw.  Rates near UINT32_MAX round to an
 * os whose product wraps in 32 bits, which used to pass validation and reach
 * the decoders with os=0.  Every entry point must reject them. */
static void test_rate_snap_overflow_is_rejected(void) {
    TEST_BEGIN("rate snapping rejects overflow at UINT32_MAX, all BWs");
    static const uint32_t BWS[3] = {125000, 250000, 500000};
    static const uint32_t RATES[3] = {UINT32_MAX, UINT32_MAX - 1, UINT32_MAX - 2};
    float re[8] = {0}, im[8] = {0};
    bool ok = true;
    for (size_t b = 0; b < 3; b++) {
        const lora_params_t p = lora_params(7, BWS[b], 1);
        for (size_t r = 0; r < 3; r++) {
            const uint32_t fs = RATES[r];
            lora_detection_t det;
            lora_decode_result_t out;
            const int d = lora_detect(re, im, 8, &p, fs, &det, 1);
            const int iq =
                lora_decode_iq(re, im, 8, &p, fs, RF_HZ, &out, 1);
            lora_detection_t fake = {0};
            fake.window_start = 0;
            fake.window_end = 8;
            fake.coarse = 0;
            const int w =
                lora_decode_window(re, im, 8, &fake, &p, fs, RF_HZ, &out);
            lora_stream_detect_t *sd = lora_stream_detect_new(&p, fs, 0);
            if (d != LORA_ERR_INVAL || iq != LORA_ERR_INVAL
                || w != LORA_ERR_INVAL || sd != NULL) {
                ok = false;
                TEST_FAIL("bw%u fs=%u: detect=%d iq=%d window=%d stream=%p",
                          BWS[b], fs, d, iq, w, (void *)sd);
            }
            lora_stream_detect_free(sd);
        }
    }
    if (ok)
        TEST_PASS();
}

/* A sample count near SIZE_MAX must fail allocation, not wrap the decimated
 * output size into a tiny buffer and walk past the caller's samples. */
static void test_huge_sample_count_is_rejected(void) {
    TEST_BEGIN("huge sample counts fail without size overflow");
    float re[8] = {0}, im[8] = {0};
    const lora_params_t p = lora_params(7, 125000, 1);
    lora_detection_t dets[4];
    lora_decode_result_t out;
    const int d = lora_detect(re, im, SIZE_MAX, &p, 2500000, dets, 4);
    const int iq =
        lora_decode_iq(re, im, SIZE_MAX, &p, 2500000, RF_HZ, &out, 1);
    if ((d == LORA_ERR_NOMEM || d == LORA_ERR_INVAL)
        && (iq == LORA_ERR_NOMEM || iq == LORA_ERR_INVAL))
        TEST_PASS();
    else
        TEST_FAIL("detect=%d decode_iq=%d (want NOMEM or INVAL)", d, iq);
}

/* The tuned carrier is a required input; zero is a caller error. */
static void test_zero_carrier_is_rejected(void) {
    TEST_BEGIN("reject a zero RF carrier frequency");
    float re[64] = {0}, im[64] = {0};
    const lora_params_t p = lora_params(7, 125000, 1);
    lora_decode_result_t r;
    const int rc = lora_decode_iq(re, im, 64, &p, 2500000, 0, &r, 1);
    if (rc < 0)
        TEST_PASS();
    else
        TEST_FAIL("rc=%d (want negative)", rc);
}

static void test_empty_sync_set_is_rejected(void) {
    TEST_BEGIN("detector entry points reject an empty sync set");
    float re[64] = {0}, im[64] = {0};
    lora_params_t p = lora_params(7, 125000, 1);
    memset(p.sync_accept, 0, sizeof p.sync_accept);
    lora_detection_t det;
    const int rc = lora_detect(re, im, 2, &p, 2500000, &det, 1);
    lora_stream_detect_t *sd = lora_stream_detect_new(&p, 2500000, 0);
    if (rc < 0 && sd == NULL)
        TEST_PASS();
    else {
        lora_stream_detect_free(sd);
        TEST_FAIL("detect=%d stream=%p", rc, (void *)sd);
    }
}

static void test_roundtrip_all_configs(void) {
    TEST_BEGIN("acquire round-trip, all SF/BW/CR @ 32 B (fs = 8*BW)");
    static const uint32_t BWS[3] = {125000, 250000, 500000};
    bool ok = true;
    for (uint8_t sf = 5; sf <= 12; sf++) {
        for (size_t b = 0; b < 3; b++) {
            for (uint8_t cr = 1; cr <= 4; cr++) {
                const int rc = roundtrip(sf, BWS[b], cr, 32, BWS[b] * 8, 0.0);
                if (rc != 0) {
                    ok = false;
                    TEST_FAIL("sf%u bw%u cr%u rc=%d", sf, BWS[b], cr, rc);
                }
            }
        }
    }
    if (ok)
        TEST_PASS();
}

static void test_roundtrip_25msps(void) {
    TEST_BEGIN("acquire round-trip @ 2.5 MSPS (representative)");
    struct {
        uint8_t sf;
        uint32_t bw;
        uint8_t cr;
    } cases[] = {
        {7, 125000, 1}, {7, 250000, 4}, {9, 500000, 2},
        {12, 125000, 2}, {12, 500000, 4},
    };
    bool ok = true;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const int rc = roundtrip(cases[c].sf, cases[c].bw, cases[c].cr, 32, 2500000, 0.0);
        if (rc != 0) {
            ok = false;
            TEST_FAIL("sf%u bw%u cr%u rc=%d", cases[c].sf, cases[c].bw, cases[c].cr, rc);
        }
    }
    if (ok)
        TEST_PASS();
}

static void test_roundtrip_lengths(void) {
    TEST_BEGIN("acquire round-trip, lengths 1/2/255 incl. LDRO");
    struct {
        uint8_t sf;
        uint32_t bw;
        uint8_t cr;
        size_t len;
    } cases[] = {
        {7, 125000, 1, 1},   {7, 125000, 1, 2},   {9, 250000, 4, 1},
        {9, 250000, 4, 2},   {12, 125000, 2, 1},  {12, 125000, 2, 2},
        {7, 125000, 1, 255}, {7, 125000, 4, 255}, {11, 125000, 4, 255},
        {12, 125000, 4, 255}, {12, 250000, 4, 255},
    };
    bool ok = true;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const int rc = roundtrip(cases[c].sf, cases[c].bw, cases[c].cr, cases[c].len,
                                 cases[c].bw * 8, 0.0);
        if (rc != 0) {
            ok = false;
            TEST_FAIL("sf%u bw%u cr%u len%zu rc=%d", cases[c].sf, cases[c].bw,
                      cases[c].cr, cases[c].len, rc);
        }
    }
    if (ok)
        TEST_PASS();
}

static void test_silence_miss_is_bounded(void) {
    TEST_BEGIN("acquire miss on noise is bounded (returns 0)");
    /* A passive receiver never ACKs, so a false lock must not run an
     * unbounded search.  Noise has no preamble, so the detector emits no
     * candidate and the decoder does nothing. */
    const lora_params_t p = lora_params(7, 125000, 1);
    const uint32_t fs = 125000 * 8;
    const size_t n = 20 * (size_t)(1u << 7) * (fs / 125000);
    float *re = malloc(n * sizeof(float));
    float *im = malloc(n * sizeof(float));
    if (!re || !im) {
        free(re);
        free(im);
        TEST_FAIL("alloc");
        return;
    }
    test_rng_t rng;
    test_rng_seed(&rng, 12345u);
    for (size_t i = 0; i < n; i++) {
        re[i] = (float)(int)((test_rng_next(&rng) >> 16) & 0x7fffu) - 16384.0f;
        im[i] = (float)(int)((test_rng_next(&rng) >> 16) & 0x7fffu) - 16384.0f;
    }
    lora_decode_result_t r;
    const int rc = lora_decode_iq(re, im, n, &p, fs, RF_HZ, &r, 1);
    free(re);
    free(im);
    if (rc == 0)
        TEST_PASS();
    else
        TEST_FAIL("expected 0 (no decode), got %d", rc);
}

/* The full receiver decodes under large offsets, in both forms they occur.
 *
 * A free-running crystal moves carrier and clock together; the receiver
 * predicts the clock from the carrier.  A detuned lab generator, or a receiver
 * tuned beside the channel, moves only the carrier.  The prediction is then
 * wrong, and the zero-clock fallback must still decode it. */
static void test_full_receiver_decodes_large_cfo(void) {
    TEST_BEGIN("full receiver decodes large crystal and carrier-only offsets");
    const int clean = roundtrip(7, 125000, 1, 32, 125000 * 8, 0.0);
    const int carrier_only = roundtrip(12, 500000, 4, 32, 500000 * 8, -20000.0);
    int crystal[4];
    const double ppm[4] = {-30.0, -17.5, 17.5, 30.0};
    int crystal_ok = 1;
    for (int i = 0; i < 4; i++) {
        crystal[i] = roundtrip_crystal(12, 500000, 4, 255, ppm[i]);
        if (crystal[i] != 0)
            crystal_ok = 0;
    }
    if (clean == 0 && carrier_only == 0 && crystal_ok)
        TEST_PASS();
    else
        TEST_FAIL("clean rc=%d, carrier-only rc=%d, crystal -30/-17.5/+17.5/+30 "
                  "ppm rc=%d/%d/%d/%d (want all 0)", clean, carrier_only,
                  crystal[0], crystal[1], crystal[2], crystal[3]);
}

/* Batch clock stress: the batch receiver path must decode a coherent crystal
 * offset over both payload lengths and the oversampling ratios the product
 * uses.  Eleven representative configs, seven ppm points at os=8, and +/-30 ppm
 * at 2.5 MSPS and os=5.  This pins the 121-case batch matrix; the streaming
 * path's crystal coverage lives in test_stream.c. */
static void test_clock_stress_matrix(void) {
    TEST_BEGIN("batch clock stress: 121 cases across configs, ppm, and os");
    static const struct {
        uint8_t sf;
        uint32_t bw;
        uint8_t cr;
        size_t len;
    } cfgs[] = {
        {5, 125000, 1, 32},  {6, 500000, 1, 32},  {7, 125000, 1, 32},
        {9, 250000, 1, 32},  {11, 500000, 1, 32}, {12, 500000, 1, 32},
        {5, 500000, 1, 255}, {6, 125000, 1, 255}, {7, 500000, 4, 255},
        {12, 250000, 2, 255}, {12, 500000, 4, 255},
    };
    static const double ppms[] = {-30.0, -17.5, -10.0, 0.0,
                                  10.0,  17.5,  30.0};
    int total = 0, bad = 0;
    for (size_t c = 0; c < sizeof(cfgs) / sizeof(cfgs[0]); c++) {
        for (size_t i = 0; i < sizeof(ppms) / sizeof(ppms[0]); i++) {
            const double ppm = ppms[i];
            const uint32_t fs = cfgs[c].bw * 8;
            const int rc = roundtrip_clock(
                cfgs[c].sf, cfgs[c].bw, cfgs[c].cr, cfgs[c].len, fs,
                ppm * 1e-6 * RF_HZ, fs, ppm);
            total++;
            if (rc != 0) {
                bad++;
                TEST_FAIL("os8 sf%u bw%u cr%u len%zu %+.1f ppm rc=%d",
                          cfgs[c].sf, cfgs[c].bw, cfgs[c].cr, cfgs[c].len,
                          ppm, rc);
            }
        }
        for (int j = 0; j < 2; j++) {
            const double ppm = j ? 30.0 : -30.0;
            const uint32_t rates[2] = {2500000, cfgs[c].bw * 5};
            for (int q = 0; q < 2; q++) {
                const uint32_t fs = rates[q];
                const int rc = roundtrip_clock(
                    cfgs[c].sf, cfgs[c].bw, cfgs[c].cr, cfgs[c].len, fs,
                    ppm * 1e-6 * RF_HZ, fs, ppm);
                total++;
                if (rc != 0) {
                    bad++;
                    TEST_FAIL("%s sf%u bw%u cr%u len%zu %+.1f ppm rc=%d",
                              q ? "os5" : "2.5MSPS", cfgs[c].sf, cfgs[c].bw,
                              cfgs[c].cr, cfgs[c].len, ppm, rc);
                }
            }
        }
    }
    if (total != 121 || bad != 0)
        TEST_FAIL("matrix size %d (want 121), failures %d", total, bad);
    else
        TEST_PASS();
}

/* A linear carrier ramp at the datasheet bound.  The preamble-only estimate
 * cannot hold the tail of an LDRO packet, so the per-symbol tracker must
 * produce the decode and report itself. */
static void test_linear_drift_bound(void) {
    TEST_BEGIN("full receiver decodes at the drift bound (tracker)");
    struct {
        uint8_t sf;
        uint32_t bw;
        uint8_t cr;
        size_t len;
        bool ldro;
    } cases[] = {
        {11, 125000, 1, 32, true},  {12, 125000, 1, 32, true},
        {12, 250000, 1, 32, true},  {11, 125000, 4, 255, true},
        {12, 125000, 4, 255, true}, {12, 250000, 4, 255, true},
        {12, 500000, 1, 32, false},
    };
    bool ok = true;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        bool tracked = false;
        const int rc = roundtrip_drift(cases[c].sf, cases[c].bw, cases[c].cr,
                                       cases[c].len, 1.0, &tracked);
        if (rc != 0) {
            ok = false;
            TEST_FAIL("sf%u bw%u cr%u len%zu rc=%d", cases[c].sf, cases[c].bw,
                      cases[c].cr, cases[c].len, rc);
        } else if (cases[c].ldro && !tracked) {
            ok = false;
            TEST_FAIL("sf%u bw%u len%zu decoded without the tracker",
                      cases[c].sf, cases[c].bw, cases[c].len);
        }
    }
    if (ok)
        TEST_PASS();
}

/* A slow drift that stays under one bin and crosses an edge late: the
 * per-symbol correction must follow each symbol's fractional residual and
 * cover the longer LDRO payload range. */
static void test_slow_drift_through_bin_edge(void) {
    TEST_BEGIN("slow drift through a bin edge decodes via the tracker");
    const uint8_t sf = 12;
    const uint32_t bw_hz = 125000;
    const size_t len = 255;
    const uint32_t fs = bw_hz * 8;
    const double bin_hz = (double)bw_hz / (double)(1u << sf);
    bool tracked = false;
    lora_decode_result_t r;
    memset(&r, 0, sizeof(r));
    const int rc = roundtrip_full(sf, bw_hz, 1, len, fs, 0.0, fs, 0.0,
                                  -0.6 * bin_hz, &tracked, &r);
    if (rc == 0 && tracked && r.tracked && r.drift_bins != 0
        && r.payload_len == len && r.crc_ok)
        TEST_PASS();
    else
        TEST_FAIL("rc=%d tracked=%d field=%d drift_bins=%d crc=%d", rc,
                  tracked, r.tracked, r.drift_bins, r.crc_ok);
}

/* Two packets in one capture decode in time order, and a caller-sized to one
 * gets the first. */
static void test_batch_decodes_all_packets(void) {
    TEST_BEGIN("batch decode returns every packet in time order");
    const uint8_t sf = 7;
    const uint32_t bw_hz = 125000, fs = bw_hz * 8;
    const lora_params_t p = lora_params(sf, bw_hz, 1);
    uint8_t first[32], second[32];
    for (size_t i = 0; i < 32; i++) {
        first[i] = (uint8_t)i;
        second[i] = (uint8_t)(0xA0 + i);
    }
    const size_t sps = (size_t)(1u << sf) * (fs / bw_hz);
    const size_t gap = 12 * sps;
    const size_t lead = 20 * sps, trail = 20 * sps;
    const size_t total = test_packet_samples(&p, fs, sizeof(first));
    const size_t off2 = lead + total + gap;
    const size_t n = off2 + total + trail;
    float *re = calloc(n, sizeof(float));
    float *im = calloc(n, sizeof(float));
    if (!re || !im) {
        free(re);
        free(im);
        TEST_FAIL("alloc");
        return;
    }
    if (test_synth_packet(&p, fs, first, sizeof(first), re + lead, im + lead,
                          n - lead) != total
        || test_synth_packet(&p, fs, second, sizeof(second), re + off2,
                             im + off2, n - off2) != total) {
        free(re);
        free(im);
        TEST_FAIL("synthesize");
        return;
    }
    lora_decode_result_t out[2];
    const int count = lora_decode_iq(re, im, n, &p, fs, RF_HZ, out, 2);
    bool ok = count == 2;
    if (ok) {
        ok = out[0].crc_ok && out[0].payload_len == sizeof(first)
             && memcmp(out[0].payload, first, sizeof(first)) == 0
             && out[1].crc_ok && out[1].payload_len == sizeof(second)
             && memcmp(out[1].payload, second, sizeof(second)) == 0;
    }
    lora_decode_result_t one;
    const int c1 = lora_decode_iq(re, im, n, &p, fs, RF_HZ, &one, 1);
    ok = ok && c1 == 1 && one.crc_ok
         && one.payload_len == sizeof(first)
         && memcmp(one.payload, first, sizeof(first)) == 0;
    free(re);
    free(im);
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("count=%d c1=%d first_ok=%d", count, c1,
                  out[0].crc_ok && out[0].payload_len == sizeof(first)
                      && memcmp(out[0].payload, first, sizeof(first)) == 0);
}

/* Noise preamble locks in one longest-packet span use that span's budget and
 * cannot starve a real packet in the next span. */
static void test_candidate_cap_is_per_span(void) {
    TEST_BEGIN("noise preamble locks do not starve a later packet");
    const uint8_t sf = 5, cr = 1;
    const uint32_t bw_hz = 500000, fs = 2500000;
    const uint32_t N = 1u << sf, os = fs / bw_hz;
    const size_t sps = (size_t)N * os;
    const lora_params_t p = lora_params(sf, bw_hz, cr);
    const size_t max_syms =
        lora_total_symbol_count(sf, 4, 255, true, true) + 16;
    const size_t span = max_syms * sps;
    uint8_t payload[16];
    test_fill_payload(payload, sizeof(payload));
    const size_t total = test_packet_samples(&p, fs, sizeof(payload));
    const size_t base = span + 20 * sps;
    const size_t n = base + total + 8 * sps;
    float *re = calloc(n, sizeof(float));
    float *im = calloc(n, sizeof(float));
    if (!re || !im) {
        free(re);
        free(im);
        TEST_FAIL("alloc");
        return;
    }
    for (int k = 0; k < 9; k++) {
        const size_t start = (size_t)k * 18 * sps;
        const uint32_t symbol = (uint32_t)((3 * k + 1) % (int)N);
        for (int j = 0; j < 8; j++)
            test_fill_upchirp(re + start + (size_t)j * sps,
                              im + start + (size_t)j * sps, N, os, symbol);
    }
    if (test_synth_packet(&p, fs, payload, sizeof(payload), re + base, im + base,
                          n - base) != total) {
        free(re);
        free(im);
        TEST_FAIL("synthesize");
        return;
    }
    lora_detection_t dets[16];
    const int nd = lora_detect(re, im, n, &p, fs, dets, 16);
    bool found = false;
    for (int i = 0; i < nd; i++)
        if (dets[i].coarse == base)
            found = true;
    lora_decode_result_t out[4];
    const int count = lora_decode_iq(re, im, n, &p, fs, RF_HZ, out, 4);
    size_t n_dec = 0;
    bool payload_ok = false;
    for (int i = 0; i < count; i++) {
        if (!out[i].crc_ok)
            continue;
        n_dec++;
        if (out[i].payload_len == sizeof(payload)
            && memcmp(out[i].payload, payload, sizeof(payload)) == 0)
            payload_ok = true;
    }
    const bool ok = nd == 9 && found && n_dec == 1 && payload_ok;
    free(re);
    free(im);
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("nd=%d found=%d count=%d n_dec=%zu payload_ok=%d", nd,
                  found, count, n_dec, payload_ok);
}

int main(void) {
    test_roundtrip_all_configs();
    test_roundtrip_25msps();
    test_rate_near_nominal_decodes();
    test_rate_snap_overflow_is_rejected();
    test_huge_sample_count_is_rejected();
    test_non_integer_oversampling_is_rejected();
    test_empty_sync_set_is_rejected();
    test_zero_carrier_is_rejected();
    test_roundtrip_lengths();
    test_full_receiver_decodes_large_cfo();
    test_clock_stress_matrix();
    test_linear_drift_bound();
    test_slow_drift_through_bin_edge();
    test_batch_decodes_all_packets();
    test_candidate_cap_is_per_span();
    test_silence_miss_is_bounded();
    TEST_SUMMARY();
    return TEST_EXIT();
}
