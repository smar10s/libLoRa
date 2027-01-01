/* test_detector.c -- preamble detection tolerance.
 *
 * The detector must survive one flipped preamble symbol.  The old rule
 * required six *consecutive* slots whose bins agreed, so a single bad symbol
 * split an eight-symbol preamble into two short runs and the packet was
 * missed.  This test corrupts the fourth preamble symbol with the SFD
 * down-chirp, leaving seven of eight preamble symbols intact.
 */

#include "liblora/acquire.h"
#include "test_util.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define RF_HZ 915000000u

static int build_frame(uint8_t sf, uint32_t bw_hz, uint8_t cr, size_t len,
                       uint32_t fs, size_t pad_slots, int corrupt_preamble,
                       float **out_re, float **out_im, size_t *out_n,
                       size_t *out_sps) {
    uint8_t payload[LORA_PAYLOAD_MAX];
    test_fill_payload(payload, len);

    const lora_params_t p = lora_params(sf, bw_hz, cr);
    const size_t sps = (size_t)(1u << sf) * (fs / bw_hz);
    const size_t pad = pad_slots * sps;
    float *re = NULL, *im = NULL;
    size_t n = 0;
    if (test_synth_padded(&p, fs, payload, len, pad, pad, &re, &im, &n) != 0)
        return -2;

    if (corrupt_preamble) {
        /* One corrupted preamble symbol in the middle: copy the first SFD
         * down-chirp over preamble symbol 3.  Seven preamble symbols remain. */
        const size_t sfd = pad + 10 * sps;
        memcpy(re + pad + 3 * sps, re + sfd, sps * sizeof(float));
        memcpy(im + pad + 3 * sps, im + sfd, sps * sizeof(float));
    }

    *out_re = re;
    *out_im = im;
    *out_n = n;
    *out_sps = sps;
    return 0;
}

static void test_detects_one_flipped_preamble_symbol(void) {
    TEST_BEGIN("detector survives one flipped preamble symbol");
    const uint8_t sf = 12;
    const uint32_t bw_hz = 500000;
    const uint32_t fs = 2500000;
    const size_t pad_slots = 20;

    float *re = NULL, *im = NULL;
    size_t n = 0, sps = 0;
    const int rc = build_frame(sf, bw_hz, 1, 32, fs, pad_slots, 1,
                               &re, &im, &n, &sps);
    if (rc != 0) {
        TEST_FAIL("build_frame rc=%d", rc);
        return;
    }

    const lora_params_t p = lora_params(sf, bw_hz, 1);
    lora_detection_t dets[8];
    const int nd = lora_detect(re, im, n, &p, fs, dets, 8);
    const size_t packet_start = pad_slots * sps;
    const bool covered = nd >= 1 && dets[0].window_start <= packet_start
                         && dets[0].window_end > packet_start;
    free(re);
    free(im);

    if (covered)
        TEST_PASS();
    else
        TEST_FAIL("nd=%d window_start=%llu packet_start=%zu", nd,
                  nd >= 1 ? (unsigned long long)dets[0].window_start : 0ull,
                  packet_start);
}

static void test_silence_has_no_detections(void) {
    TEST_BEGIN("detector emits nothing on exact silence");
    const uint8_t sf = 12;
    const uint32_t bw_hz = 500000;
    const uint32_t fs = 2500000;
    const size_t sps = (size_t)(1u << sf) * (fs / bw_hz);
    const size_t n = 60 * sps;
    float *re = calloc(n, sizeof(float));
    float *im = calloc(n, sizeof(float));
    if (!re || !im) {
        free(re);
        free(im);
        TEST_FAIL("alloc");
        return;
    }

    const lora_params_t p = lora_params(sf, bw_hz, 1);
    lora_detection_t dets[8];
    const int nd = lora_detect(re, im, n, &p, fs, dets, 8);
    free(re);
    free(im);

    if (nd == 0)
        TEST_PASS();
    else
        TEST_FAIL("nd=%d on silence", nd);
}

static void test_wrong_sync_word_is_rejected(void) {
    TEST_BEGIN("decoder rejects a wrong sync word");
    const uint8_t sf = 7;
    const uint32_t bw_hz = 125000;
    const uint32_t fs = 1000000;
    const size_t pad_slots = 20;

    float *re = NULL, *im = NULL;
    size_t n = 0, sps = 0;
    const int rc = build_frame(sf, bw_hz, 1, 32, fs, pad_slots, 0,
                               &re, &im, &n, &sps);
    if (rc != 0) {
        TEST_FAIL("build_frame rc=%d", rc);
        return;
    }

    /* Two valid up-chirps are not the sync word; zeros are enough to differ
     * without disturbing the SFD search that follows. */
    const size_t preamble = pad_slots * sps;
    memset(re + preamble + 8 * sps, 0, 2 * sps * sizeof(float));
    memset(im + preamble + 8 * sps, 0, 2 * sps * sizeof(float));

    const lora_params_t p = lora_params(sf, bw_hz, 1);
    lora_decode_result_t r;
    const int drc = lora_decode_iq(re, im, n, &p, fs, RF_HZ, &r, 1);
    free(re);
    free(im);

    if (drc == 0)
        TEST_PASS();
    else
        TEST_FAIL("drc=%d (want 0)", drc);
}


/* A synthetic packet with an explicit payload length.  Returns 1 on success. */
static int make_packet(const lora_params_t *p, uint32_t fs, const uint8_t *pl,
                       size_t len, float **out_re, float **out_im,
                       size_t *out_n) {
    return test_synth_padded(p, fs, pl, len, 0, 0, out_re, out_im, out_n) == 0;
}

/* Five accepted sync words turn the frame-head path off, so a detection must
 * come from the preamble path. */
static void wide_sync_set(lora_params_t *p) {
    static const uint8_t W[5] = {0x12, 0x34, 0x2B, 0x56, 0x78};
    for (int i = 0; i < 5; i++)
        lora_sync_accept_add(p, W[i]);
}

static void test_batch_detects_packet_27_db_below_the_loudest_slot(void) {
    TEST_BEGIN("batch detects a packet 27 dB below the loudest slot");
    const uint8_t sf = 7;
    const uint32_t bw_hz = 125000;
    const uint32_t fs = 2500000;
    const uint8_t cr = 1;
    lora_params_t p = lora_params(sf, bw_hz, cr);
    wide_sync_set(&p);

    uint8_t strong[255], weak[8];
    for (size_t i = 0; i < sizeof(strong); i++)
        strong[i] = (uint8_t)((i + 1) % 256);
    for (size_t i = 0; i < sizeof(weak); i++)
        weak[i] = (uint8_t)(0x3Eu + i);

    float *sr = NULL, *si = NULL, *wr = NULL, *wi = NULL;
    size_t ns = 0, nw = 0;
    if (!make_packet(&p, fs, strong, sizeof(strong), &sr, &si, &ns)
        || !make_packet(&p, fs, weak, sizeof(weak), &wr, &wi, &nw)) {
        free(sr); free(si); free(wr); free(wi);
        TEST_FAIL("make packets");
        return;
    }

    const size_t sps = (size_t)(1u << sf) * (fs / bw_hz);
    const size_t lead = 4 * sps;
    const size_t w0 = lead + ns + 10 * sps;
    const size_t n = w0 + nw + 4 * sps;
    float *re = calloc(n, sizeof(float));
    float *im = calloc(n, sizeof(float));
    bool ok = re && im;
    if (ok) {
        const float gain = (float)pow(10.0, -27.0 / 20.0);
        for (size_t i = 0; i < ns; i++) {
            re[lead + i] = sr[i];
            im[lead + i] = si[i];
        }
        for (size_t i = 0; i < nw; i++) {
            re[w0 + i] = gain * wr[i];
            im[w0 + i] = gain * wi[i];
        }
        lora_detection_t dets[8];
        const int nd = lora_detect(re, im, n, &p, fs, dets, 8);
        bool covered = false;
        for (int i = 0; i < nd; i++)
            if (dets[i].coarse + sps >= w0
                && dets[i].coarse <= w0 + 2 * sps)
                covered = true;
        if (!covered) {
            ok = false;
            TEST_FAIL("nd=%d, weak at %zu not covered", nd, w0);
        }
    } else {
        TEST_FAIL("alloc scene");
    }
    free(sr); free(si); free(wr); free(wi);
    free(re); free(im);
    if (ok)
        TEST_PASS();
}

static void test_weak_leading_chirps_do_not_move_the_coarse_start(void) {
    TEST_BEGIN("batch weak leading chirps do not move the coarse start");
    const uint8_t sf = 5;
    const uint32_t bw_hz = 125000;
    const uint32_t fs = 500000;
    const uint8_t cr = 4;
    const lora_params_t p = lora_params(sf, bw_hz, cr);

    uint8_t payload[32];
    for (size_t i = 0; i < sizeof(payload); i++)
        payload[i] = (uint8_t)i;
    float *pr = NULL, *pi = NULL;
    size_t pn = 0;
    if (!make_packet(&p, fs, payload, sizeof(payload), &pr, &pi, &pn)) {
        TEST_FAIL("make packet");
        return;
    }
    const size_t sps = (size_t)(1u << sf) * (fs / bw_hz);
    const size_t silence = 100 * sps;
    const size_t n_low = 5;
    const size_t pkt = silence + n_low * sps;
    const size_t n = pkt + pn + 200 * sps;
    float *re = calloc(n, sizeof(float));
    float *im = calloc(n, sizeof(float));
    bool ok = re && im;
    if (ok) {
        for (size_t k = 0; k < n_low; k++)
            for (size_t i = 0; i < sps; i++) {
                re[silence + k * sps + i] = 0.01f * pr[i];
                im[silence + k * sps + i] = 0.01f * pi[i];
            }
        for (size_t i = 0; i < pn; i++) {
            re[pkt + i] = pr[i];
            im[pkt + i] = pi[i];
        }
        lora_detection_t dets[8];
        const int nd = lora_detect(re, im, n, &p, fs, dets, 8);
        bool aligned = false;
        for (int i = 0; i < nd; i++)
            if (dets[i].coarse + sps >= pkt && dets[i].coarse <= pkt + sps)
                aligned = true;
        if (!aligned) {
            ok = false;
            long first = nd > 0 ? (long)dets[0].coarse - (long)pkt : 0;
            TEST_FAIL("nd=%d first-pkt=%ld", nd, first);
        }
    } else {
        TEST_FAIL("alloc scene");
    }
    free(pr); free(pi);
    free(re); free(im);
    if (ok)
        TEST_PASS();
}

int main(void) {
    test_detects_one_flipped_preamble_symbol();
    test_silence_has_no_detections();
    test_wrong_sync_word_is_rejected();
    test_batch_detects_packet_27_db_below_the_loudest_slot();
    test_weak_leading_chirps_do_not_move_the_coarse_start();
    TEST_SUMMARY();
    return TEST_EXIT();
}
