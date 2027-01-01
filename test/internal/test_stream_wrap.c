/* test_stream_wrap.c -- the streaming detector past a 32-bit sample count.
 *
 * Internal-unit test: it uses a library-internal hook to start the stream
 * just below 2^32 samples, then streams one packet across that boundary.
 * On the Pluto, size_t is 32 bits, and a 2.5 MSPS stream reaches 2^32 in
 * under half an hour.  The detection, its window and the decode must come
 * out as they do from a stream that starts at zero. */

#include "acquire_internal.h"
#include "liblora/acquire.h"
#include "liblora/mod.h"
#include "test_util.h"

#include <stdlib.h>
#include <string.h>

#define RF_HZ 915000000u

/* Stream one packet after `silence_slots` of silence, starting the detector
 * at absolute sample `origin`.  Returns 0 when exactly one detection decodes
 * to the payload; fills its detection. */
static int stream_from(uint64_t origin, lora_detection_t *det_out,
                       uint64_t *head_out) {
    const uint8_t sf = 7;
    const uint32_t bw = 125000, fs = 500000;
    const lora_params_t p = lora_params(sf, bw, 1);
    uint8_t payload[32];
    for (size_t i = 0; i < sizeof payload; i++)
        payload[i] = (uint8_t)(0xA5 ^ i);

    uint16_t syms[LORA_PAYLOAD_MAX * 4];
    size_t n_sym = 0;
    if (lora_encode_symbols(payload, sizeof payload, &p, syms,
                            sizeof syms / sizeof syms[0], &n_sym) != 0)
        return -1;
    const size_t n_pkt = lora_modulate_sample_count(&p, fs, n_sym);
    const size_t sps = (size_t)(1u << sf) * (fs / bw);
    const size_t silence = 100 * sps;
    lora_stream_detect_t *sd = lora_stream_detect_new(&p, fs, 0);
    if (!sd)
        return -2;
    /* Trail long enough for the detector's worst-case window to arrive. */
    const size_t total = silence + n_pkt + lora_stream_detect_max_window(sd);
    float *re = calloc(total, sizeof(float));
    float *im = calloc(total, sizeof(float));
    float *wre = malloc(lora_stream_detect_max_window(sd) * sizeof(float));
    float *wim = malloc(lora_stream_detect_max_window(sd) * sizeof(float));
    int rc = -3;
    size_t n_mod = 0;
    if (!re || !im || !wre || !wim
        || lora_modulate(syms, n_sym, &p, fs, re + silence, im + silence, n_pkt,
                         &n_mod) != 0)
        goto out;

    lora__stream_detect_set_origin(sd, origin);
    rc = -4;
    if (lora_stream_detect_head(sd) != origin)
        goto out;
    for (size_t off = 0; off < total; off += 4096) {
        const size_t k = total - off < 4096 ? total - off : 4096;
        if (lora_stream_detect_push(sd, re + off, im + off, k) != 0)
            goto out;
    }
    *head_out = lora_stream_detect_head(sd);

    lora_detection_t det;
    rc = -5;
    if (lora_stream_detect_pop(sd, &det) != 1)
        goto out;
    lora_detection_t extra;
    rc = -6;
    if (lora_stream_detect_pop(sd, &extra) != 0)
        goto out;
    const int nw = lora_stream_detect_window(sd, &det, wre, wim);
    rc = -7;
    if (nw <= 0 || det.coarse < det.window_start)
        goto out;
    lora_detection_t local = det;
    local.window_start = 0;
    local.window_end = (uint64_t)nw;
    local.coarse = det.coarse - det.window_start;
    lora_decode_result_t r;
    rc = -8;
    if (lora_decode_window(wre, wim, (size_t)nw, &local, &p,
                           lora_stream_detect_fs(sd), RF_HZ, &r)
            != 0
        || !r.crc_ok || r.payload_len != sizeof payload
        || memcmp(r.payload, payload, sizeof payload) != 0)
        goto out;
    *det_out = det;
    rc = 0;
out:
    free(re);
    free(im);
    free(wre);
    free(wim);
    lora_stream_detect_free(sd);
    return rc;
}

/* The packet straddles 2^32: its detection must sit at the same offset from
 * the origin as in a stream that starts at zero. */
static void test_packet_across_2_32(void) {
    TEST_BEGIN("stream detector decodes a packet across a 2^32 sample count");
    const uint64_t sps = 128 * 4;
    /* 100 silence slots, then the packet: start 110 slots before 2^32. */
    const uint64_t origin = ((1ull << 32) / sps - 110) * sps;
    lora_detection_t d0, d1;
    uint64_t h0 = 0, h1 = 0;
    const int rc0 = stream_from(0, &d0, &h0);
    const int rc1 = stream_from(origin, &d1, &h1);
    if (rc0 != 0 || rc1 != 0) {
        TEST_FAIL("rc from zero %d, from origin %d", rc0, rc1);
        return;
    }
    if (d1.window_start >= (1ull << 32) || d1.window_end <= (1ull << 32)) {
        TEST_FAIL("window [%llu, %llu) does not straddle 2^32",
                  (unsigned long long)d1.window_start,
                  (unsigned long long)d1.window_end);
        return;
    }
    if (d1.coarse - origin != d0.coarse || d1.window_start - origin != d0.window_start
        || d1.window_end - origin != d0.window_end || d1.cfo_bin != d0.cfo_bin
        || h1 - origin != h0) {
        TEST_FAIL("offset detection differs: coarse %llu vs %llu",
                  (unsigned long long)(d1.coarse - origin),
                  (unsigned long long)d0.coarse);
        return;
    }
    TEST_PASS();
}

/* The origin hook refuses an offset that is not a whole slot, and a call
 * after samples are pushed. */
static void test_origin_hook_guards(void) {
    TEST_BEGIN("origin hook ignores misaligned and late calls");
    const lora_params_t p = lora_params(7, 125000, 1);
    lora_stream_detect_t *sd = lora_stream_detect_new(&p, 500000, 0);
    if (!sd) {
        TEST_FAIL("alloc");
        return;
    }
    lora__stream_detect_set_origin(sd, 1000);
    bool ok = lora_stream_detect_head(sd) == 0;
    float z[16] = {0};
    ok = ok && lora_stream_detect_push(sd, z, z, 16) == 0;
    const uint64_t h = lora_stream_detect_head(sd);
    lora__stream_detect_set_origin(sd, 512ull * 1000);
    ok = ok && lora_stream_detect_head(sd) == h;
    lora_stream_detect_free(sd);
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("hook changed the head");
}

int main(void) {
    printf("test_stream_wrap\n");
    test_packet_across_2_32();
    test_origin_hook_guards();
    TEST_SUMMARY();
    return TEST_EXIT();
}
