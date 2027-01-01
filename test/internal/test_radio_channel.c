/* test_radio_channel.c -- channel converter passthrough and fallback rotation.
 *
 * Internal-unit test: the HAL-free channel engine exposes the converter so the
 * tests can check the zero-offset identity path and the large-period rotation
 * fallback that the public radio API cannot isolate. */

#include "radio_pluto_internal.h"
#include "test_util.h"

#include "liblora/mod.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { DEV_FS = 2500000, FALLBACK_CHUNK = PL_CHUNK };
#define FALLBACK_CHUNKS 100

static int channel_open(pl_channel_t *ch, int64_t offset, uint32_t stream_rate,
                        uint8_t sf, uint32_t bw) {
    lora_radio_channel_config_t cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.phy = lora_params(sf, bw, 1);
    cfg.center_offset_hz = offset;
    cfg.stream_rate_hz = stream_rate;
    return lora__pl_channel_init(ch, &cfg, 915000000ull, DEV_FS);
}

static void test_zero_offset_passthrough(void) {
    TEST_BEGIN("zero-offset full-rate conversion passes the input through");
    pl_channel_t ch;
    if (channel_open(&ch, 0, 2500000, 5, 125000) != LORA_RADIO_OK) {
        TEST_FAIL("channel init");
        return;
    }
    float re[16], im[16];
    for (int i = 0; i < 16; i++) {
        re[i] = (float)(i + 1);
        im[i] = -(float)i;
    }
    const float *ore = NULL, *oim = NULL;
    const size_t n = lora__pl_convert(&ch, re, im, 16, &ore, &oim);
    if (n != 16 || ore != re || oim != im) {
        TEST_FAIL("n=%zu re_same=%d im_same=%d", n, ore == re, oim == im);
    } else {
        TEST_PASS();
    }
    lora__pl_channel_release(&ch);
}

static void test_zero_offset_decimation_still_filters(void) {
    TEST_BEGIN("zero offset with decimation still runs the channel filter");
    pl_channel_t ch;
    if (channel_open(&ch, 0, 500000, 5, 125000) != LORA_RADIO_OK) {
        TEST_FAIL("channel init");
        return;
    }
    float re[100], im[100];
    for (int i = 0; i < 100; i++) {
        re[i] = (float)i;
        im[i] = -(float)i;
    }
    const float *ore = NULL, *oim = NULL;
    const size_t n = lora__pl_convert(&ch, re, im, 100, &ore, &oim);
    if (ch.decim != 5 || n != 20 || ore == re || oim == im
        || ore != ch.ch_re || oim != ch.ch_im) {
        TEST_FAIL("decim=%u n=%zu re_same=%d im_same=%d", ch.decim, n,
                  ore == re, oim == im);
    } else {
        TEST_PASS();
    }
    lora__pl_channel_release(&ch);
}

static void test_fallback_rotation_accuracy(void) {
    TEST_BEGIN("large-period rotation fallback matches the exact phasor");
    pl_channel_t ch;
    const int64_t off = 48; /* period 156250: above the table limit */
    if (channel_open(&ch, off, 2500000, 5, 125000) != LORA_RADIO_OK) {
        TEST_FAIL("channel init");
        return;
    }
    if (ch.rot_table) {
        TEST_FAIL("offset selected the table");
        lora__pl_channel_release(&ch);
        return;
    }
    float *in_re = malloc(FALLBACK_CHUNK * sizeof(float));
    float *in_im = malloc(FALLBACK_CHUNK * sizeof(float));
    if (!in_re || !in_im) {
        TEST_FAIL("alloc");
        free(in_re);
        free(in_im);
        lora__pl_channel_release(&ch);
        return;
    }
    for (int i = 0; i < FALLBACK_CHUNK; i++) {
        in_re[i] = 1.0f;
        in_im[i] = 0.0f;
    }
    bool ok = true;
    double max_err = 0.0;
    for (int chunk = 0; chunk < FALLBACK_CHUNKS && ok; chunk++) {
        const float *ore = NULL, *oim = NULL;
        const size_t n = lora__pl_convert(&ch, in_re, in_im, FALLBACK_CHUNK,
                                          &ore, &oim);
        if (n != FALLBACK_CHUNK) {
            TEST_FAIL("chunk %d n=%zu", chunk, n);
            ok = false;
            break;
        }
        for (int i = 0; i < FALLBACK_CHUNK; i++) {
            const double k = (double)((size_t)chunk * FALLBACK_CHUNK
                                      + (size_t)i);
            const double ph = -2.0 * M_PI * (double)off * k / (double)DEV_FS;
            const double er = fabs((double)ore[i] - cos(ph));
            const double ei = fabs((double)oim[i] - sin(ph));
            if (er > max_err)
                max_err = er;
            if (ei > max_err)
                max_err = ei;
        }
    }
    free(in_re);
    free(in_im);
    lora__pl_channel_release(&ch);
    if (ok && max_err > 2e-4) {
        TEST_FAIL("max error %.6g", max_err);
        ok = false;
    }
    if (ok)
        TEST_PASS();
}

typedef struct {
    lora_radio_device_t dev;
    pl_device_t dstate;
    lora_radio_rx_t rx;
    pl_channel_t ch;
} channel_fixture_t;

typedef struct {
    int calls;
    int rc; /* returned by every decode call */
} fail_dec_t;

static int fail_decode(const float *re, const float *im, size_t n,
                       const lora_detection_t *det, const lora_params_t *phy,
                       uint32_t fs_dec, uint64_t rf_hz,
                       lora_decode_result_t *out, void *ctx) {
    fail_dec_t *f = ctx;
    (void)re;
    (void)im;
    (void)n;
    (void)det;
    (void)phy;
    (void)fs_dec;
    (void)rf_hz;
    (void)out;
    f->calls++;
    return f->rc;
}

static int feed_zero(channel_fixture_t *fx, size_t ns, const float *zero) {
    for (size_t off = 0; off < ns; off += PL_CHUNK) {
        const size_t k = ns - off < PL_CHUNK ? ns - off : PL_CHUNK;
        if (lora__pl_process_chunk(&fx->dev, &fx->rx, &fx->ch, zero, zero, k)
            != LORA_RADIO_OK)
            return -1;
    }
    return 0;
}

/* Feed one packet through the inline decode path with a decoder that always
 * returns ``decode_rc``, and check whether the window counts as dropped. */
static void inline_decode_case(const char *name, int decode_rc,
                               bool want_drop) {
    TEST_BEGIN(name);
    channel_fixture_t *fx = calloc(1, sizeof *fx);
    if (!fx) {
        TEST_FAIL("alloc");
        return;
    }
    lora_radio_channel_config_t cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.phy = lora_params(5, 500000, 1);
    cfg.stream_rate_hz = 2500000;
    if (lora__pl_channel_init(&fx->ch, &cfg, 915000000ull, 2500000)
        != LORA_RADIO_OK) {
        TEST_FAIL("channel init");
        free(fx);
        return;
    }
    fx->rx.device = &fx->dev;
    fx->rx.state = &fx->ch;
    fx->dev.state = &fx->dstate;
    fail_dec_t fd = {0, decode_rc};
    fx->ch.worker.ops.decode = fail_decode;
    fx->ch.worker.ops.decode_ctx = &fd;

    uint8_t payload[16];
    for (size_t i = 0; i < sizeof payload; i++)
        payload[i] = (uint8_t)(i + 0x21);
    uint16_t syms[LORA_SYMBOLS_MAX];
    size_t n_sym = 0;
    bool ok = lora_encode_symbols(payload, sizeof payload, &cfg.phy, syms,
                                  LORA_SYMBOLS_MAX, &n_sym) == 0;
    size_t pkt_n = 0;
    float *pre = NULL, *pim = NULL;
    if (ok) {
        pkt_n = lora_modulate_sample_count(&cfg.phy, 2500000, n_sym);
        pre = calloc(pkt_n, sizeof(float));
        pim = calloc(pkt_n, sizeof(float));
        size_t got = 0;
        ok = pkt_n > 0 && pre && pim
             && lora_modulate(syms, n_sym, &cfg.phy, 2500000, pre, pim,
                              pkt_n, &got) == 0
             && got == pkt_n;
    }
    const size_t sps = (size_t)(1u << cfg.phy.sf)
                       * (2500000u / cfg.phy.bw_hz);
    const size_t lead = 100u * sps;
    const size_t win = lora_stream_detect_max_window(fx->ch.sd);
    const size_t trail = (win + 4u * PL_CHUNK) * (2500000u / fx->ch.fs_dec);
    float *zero = calloc(PL_CHUNK, sizeof(float));
    ok = ok && zero;
    if (ok && feed_zero(fx, lead, zero) != 0)
        ok = false;
    for (size_t off = 0; ok && off < pkt_n;) {
        const size_t k = pkt_n - off < PL_CHUNK ? pkt_n - off : PL_CHUNK;
        if (lora__pl_process_chunk(&fx->dev, &fx->rx, &fx->ch, pre + off,
                                   pim + off, k) != LORA_RADIO_OK)
            ok = false;
        off += k;
    }
    if (ok && feed_zero(fx, trail, zero) != 0)
        ok = false;
    const bool dropped = fx->ch.dropped > 0;
    if (!ok || fd.calls < 1 || fx->ch.detections < 1
        || dropped != want_drop) {
        TEST_FAIL("ok=%d calls=%d det=%llu dropped=%llu", ok, fd.calls,
                  (unsigned long long)fx->ch.detections,
                  (unsigned long long)fx->ch.dropped);
    } else {
        TEST_PASS();
    }
    free(zero);
    free(pre);
    free(pim);
    lora__pl_channel_release(&fx->ch);
    free(fx->dstate.rxq.v);
    free(fx);
}

static void test_inline_decode_failures_count_as_dropped(void) {
    inline_decode_case("inline decode errors count in dropped_windows", -1,
                       true);
}

static void test_inline_no_decode_is_not_dropped(void) {
    inline_decode_case("inline no-decode is not counted as dropped",
                       LORA_NO_DECODE, false);
}

int main(void) {
    printf("test_radio_channel\n");
    test_zero_offset_passthrough();
    test_zero_offset_decimation_still_filters();
    test_fallback_rotation_accuracy();
    test_inline_decode_failures_count_as_dropped();
    test_inline_no_decode_is_not_dropped();
    TEST_SUMMARY();
    return TEST_EXIT();
}
