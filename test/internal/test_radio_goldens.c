/* test_radio_goldens.c -- the golden captures through the shipped receive path.
 *
 * The golden gates decode each capture with the batch receiver.  The Pluto
 * ships a different path: the channel engine mixes the LoRa channel down from
 * an LO offset, filters and decimates it, streams it through the detector, and
 * decodes on a worker thread.  This test feeds each golden capture to that
 * engine on the host, in DMA-sized chunks, and requires exactly one event with
 * the exact payload.
 *
 * It is an internal test because the public radio API has no way to inject
 * IQ.  Only the DMA read and the radio itself are left out.
 *
 * Built twice: the short golden set and the 255 B set.  Each capture runs at
 * two stream rates: the device rate, and the lowest rate the example uses. */

#include "radio_pluto_internal.h"
#include "test_util.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef CAPTURES_DIR
#define CAPTURES_DIR "captures/passing"
#endif
#ifndef ONLY_LONG
#define ONLY_LONG 0
#endif
#ifndef EXPECTED_VECTORS
#if ONLY_LONG
#define EXPECTED_VECTORS 96
#else
#define EXPECTED_VECTORS 108
#endif
#endif

#define FETCH_HINT                                                             \
    "golden captures absent -- run: python scripts/fetch_captures.py"

/* The LO offset the shipped tools tune by: 0.6 BW, at least 200 kHz. */
static uint32_t lo_offset_hz(uint32_t bw) {
    const uint32_t off = bw / 10u * 6u;
    return off > 200000u ? off : 200000u;
}

/* The lowest rate the device rate divides into that is a whole multiple of
 * the bandwidth and at least four samples per chip. */
static uint32_t low_stream_rate(uint32_t fs, uint32_t bw) {
    for (uint32_t div = fs / bw; div > 1; div--) {
        const uint32_t rate = fs / div;
        if (fs % div == 0 && rate % bw == 0 && rate >= 4u * bw)
            return rate;
    }
    return fs;
}

static unsigned long long g_dropped;

typedef struct {
    lora_radio_device_t dev;
    pl_device_t dstate;
    lora_radio_rx_t rx;
    pl_channel_t ch;
} fixture_t;

static int feed(fixture_t *fx, const float *re, const float *im, size_t n) {
    for (size_t off = 0; off < n; off += PL_CHUNK) {
        const size_t k = n - off < PL_CHUNK ? n - off : PL_CHUNK;
        const int rc = lora__pl_process_chunk(&fx->dev, &fx->rx, &fx->ch,
                                              re + off, im + off, k);
        if (rc != LORA_RADIO_OK)
            return rc;
    }
    return LORA_RADIO_OK;
}

/* Run one capture through a fresh channel.  Returns 0 on exactly one exact
 * decode, and writes a reason otherwise. */
static int run_channel(const test_sidecar_t *sc, const float *re,
                       const float *im, size_t n, uint32_t stream_rate,
                       char *why, size_t why_len) {
    fixture_t *fx = calloc(1, sizeof *fx);
    if (!fx) {
        snprintf(why, why_len, "no memory");
        return -1;
    }
    lora_radio_channel_config_t cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.phy = lora_params(sc->sf, sc->bw_khz * 1000u, sc->cr);
    cfg.center_offset_hz = -(int64_t)lo_offset_hz(cfg.phy.bw_hz);
    cfg.stream_rate_hz = stream_rate;
    int rc = lora__pl_channel_init(&fx->ch, &cfg, sc->rf_hz, sc->fs);
    if (rc != LORA_RADIO_OK) {
        snprintf(why, why_len, "channel init %d", rc);
        free(fx);
        return -1;
    }
    fx->rx.device = &fx->dev;
    fx->rx.state = &fx->ch;
    fx->dev.state = &fx->dstate;
    /* Decode on a worker thread, as the Pluto does with its second core. */
    rc = lora__worker_start(&fx->ch.worker, false, -1);
    if (rc != LORA_RADIO_OK) {
        snprintf(why, why_len, "worker start %d", rc);
        lora__pl_channel_release(&fx->ch);
        free(fx);
        return -1;
    }

    rc = feed(fx, re, im, n);
    /* Silence until every pending window is complete.  The radio keeps
     * streaming noise; zeros sit below the floor and add no detection. */
    if (rc == LORA_RADIO_OK) {
        const size_t win = lora_stream_detect_max_window(fx->ch.sd);
        const size_t flush = (win + 4u * PL_CHUNK) * (sc->fs / fx->ch.fs_dec);
        float *zero = calloc(PL_CHUNK, sizeof(float));
        for (size_t left = flush; zero && rc == LORA_RADIO_OK && left > 0;) {
            const size_t k = left < PL_CHUNK ? left : PL_CHUNK;
            rc = feed(fx, zero, zero, k);
            left -= k;
        }
        if (!zero)
            rc = LORA_RADIO_ERR_NOMEM;
        free(zero);
    }
    if (rc == LORA_RADIO_OK)
        rc = lora__pl_worker_drain(&fx->dev, &fx->rx, &fx->ch);

    int good = 0, other = 0;
    lora_radio_rx_event_t ev;
    while (lora__radio_rxq_pop(&fx->dstate.rxq, &ev) == 1) {
        if (ev.crc_ok && ev.payload_len == sc->payload_len
            && memcmp(ev.payload, sc->payload, sc->payload_len) == 0)
            good++;
        else
            other++;
    }
    const uint64_t dropped = lora__worker_dropped(&fx->ch.worker)
                             + fx->ch.dropped;
    const uint64_t detections = fx->ch.detections;
    lora__pl_worker_stop(&fx->ch);
    lora__pl_channel_release(&fx->ch);
    free(fx->dstate.rxq.v);
    free(fx);

    if (rc != LORA_RADIO_OK) {
        snprintf(why, why_len, "engine error %d", rc);
        return -1;
    }
    if (good != 1 || other != 0) {
        snprintf(why, why_len,
                 "%d exact, %d other, %llu dropped of %llu detections",
                 good, other, (unsigned long long)dropped,
                 (unsigned long long)detections);
        return -1;
    }
    /* Once the exact packet is delivered, any dropped detection was a spare
     * one (for example inside the payload), not a lost packet. */
    g_dropped += dropped;
    return 0;
}

static int run_one(const char *iq_path) {
    const char *base = strrchr(iq_path, '/');
    base = base ? base + 1 : iq_path;
    test_sidecar_t sc;
    if (test_sidecar_load(iq_path, &sc) != 0) {
        TEST_FAIL("%s: sidecar unreadable", base);
        return -1;
    }
    FILE *f = fopen(iq_path, "rb");
    if (!f) {
        TEST_FAIL("%s: cannot open iq", base);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    const long bytes = ftell(f);
    rewind(f);
    const size_t n = (size_t)bytes / 4;
    int16_t *raw = malloc((size_t)bytes);
    float *re = malloc(n * sizeof(float));
    float *im = malloc(n * sizeof(float));
    const bool read_ok = raw && re && im
        && fread(raw, 1, (size_t)bytes, f) == (size_t)bytes;
    fclose(f);
    if (!read_ok) {
        free(raw);
        free(re);
        free(im);
        TEST_FAIL("%s: iq read failed", base);
        return -1;
    }
    for (size_t i = 0; i < n; i++) {
        re[i] = (float)raw[2 * i] / 32768.0f;
        im[i] = (float)raw[2 * i + 1] / 32768.0f;
    }
    free(raw);
    /* The capture is centred on the channel.  The device tunes its LO above
     * the channel, so the signal arrives below DC by the LO offset. */
    const uint32_t bw = sc.bw_khz * 1000u;
    test_apply_cfo(re, im, n, -(double)lo_offset_hz(bw), sc.fs);

    const uint32_t rates[2] = {sc.fs, low_stream_rate(sc.fs, bw)};
    int result = 0;
    for (int r = 0; r < 2 && result == 0; r++) {
        if (r == 1 && rates[1] == rates[0])
            break;
        char why[96];
        if (run_channel(&sc, re, im, n, rates[r], why, sizeof why) != 0) {
            TEST_FAIL("%s at stream rate %u: %s", base, rates[r], why);
            result = -1;
        }
    }
    free(re);
    free(im);
    return result;
}

int main(int argc, char **argv) {
    TEST_BEGIN("golden captures through the shipped receive path");
    DIR *d = opendir(CAPTURES_DIR);
    if (!d) {
        TEST_FAIL("cannot open %s: %s", CAPTURES_DIR, FETCH_HINT);
        TEST_SUMMARY();
        return TEST_EXIT();
    }
    int n_ok = 0, n_bad = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        const size_t len = strlen(ent->d_name);
        if (len < 3 || strcmp(ent->d_name + len - 3, ".iq") != 0)
            continue;
        if ((strstr(ent->d_name, "len255") != NULL) != ONLY_LONG)
            continue;
        if (argc > 1) {
            int want = 0;
            for (int a = 1; a < argc; a++)
                if (strncmp(ent->d_name, argv[a], strlen(argv[a])) == 0)
                    want = 1;
            if (!want)
                continue;
        }
        char path[4096];
        const int pn = snprintf(path, sizeof path, "%s/%s", CAPTURES_DIR,
                                ent->d_name);
        if (pn < 0 || (size_t)pn >= sizeof path) {
            TEST_FAIL("path too long: %s", ent->d_name);
            n_bad++;
            continue;
        }
        if (run_one(path) == 0)
            n_ok++;
        else
            n_bad++;
    }
    closedir(d);

    const char *set = ONLY_LONG ? "long" : "short";
    const bool full_set = argc == 1;
    printf("  decoded %d/%d %s vectors (%llu spare detections dropped)\n",
           n_ok, n_ok + n_bad, set, g_dropped);
    if (n_bad == 0 && n_ok > 0 && (!full_set || n_ok == EXPECTED_VECTORS))
        TEST_PASS();
    else if (n_ok + n_bad == 0 && full_set)
        TEST_FAIL("no %s vectors in %s: %s", set, CAPTURES_DIR, FETCH_HINT);
    else if (full_set && n_ok + n_bad != EXPECTED_VECTORS)
        TEST_FAIL("expected %d %s vectors, found %d (%d failed)",
                  EXPECTED_VECTORS, set, n_ok + n_bad, n_bad);
    else
        TEST_FAIL("%d vectors, %d failed", n_ok + n_bad, n_bad);
    TEST_SUMMARY();
    return TEST_EXIT();
}
