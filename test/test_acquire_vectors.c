/* test_acquire_vectors.c -- decoder acquisition gate against captured IQ.
 *
 * Loads each .iq + .json pair, runs the acquisition decoder, and requires the
 * payload + CRC to match the sidecar.  Built three ways:
 *   - the short golden set (captures/passing, all but 255 B): the C mirror of
 *     the Python Phase-1 short gate;
 *   - the long golden set (255 B);
 *   - the one-sample-per-chip set (captures/one-sps), every length, decoded
 *     from the first detection only.  A later detection must not rescue a
 *     packet the first one should have found. */

#include "liblora/acquire.h"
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

/* Take every file regardless of length (ONLY_LONG is then ignored). */
#ifndef ALL_LENGTHS
#define ALL_LENGTHS 0
#endif

/* Decode the first detection with the split decoder instead of letting the
 * full receiver try every candidate. */
#ifndef FIRST_DETECTION
#define FIRST_DETECTION 0
#endif

/* Full-set count for this build.  A deleted or extra capture must fail the
 * gate rather than quietly shrinking it. */
#ifndef EXPECTED_VECTORS
#if ALL_LENGTHS
#define EXPECTED_VECTORS 17
#elif ONLY_LONG
#define EXPECTED_VECTORS 96
#else
#define EXPECTED_VECTORS 108
#endif
#endif

static int run_one(const char *iq_path) {
    test_sidecar_t sc;
    if (test_sidecar_load(iq_path, &sc) != 0) {
        TEST_FAIL("%s: sidecar unreadable", iq_path);
        return -1;
    }
#if FIRST_DETECTION
    if (sc.preamble_len < 0) {
        TEST_FAIL("%s: sidecar has no preamble_len", iq_path);
        return -1;
    }
    const long pre_len = sc.preamble_len;
    const long det_coarse = sc.detection_coarse;
#endif
    const size_t plen = sc.payload_len;
    const uint8_t *expected = sc.payload;

    FILE *f = fopen(iq_path, "rb");
    if (!f) {
        TEST_FAIL("%s: cannot open iq", iq_path);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    const long bytes = ftell(f);
    rewind(f);
    const size_t n = (size_t)bytes / 4; /* interleaved int16 I/Q */
    int16_t *raw = malloc((size_t)bytes);
    float *re = malloc(n * sizeof(float));
    float *im = malloc(n * sizeof(float));
    if (!raw || !re || !im || fread(raw, 1, (size_t)bytes, f) != (size_t)bytes) {
        free(raw);
        free(re);
        free(im);
        fclose(f);
        TEST_FAIL("%s: iq read failed", iq_path);
        return -1;
    }
    fclose(f);
    for (size_t i = 0; i < n; i++) {
        re[i] = (float)raw[2 * i] / 32768.0f;
        im[i] = (float)raw[2 * i + 1] / 32768.0f;
    }
    free(raw);

    const lora_params_t p = lora_params(sc.sf, sc.bw_khz * 1000u, sc.cr);
    lora_decode_result_t r;
    memset(&r, 0, sizeof(r));
#if FIRST_DETECTION
    /* A sidecar may name an external detection; otherwise take the
     * library's first. */
    lora_detection_t det;
    int rc = 1;
    if (det_coarse >= 0) {
        det.window_start = 0;
        det.window_end = n;
        det.coarse = (size_t)det_coarse;
        det.cfo_bin = 0;
        det.band_limited = false;
        rc = lora_decode_window(re, im, n, &det, &p, sc.fs, sc.rf_hz, &r);
    } else {
        rc = lora_detect(re, im, n, &p, sc.fs, &det, 1);
        if (rc == 1)
            rc = lora_decode_window(re, im, n, &det, &p, sc.fs, sc.rf_hz, &r);
        else if (rc == 0)
            rc = 1; /* zero detections is a miss, not a decode */
    }
    /* A "half" capture once decoded at only about half of its sample
     * shifts: the SFD solve placed the frame half a symbol late.  A "far"
     * one missed at some shifts too: the scan picked a point far from the
     * SFD, and the solve from there was most of a chip out.  An "alias"
     * one tied on down-chirp sharpness and kept the wrong half-symbol
     * alias.  Each must decode at every shift within a symbol's chip grid. */
    if (rc == 0 && det_coarse >= 0
        && (strstr(iq_path, "_half_") || strstr(iq_path, "_far_")
            || strstr(iq_path, "_alias_"))) {
        for (size_t shift = 1; shift < 16; shift++) {
            lora_decode_result_t rs;
            lora_detection_t ds = det;
            ds.window_end = n - shift;
            if (lora_decode_window(re + shift, im + shift, n - shift, &ds, &p,
                                   sc.fs, sc.rf_hz, &rs) != 0
                || !rs.crc_ok || rs.payload_len != plen
                || memcmp(rs.payload, expected, plen) != 0) {
                free(re);
                free(im);
                TEST_FAIL("%s: no decode at shift %zu", iq_path, shift);
                return -1;
            }
        }
    }
#else
    const int nout = lora_decode_iq(re, im, n, &p, sc.fs, sc.rf_hz, &r, 1);
    const int rc = (nout == 1) ? 0 : (nout == 0 ? 1 : nout);
#endif
    free(re);
    free(im);

    const char *base = strrchr(iq_path, '/');
    base = base ? base + 1 : iq_path;
    if (rc != 0) {
        TEST_FAIL("%s: no decode", base);
        return -1;
    }
    if (r.payload_len != plen || memcmp(r.payload, expected, plen) != 0) {
        TEST_FAIL("%s: payload mismatch", base);
        return -1;
    }
    if (!r.crc_ok) {
        TEST_FAIL("%s: CRC failed", base);
        return -1;
    }
#if FIRST_DETECTION
    /* The preamble the radio sent, measured rather than assumed (D11). */
    if (r.preamble_len != (int)pre_len) {
        TEST_FAIL("%s: preamble %d, want %ld", base, r.preamble_len, pre_len);
        return -1;
    }
    /* The packet's end lies inside the capture, past its data start. */
    if (r.end <= r.data_start || r.end > n) {
        TEST_FAIL("%s: end %zu outside (%zu, %zu]", base, r.end, r.data_start, n);
        return -1;
    }
#endif
    return 0;
}

/* The golden IQ is published as release assets, not tracked in git.  An
 * absent directory means the fetch has not run.  Say what to do about it
 * rather than reporting "0 vectors". */
#define FETCH_HINT                                                             \
    "golden captures absent -- run: python scripts/fetch_captures.py"

int main(int argc, char **argv) {
    TEST_BEGIN("decoder acquisition vs golden vectors");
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
        const int is_long = strstr(ent->d_name, "len255") != NULL;
        if (!ALL_LENGTHS && is_long != ONLY_LONG)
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

    const char *set = ALL_LENGTHS ? CAPTURES_DIR : (ONLY_LONG ? "long" : "short");
    const bool full_set = argc == 1;
    printf("  decoded %d/%d %s vectors\n", n_ok, n_ok + n_bad, set);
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
