/* lora_stream_file.c -- replay a capture through the C streaming detector.
 *
 * The streaming detector is the product path on the Pluto.  This tool runs the
 * same detector on a capture file, so a detection failure can be reproduced
 * and measured on the host instead of only on target.  It prints each
 * detection with its coarse slot, then decodes the trimmed streamed window and
 * checks the payload.
 *
 * The decode repeats the on-device path: the detection's window start is
 * mapped to the extracted buffer, and the window is trimmed to the configured
 * payload.  A tool that decodes the full worst-case window is not measuring
 * the product path.
 *
 * Usage:
 *   lora_stream_file --iq captures/os2-bw250/sf12/pkt_09.iq
 *   lora_stream_file --iq pkt.iq --no-decode --verbose
 *   lora_stream_file --noise 600 --sf 5 --bw 500 --decode-noise --plen 32
 *   lora_stream_file --noise 60 --sf 5 --bw 500 --decode-noise --sync any
 *   lora_stream_file --noise 60 --sf 5 --bw 500 --decode-noise --allow-crc-off
 *
 * Noise mode counts false detections on synthetic white noise.  With
 * --decode-noise it also decodes each one, as the on-device receiver would.
 * That shows whether false detections reach the caller, and what they cost.
 * A profile build (LIBLORA_PROFILE) also tallies the acceptance stages:
 * sync matches, valid headers, and payload-CRC tests.
 *
 * The config comes from the capture sidecar.  Push timing is reported against
 * the capture duration; it is a host number, not a target budget.
 */

#include "liblora/liblora.h"
#include "capture_io.h"
#include "phy_opt.h"
#include "sync_opt.h"
#include "tool_util.h"

#ifdef LIBLORA_PROFILE
#include "liblora/profile.h"
#endif

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHUNK 4096

static void usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s --iq FILE.iq [--no-decode] [--verbose] "
            "[--sync 0xNN[,0xNN...]|any] [--allow-crc-off]\n"
            "       %s --noise SECS [--sf N --bw KHZ --cr N --fs HZ] "
            "[--decode-noise [--plen N]] "
            "[--sync 0xNN[,0xNN...]|any] [--allow-crc-off] [--seed N]\n",
            argv0, argv0);
}

/* Pop-time handling shared by the live and flush loops.  Mirrors
 * the radio backends: trim to the configured payload, then move the detection
 * into the extracted buffer's coordinates before decoding. */
static void handle_detection(lora_stream_detect_t *sd,
                             const lora_detection_t *det,
                             const lora_params_t *p,
                             uint32_t fs_dec, uint32_t rf_hz,
                             const capture_t *cap,
                             size_t sps, size_t trim_syms,
                             float *wre, float *wim,
                             int do_decode,
                             size_t *n_det, size_t *n_decoded) {
    (*n_det)++;
    const int n_win = lora_stream_detect_window(sd, det, wre, wim);
    printf("DET coarse=%" PRIu64 " slot=%" PRIu64 " ws=%" PRIu64
           " we=%" PRIu64 " n_win=%d",
           det->coarse, det->coarse / sps, det->window_start,
           det->window_end, n_win);
    if (n_win < 0) {
        printf(" OVERRUN\n");
        return;
    }
    if (!do_decode) {
        printf("\n");
        return;
    }

    const size_t coarse_off = (size_t)(det->coarse - det->window_start);
    size_t n_use = coarse_off + (trim_syms + 32) * sps;
    if (n_use > (size_t)n_win)
        n_use = (size_t)n_win;
    if (coarse_off >= n_use) {
        printf(" BADCOARSE\n");
        return;
    }

    lora_detection_t d = *det;
    d.window_start = 0;
    d.window_end = n_use;
    d.coarse = coarse_off;

    lora_decode_result_t r;
    const int rc = lora_decode_window(wre, wim, n_use, &d, p, fs_dec, rf_hz,
                                      &r);
    /* Two decodes that end within a symbol are one packet found twice, as
     * the liblora_radio backends treat them (lora_decode_window).  The copy
     * is marked and not counted. */
    static uint64_t last_end;
    static bool have_end;
    bool same = false;
    if (rc == 0) {
        const uint64_t end = det->window_start + r.end;
        same = have_end
               && (end > last_end ? end - last_end : last_end - end) <= sps;
        last_end = end;
        have_end = true;
    }
    const int ok = rc == 0 && !same && r.payload_len == cap->payload_len
                   && memcmp(r.payload, cap->payload, cap->payload_len) == 0;
    if (ok)
        (*n_decoded)++;
    printf(" rc=%d ok=%d len=%zu", rc, ok, rc == 0 ? r.payload_len : 0);
    if (same)
        printf(" same=1");
    /* The decoded payload, so a capture holding several packets can be
     * scored against each sender's payload. */
    if (rc == 0) {
        printf(" hex=");
        for (size_t i = 0; i < r.payload_len; i++)
            printf("%02X", r.payload[i]);
    }
    printf("\n");
}


/* Deterministic white noise for the false-alarm baseline.  The detector floor
 * is relative, so uniform noise is sufficient and much faster to generate than
 * a Gaussian.  The bin statistics the majority sees are the same.
 *
 * SplitMix64: a 32-bit LCG repeats its state every 2^32 samples (~29 min at
 * 2.5 MSPS).  A longer noise run then replays the same false detections. */
static uint64_t rng_state = 0x12345678ULL;
static void rng_seed(uint64_t seed) { rng_state = seed; }
static uint64_t rng_next(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static float rnd_uniform(void) {
    return (float)(rng_next() >> 40) * (1.0f / 16777216.0f) - 0.5f;
}

/* Noise-mode decode tally.  A false detection costs decoder time even when it
 * is rejected, so the tally records both outcomes and the time spent. */
typedef struct {
    int    enabled;
    size_t trim_syms;
    size_t sps;
    float *wre, *wim;
    size_t decoded;   /* CRC-clean decodes of pure noise */
    size_t rejected;
    double decode_s;
} noise_decode_t;

/* Decode one noise detection the way the on-device receiver does: trim the
 * window to the configured payload, then decode it once. */
static void decode_noise_detection(lora_stream_detect_t *sd,
                                   const lora_detection_t *det,
                                   const lora_params_t *p, uint32_t fs_dec,
                                   noise_decode_t *nd) {
    const int n_win = lora_stream_detect_window(sd, det, nd->wre, nd->wim);
    if (n_win < 0)
        return;
    const size_t coarse_off = (size_t)(det->coarse - det->window_start);
    size_t n_use = coarse_off + (nd->trim_syms + 32) * nd->sps;
    if (n_use > (size_t)n_win)
        n_use = (size_t)n_win;
    if (coarse_off >= n_use)
        return;
    lora_detection_t d = *det;
    d.window_start = 0;
    d.window_end = n_use;
    d.coarse = coarse_off;
    lora_decode_result_t r;
    const double t0 = tool_now_s();
    const int rc = lora_decode_window(nd->wre, nd->wim, n_use, &d, p, fs_dec,
                                      915000000u, &r);
    nd->decode_s += tool_now_s() - t0;
    if (rc == 0)
        nd->decoded++;
    else
        nd->rejected++;
}

static int run_noise(const lora_params_t *p, uint32_t fs, double secs,
                     int decode, int plen, uint64_t seed) {
    rng_seed(seed);
    lora_stream_detect_t *sd = lora_stream_detect_new(p, fs, 0);
    if (!sd) {
        fprintf(stderr, "noise: detector alloc failed\n");
        return 2;
    }
    float *re = malloc(CHUNK * sizeof(float));
    float *im = malloc(CHUNK * sizeof(float));
    noise_decode_t nd = {0};
    nd.enabled = decode;
    if (decode) {
        const size_t cap = lora_stream_detect_max_window(sd);
        nd.wre = malloc(cap * sizeof(float));
        nd.wim = malloc(cap * sizeof(float));
        nd.sps = (size_t)(1u << p->sf) * (lora_stream_detect_fs(sd) / p->bw_hz);
        nd.trim_syms = lora_total_symbol_count(p->sf, 4, (uint8_t)plen, true,
                                               true) + 16;
    }
    if (!re || !im || (decode && (!nd.wre || !nd.wim))) {
        free(re); free(im); free(nd.wre); free(nd.wim);
        lora_stream_detect_free(sd);
        return 2;
    }
#ifdef LIBLORA_PROFILE
    lora_profile_reset();
#endif
    const uint32_t fs_dec_live = lora_stream_detect_fs(sd);
    const size_t total = (size_t)(secs * (double)fs);
    size_t n_det = 0, off = 0;
    int shown = 0;
    const double t0 = tool_now_s();
    while (off < total) {
        size_t k = total - off;
        if (k > CHUNK)
            k = CHUNK;
        for (size_t i = 0; i < k; i++) {
            re[i] = rnd_uniform();
            im[i] = rnd_uniform();
        }
        lora_stream_detect_push(sd, re, im, k);
        off += k;
        lora_detection_t det;
        while (lora_stream_detect_pop(sd, &det) == 1) {
            n_det++;
            if (nd.enabled)
                decode_noise_detection(sd, &det, p, fs_dec_live, &nd);
            if (shown < 20) {
                printf("DET noise slot=%" PRIu64 " coarse=%" PRIu64 "\n",
                       det.coarse / ((uint64_t)(1u << p->sf)
                                     * (lora_stream_detect_fs(sd) / p->bw_hz)),
                       det.coarse);
                shown++;
            }
        }
    }

    /* Flush pending detections with below-floor zeros. */
    const uint32_t fs_dec = lora_stream_detect_fs(sd);
    const uint32_t decim = fs / fs_dec;
    size_t flush = lora_stream_detect_max_window(sd) * (size_t)decim;
    memset(re, 0, CHUNK * sizeof(float));
    memset(im, 0, CHUNK * sizeof(float));
    while (flush > 0) {
        const size_t k = flush > CHUNK ? CHUNK : flush;
        lora_stream_detect_push(sd, re, im, k);
        flush -= k;
        lora_detection_t det;
        while (lora_stream_detect_pop(sd, &det) == 1) {
            n_det++;
            if (nd.enabled)
                decode_noise_detection(sd, &det, p, fs_dec, &nd);
        }
    }

    const double wall = tool_now_s() - t0;
    const double rate = secs > 0.0 ? (double)n_det / secs * 3600.0 : 0.0;
    printf("SUMMARY mode=noise sf=%u bw=%u cr=%u secs=%.1f seed=0x%llx "
           "det=%zu rate_per_hour=%.2f wall=%.2fs",
           p->sf, p->bw_hz, p->cr, secs,
           (unsigned long long)seed, n_det, rate, wall);
    if (nd.enabled)
        printf(" plen=%d decoded=%zu rejected=%zu decode_s=%.3f "
               "decode_load=%.4f",
               plen, nd.decoded, nd.rejected, nd.decode_s,
               secs > 0.0 ? nd.decode_s / secs : 0.0);
#ifdef LIBLORA_PROFILE
    if (nd.enabled) {
        lora_profile_t prof;
        lora_profile_get(&prof);
        printf(" attempts=%u sync_checked=%lu sync_pass=%lu header_pass=%lu "
               "header_no_crc=%lu crc_tests=%lu",
               prof.n_candidates, prof.n_sync_checked, prof.n_sync_pass,
               prof.n_header_pass, prof.n_header_no_crc, prof.n_crc_tests);
    }
#endif
    printf("\n");

    free(re);
    free(im);
    free(nd.wre);
    free(nd.wim);
    lora_stream_detect_free(sd);
    return 0;
}

static int parse_long_range(const char *s, long lo, long hi, long *out) {
    char *end = NULL;
    errno = 0;
    const long v = strtol(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0' || v < lo || v > hi)
        return -1;
    *out = v;
    return 0;
}

int main(int argc, char **argv) {
    const char *iq_path = NULL;
    const char *sync_opt = NULL;
    int allow_crc_off = 0;
    uint64_t seed = 0x12345678ULL;
    double noise_secs = 0.0;
    lora_params_t noise_params = lora_params(7, 125000, 1);
    uint32_t noise_fs = 2500000;
    int do_decode = 1;
    int verbose = 0;
    int decode_noise = 0;
    int noise_plen = 32;
    bool noise_set = false;
    bool plen_set = false;
    bool seed_set = false;
    bool verbose_set = false;
    bool no_decode_set = false;
    bool phy_set = false;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *val = (i + 1 < argc) ? argv[i + 1] : NULL;
        const int prc = tool_apply_phy_opt(a, val, &noise_params, &noise_fs, NULL);
        if (prc < 0) {
            usage(argv[0]);
            return 2;
        }
        if (prc > 0) {
            phy_set = true;
            i++;
            continue;
        }
        if (!strcmp(argv[i], "--iq") && i + 1 < argc) {
            iq_path = argv[++i];
        } else if (!strcmp(argv[i], "--noise") && i + 1 < argc) {
            const char *ns = argv[++i];
            char *end = NULL;
            errno = 0;
            noise_secs = strtod(ns, &end);
            if (errno == ERANGE || end == ns || *end
                || !isfinite(noise_secs) || !(noise_secs > 0.0)) {
                fprintf(stderr, "bad --noise: want a positive finite time\n");
                return 2;
            }
            noise_set = true;
        } else if (!strcmp(argv[i], "--decode-noise")) {
            decode_noise = 1;
        } else if (!strcmp(argv[i], "--plen") && i + 1 < argc) {
            long v;
            if (parse_long_range(argv[++i], 1, LORA_PAYLOAD_MAX, &v) != 0) {
                fprintf(stderr, "bad --plen: want 1..%d\n",
                        (int)LORA_PAYLOAD_MAX);
                return 2;
            }
            noise_plen = (int)v;
            plen_set = true;
        } else if (!strcmp(argv[i], "--no-decode")) {
            do_decode = 0;
            no_decode_set = true;
        } else if (!strcmp(argv[i], "--verbose")) {
            verbose = 1;
            verbose_set = true;
        } else if (!strcmp(argv[i], "--sync") && i + 1 < argc) {
            sync_opt = argv[++i];
        } else if (!strcmp(argv[i], "--allow-crc-off")) {
            allow_crc_off = 1;
        } else if (!strcmp(argv[i], "--seed") && i + 1 < argc) {
            const char *ss = argv[++i];
            char *end = NULL;
            errno = 0;
            if (ss[0] < '0' || ss[0] > '9')
                end = (char *)ss;
            else
                seed = strtoull(ss, &end, 0);
            if (errno == ERANGE || end == ss || *end) {
                fprintf(stderr, "bad --seed\n");
                return 2;
            }
            seed_set = true;
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (noise_set && iq_path) {
        fprintf(stderr, "--iq and --noise cannot be combined\n");
        return 2;
    }
    if (!noise_set && !iq_path) {
        usage(argv[0]);
        return 2;
    }
    if (noise_set) {
        if (no_decode_set) {
            fprintf(stderr, "--no-decode cannot be used with --noise\n");
            return 2;
        }
        if (verbose_set) {
            fprintf(stderr, "--verbose requires --iq\n");
            return 2;
        }
        const double total_samples = noise_secs * (double)noise_fs;
        if (!(total_samples >= 1.0)
            || total_samples > (double)(SIZE_MAX / 3u)) {
            fprintf(stderr, "bad --noise: duration too large for sample rate\n");
            return 2;
        }
    } else {
        if (decode_noise) {
            fprintf(stderr, "--decode-noise requires --noise\n");
            return 2;
        }
        if (plen_set || seed_set) {
            fprintf(stderr, "--plen and --seed require --noise\n");
            return 2;
        }
        if (phy_set) {
            fprintf(stderr, "PHY options require --noise\n");
            return 2;
        }
    }
    if (sync_opt && tool_parse_sync(sync_opt, &noise_params) != 0) {
        fprintf(stderr, "bad --sync: want bytes like 0x12,0x34 or any\n");
        return 2;
    }
    if (allow_crc_off)
        noise_params.allow_crc_off = true;
    if (noise_set) {
        if (lora_params_valid(&noise_params) != 0 || noise_fs == 0
            || noise_fs % noise_params.bw_hz != 0) {
            fprintf(stderr, "noise: bad params sf=%u bw=%u cr=%u fs=%u\n",
                    noise_params.sf, noise_params.bw_hz, noise_params.cr,
                    noise_fs);
            return 2;
        }
        return run_noise(&noise_params, noise_fs, noise_secs, decode_noise,
                         noise_plen, seed);
    }

    capture_t cap;
    if (capture_load(iq_path, &cap) != 0)
        return 2;

    lora_params_t p = lora_params(cap.sf, cap.bw_hz, cap.cr);
    if (sync_opt && tool_parse_sync(sync_opt, &p) != 0) {
        fprintf(stderr, "bad --sync: want bytes like 0x12,0x34 or any\n");
        capture_free(&cap);
        return 2;
    }
    if (allow_crc_off)
        p.allow_crc_off = true;
    if (lora_params_valid(&p) != 0) {
        fprintf(stderr, "capture: invalid params sf=%u bw=%u cr=%u\n",
                cap.sf, cap.bw_hz, cap.cr);
        capture_free(&cap);
        return 2;
    }

    lora_stream_detect_t *sd = lora_stream_detect_new(&p, cap.fs, 0);
    if (!sd) {
        fprintf(stderr, "capture: streaming detector alloc failed\n");
        capture_free(&cap);
        return 2;
    }

    const size_t win_cap = lora_stream_detect_max_window(sd);
    float *wre = malloc(win_cap * sizeof(float));
    float *wim = malloc(win_cap * sizeof(float));
    if (!wre || !wim) {
        fprintf(stderr, "capture: window alloc failed (%zu samples)\n", win_cap);
        free(wre);
        free(wim);
        lora_stream_detect_free(sd);
        capture_free(&cap);
        return 2;
    }

    const uint32_t fs_dec = lora_stream_detect_fs(sd);
    const uint32_t os = fs_dec / cap.bw_hz;
    const uint32_t decim = cap.fs / fs_dec;
    const size_t sps = (size_t)(1u << cap.sf) * os;
    const size_t trim_syms =
        lora_total_symbol_count(cap.sf, 4, (uint8_t)cap.payload_len, true, true)
        + 16;

    size_t n_det = 0, n_decoded = 0;
    double push_s = 0.0;

    size_t off = 0;
    while (off < cap.n) {
        size_t k = cap.n - off;
        if (k > CHUNK)
            k = CHUNK;

        const double t0 = tool_now_s();
        lora_stream_detect_push(sd, cap.re + off, cap.im + off, k);
        push_s += tool_now_s() - t0;
        off += k;

        lora_detection_t det;
        while (lora_stream_detect_pop(sd, &det) == 1)
            handle_detection(sd, &det, &p, fs_dec, cap.rf_hz, &cap, sps,
                             trim_syms, wre, wim, do_decode, &n_det,
                             &n_decoded);
    }

    /* Flush detections that were waiting for post-preamble samples.  Zeros are
     * below the calibrated floor, so they cannot create a false detection.
     * win_cap is in decimated samples; push that many decimated samples,
     * which is win_cap * decim input samples. */
    static float zero[CHUNK];
    size_t flush = win_cap * (size_t)decim;
    while (flush > 0) {
        const size_t k = flush > CHUNK ? CHUNK : flush;
        const double t0 = tool_now_s();
        lora_stream_detect_push(sd, zero, zero, k);
        push_s += tool_now_s() - t0;
        flush -= k;

        lora_detection_t det;
        while (lora_stream_detect_pop(sd, &det) == 1)
            handle_detection(sd, &det, &p, fs_dec, cap.rf_hz, &cap, sps,
                             trim_syms, wre, wim, do_decode, &n_det,
                             &n_decoded);
    }

    const double capture_s = (double)cap.n / (double)cap.fs;
    printf("SUMMARY det=%zu decoded=%zu cap_n=%zu fs=%u fs_dec=%u os=%u "
           "decim=%u rt=%.3f",
           n_det, n_decoded, cap.n, cap.fs, fs_dec, os, decim,
           capture_s > 0.0 ? push_s / capture_s : 0.0);
    if (verbose)
        printf(" push_s=%.3f", push_s);
    printf("\n");

    free(wre);
    free(wim);
    lora_stream_detect_free(sd);
    capture_free(&cap);
    return 0;
}
