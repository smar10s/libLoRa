/* lora_stream_bench.c -- streaming detector throughput benchmark.
 *
 * Generates a LoRa waveform in fixed-size chunks, wraps it in calibration
 * silence + trailing zeros, and pushes it through the streaming detector
 * without materialising the whole capture.  Reports the push wall time, the
 * detection count, and the real-time ratio (push_wall / capture_seconds).
 *
 * The streaming detector is the real-time path on the Pluto.  Its inner
 * loop (sd_dechirp_slot) runs once per symbol-slot and dominates the CPU
 * budget.  This benchmark times exactly that path, unlike lora_bench
 * which exercises the batch detector.
 *
 * Usage:
 *   lora_stream_bench                 # default subset
 *   lora_stream_bench --all           # all 96 SF/BW/CR configs
 *   lora_stream_bench --sf 7 --bw 125 # single config
 */

#define _GNU_SOURCE

#include "liblora/liblora.h"
#include "phy_opt.h"
#include "tool_util.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHUNK 4096

typedef struct {
    uint8_t  sf;
    uint32_t bw;
    uint8_t  cr;
} cfg_t;

/* Representative subset matching lora_bench. */
static const cfg_t DEFAULT_CFGS[] = {
    {7, 125000, 1}, {7, 250000, 2},  {7, 500000, 4},  {9, 250000, 1},
    {10, 125000, 3}, {11, 125000, 1}, {11, 250000, 2}, {12, 125000, 2},
    {12, 250000, 3}, {12, 500000, 4},
};

typedef struct {
    char   name[24];
    double capture_s;   /* simulated capture duration */
    double push_s;      /* wall time for lora_stream_detect_push */
    double rt;          /* push_s / capture_s */
    int    n_det;       /* detections popped */
    int    ok;          /* at least one detection */
} row_t;

static double push_chunk(lora_stream_detect_t *sd, const float *re,
                         const float *im, size_t n, int *n_det) {
    lora_detection_t det;
    const double t0 = tool_now_s();
    lora_stream_detect_push(sd, re, im, n);
    while (lora_stream_detect_pop(sd, &det) == 1)
        (*n_det)++;
    return tool_now_s() - t0;
}

static double push_zeros(lora_stream_detect_t *sd, size_t n, int *n_det) {
    static const float zero[CHUNK] = {0};
    double t = 0.0;
    while (n > 0) {
        const size_t k = n > CHUNK ? CHUNK : n;
        t += push_chunk(sd, zero, zero, k, n_det);
        n -= k;
    }
    return t;
}

static void measure_one(const cfg_t *c, uint32_t fs, size_t plen, row_t *row) {
    memset(row, 0, sizeof(*row));
    snprintf(row->name, sizeof(row->name), "sf%u_bw%u_cr%u",
             c->sf, c->bw / 1000, c->cr);

    const lora_params_t p = lora_params(c->sf, c->bw, c->cr);

    /* Encode symbols; the waveform is generated in chunks below. */
    uint8_t payload[LORA_PAYLOAD_MAX];
    for (size_t i = 0; i < plen; i++)
        payload[i] = (uint8_t)i;

    uint16_t syms[LORA_SYMBOLS_MAX];
    size_t n_sym = 0;
    if (lora_encode_symbols(payload, plen, &p, syms, LORA_SYMBOLS_MAX, &n_sym) != 0)
        return;

    const size_t total = lora_modulate_sample_count(&p, fs, n_sym);
    if (total == 0)
        return;

    /* Stream layout: calibration silence | packet | trailing silence.
     * Trailing must be long enough for the detection to become ready. */
    const uint32_t os = fs / c->bw;
    const size_t sps = (size_t)(1u << c->sf) * os;
    const size_t silence = 100 * sps;  /* calibration */
    const bool ldro = lora_ldro(&p);
    const size_t max_syms =
        lora_total_symbol_count(c->sf, c->cr, LORA_PAYLOAD_MAX, true, ldro) + 16;
    const size_t window_slots = 8 + max_syms + 64;
    const size_t trailing_slots = (window_slots + 10 > total / sps)
        ? window_slots + 10 - total / sps : 10;
    const size_t trailing = trailing_slots * sps;
    const size_t full_len = silence + total + trailing;

    row->capture_s = (double)full_len / (double)fs;

    /* Create streaming detector. */
    lora_stream_detect_t *sd = lora_stream_detect_new(&p, fs, 0);
    if (!sd)
        return;

    float *pre = malloc(CHUNK * sizeof(float));
    float *pim = malloc(CHUNK * sizeof(float));
    if (!pre || !pim) {
        free(pre); free(pim);
        lora_stream_detect_free(sd);
        return;
    }

    /* Push in chunks, timing only the push calls.  Synthesis happens outside
     * the timed region, as it did when the whole frame was materialised. */
    int n_det = 0;
    double push_s = 0.0;
    bool ok = true;
    push_s += push_zeros(sd, silence, &n_det);
    for (size_t off = 0; off < total; ) {
        size_t k = total - off;
        if (k > CHUNK) k = CHUNK;
        if (lora_modulate_range(syms, n_sym, &p, fs, off, k, pre, pim) != 0) {
            ok = false;
            break;
        }
        push_s += push_chunk(sd, pre, pim, k, &n_det);
        off += k;
    }
    if (ok)
        push_s += push_zeros(sd, trailing, &n_det);

    if (ok) {
        row->push_s = push_s;
        row->rt = row->capture_s > 0.0 ? row->push_s / row->capture_s : 0.0;
        row->n_det = n_det;
        row->ok = n_det >= 1;
    }

    free(pre); free(pim);
    lora_stream_detect_free(sd);
}

static int row_cmp(const void *a, const void *b) {
    const row_t *ra = a, *rb = b;
    if (ra->rt > rb->rt) return -1;
    if (ra->rt < rb->rt) return 1;
    return 0;
}

int main(int argc, char **argv) {
    int all = 0;
    int want_sf = -1;
    uint32_t want_bw = 0;
    int want_cr = 0;
    size_t plen = 32;
    uint32_t fs = 2500000;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *val = (i + 1 < argc) ? argv[i + 1] : NULL;
        tool_phy_value_t pv;
        const tool_phy_opt_t po = tool_parse_phy_opt(a, val, &pv);
        if (po == TOOL_PHY_BAD) {
            fprintf(stderr, "usage: %s [--all] [--sf N] [--bw KHZ] [--cr N] "
                    "[--plen N] [--fs HZ]\n", argv[0]);
            return 2;
        }
        if (po == TOOL_PHY_SF) {
            if (pv.sf < LORA_SF_MIN || pv.sf > LORA_SF_MAX) {
                fprintf(stderr, "bad --sf: want %d..%d\n", LORA_SF_MIN,
                        LORA_SF_MAX);
                return 2;
            }
            want_sf = pv.sf;
            i++;
            continue;
        }
        if (po == TOOL_PHY_BW) {
            if (pv.bw_hz != 125000 && pv.bw_hz != 250000
                && pv.bw_hz != 500000) {
                fprintf(stderr, "bad --bw: want 125, 250, or 500 kHz\n");
                return 2;
            }
            want_bw = pv.bw_hz;
            i++;
            continue;
        }
        if (po == TOOL_PHY_CR) {
            if (pv.cr < 1 || pv.cr > 4) {
                fprintf(stderr, "bad --cr: want 1..4\n");
                return 2;
            }
            want_cr = pv.cr;
            i++;
            continue;
        }
        if (po == TOOL_PHY_FS) {
            if (pv.fs == 0) {
                fprintf(stderr, "bad --fs: want a positive rate\n");
                return 2;
            }
            fs = pv.fs;
            i++;
            continue;
        }
        if (!strcmp(a, "--all")) { all = 1; }
        else if (!strcmp(a, "--plen") && val) {
            char *end = NULL;
            const long v = strtol(val, &end, 10);
            if (end == val || *end != '\0' || v < 1
                || v > (long)LORA_PAYLOAD_MAX) {
                fprintf(stderr, "bad --plen: want 1..%d\n",
                        (int)LORA_PAYLOAD_MAX);
                return 2;
            }
            plen = (size_t)v;
            i++;
        }
        else {
            fprintf(stderr, "usage: %s [--all] [--sf N] [--bw KHZ] [--cr N] "
                    "[--plen N] [--fs HZ]\n", argv[0]);
            return 2;
        }
    }

    /* Build config list. */
    cfg_t cfgs[128];
    size_t nc = 0;
    if (!all && want_sf < 0 && want_bw == 0 && want_cr == 0) {
        nc = sizeof(DEFAULT_CFGS) / sizeof(DEFAULT_CFGS[0]);
        memcpy(cfgs, DEFAULT_CFGS, nc * sizeof(cfg_t));
    } else {
        static const uint32_t BWS[] = {125000, 250000, 500000};
        for (uint8_t sf = LORA_SF_MIN; sf <= LORA_SF_MAX; sf++) {
            if (want_sf >= 0 && sf != want_sf) continue;
            for (size_t b = 0; b < 3; b++) {
                if (want_bw != 0 && BWS[b] != want_bw) continue;
                for (uint8_t cr = 1; cr <= 4; cr++) {
                    if (want_cr != 0 && cr != want_cr) continue;
                    if (nc < 128) cfgs[nc++] = (cfg_t){sf, BWS[b], cr};
                }
            }
        }
    }

    if (nc == 0) {
        fprintf(stderr, "no configs selected\n");
        return 2;
    }
    for (size_t i = 0; i < nc; i++) {
        if (cfgs[i].bw == 0 || fs % cfgs[i].bw != 0) {
            fprintf(stderr, "bad --fs %u: not a multiple of bw %u\n", fs,
                    cfgs[i].bw);
            return 2;
        }
    }

    printf("lora_stream_bench: %zu configs, plen %zu, fs %u\n", nc, plen, fs);

    row_t rows[128];
    double total_wall = tool_now_s();
    for (size_t i = 0; i < nc; i++)
        measure_one(&cfgs[i], fs, plen, &rows[i]);
    total_wall = tool_now_s() - total_wall;

    qsort(rows, nc, sizeof(rows[0]), row_cmp);

    double max_rt = 0.0, log_rt = 0.0;
    int n_ok = 0, n_rt = 0;
    for (size_t i = 0; i < nc; i++) {
        if (rows[i].ok) n_ok++;
        if (rows[i].rt <= 1.0) n_rt++;
        if (rows[i].rt > max_rt) max_rt = rows[i].rt;
        log_rt += log(fmax(rows[i].rt, 1e-9));
    }
    printf("  %d/%zu detected, rt geomean %.3fx max %.3fx, %d/%zu real-time\n\n",
           n_ok, nc, exp(log_rt / (double)nc), max_rt, n_rt, nc);

    printf("%-24s %8s %8s %7s %4s\n", "config", "cap(s)", "push(s)", "rt", "det");
    for (size_t i = 0; i < nc; i++)
        printf("%-24s %8.3f %8.4f %6.2fx %4d  %s\n",
               rows[i].name, rows[i].capture_s, rows[i].push_s, rows[i].rt,
               rows[i].n_det, rows[i].ok ? "ok" : "MISS");

    printf("\ntotal wall %.2f s\n", total_wall);
    return 0;
}
