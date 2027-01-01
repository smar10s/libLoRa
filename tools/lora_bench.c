/* lora_bench.c -- offline batch detector/decoder benchmark.
 *
 * Synthesizes LoRa waveforms in-process -- no golden vectors, no capture files,
 * no daemon -- so it can run on the Pluto itself.  Reports the same two cost
 * ratios as the streaming D6 budgets, plus, optionally, the same workload on
 * both Cortex-A9 cores to expose dual-core headroom.  This is the batch path:
 * its numbers are informational, not D6 gates, which apply to streaming only:
 *
 *   detector rt  = detect_wall / capture_seconds          info: rt <= 1
 *   decoder duty = min(1, ToA / decode_wall)              info: duty >= U*
 *
 * Definitions match docs/performance.md.  The D8 receiver
 * is the split composition: lora_decode_iq detects and then calls
 * lora_decode_window.  The --full arm times that composition; the split arm
 * times one caller-supplied detection.
 *
 * The host build runs the same tool; on macOS the CPU pinning is a no-op.
 */

#define _GNU_SOURCE /* CPU_ZERO / CPU_SET / sched_setaffinity on glibc */

#include "liblora/liblora.h"
#include "toa.h"

#include "capture_io.h"
#include "phy_opt.h"
#include "tool_util.h"

#ifdef LIBLORA_PROFILE
#include "liblora/profile.h"
#endif

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __linux__
#include <sched.h>
#include <sys/wait.h>
#include <unistd.h>
#define LORA_BENCH_FORK 1
#endif

#define U_STAR 0.184 /* pure-ALOHA goodput peak, 1/(2e) */

/* --trim: cap the decode window at the frame's end plus this many symbols,
 * as a receiver that knows the payload length would.  Negative: off, the
 * detector's full longest-packet window. */
static int g_trim_syms = -1;
#define SYNTH_RF_HZ 915000000u /* nominal carrier for synthesized frames */

typedef struct {
    uint8_t  sf;
    uint32_t bw;
    uint8_t  cr;
} cfg_t;

typedef struct {
    char   name[24];
    double capture_s, detect_s, rt;
    double toa_s, decode_s, duty;
    double win_s; /* decode window handed to lora_decode_window */
    int    det_ok, dec_ok;
    /* --full: the batch entry point (lora_decode_iq), which detects and then
     * decodes each candidate.  Zero unless --full is given. */
    double full_s;
    int    full_ok;
#ifdef LIBLORA_PROFILE
    lora_profile_t prof;
    lora_profile_t full_prof;
#endif
} row_t;

typedef struct {
    int    all;
    int    sf;   /* -1 = any */
    uint32_t bw; /* 0 = any */
    int    cr;   /* 0 = any */
    size_t plen;
    uint32_t fs;
    double cfo_hz;
    double drift_hz; /* linear carrier ramp across the packet */
    double ppm;      /* crystal offset: carrier and sample clock together */
    double snr_db;   /* in-band AWGN; NAN = noiseless */
    int    cores; /* 1, 2, or 3 for "both" */
    double eps;   /* capture mode: sample-clock ratio applied before timing */
    int    full;  /* also time lora_decode_iq, the shipped entry point */
    /* Capture mode: measure these .iq files instead of synthesizing.  Each
     * carries its own config and expected payload, so --sf/--bw/--cr/--plen/--fs
     * do not apply. */
    const char **captures;
    size_t n_captures;
} opts_t;

/* Representative subset: the binding SF12/BW500 shorts plus one per SF, the
 * same spread the C interop gate uses.  ``--all`` sweeps all 96. */
static const cfg_t DEFAULT_CFGS[] = {
    {7, 125000, 1}, {7, 250000, 2},  {7, 500000, 4},  {9, 250000, 1},
    {10, 125000, 3}, {11, 125000, 1}, {11, 250000, 2}, {12, 125000, 2},
    {12, 250000, 3}, {12, 500000, 4},
};

static bool parse_long_arg(const char *s, long *out) {
    if (!s || !*s)
        return false;
    errno = 0;
    char *end = NULL;
    const long v = strtol(s, &end, 10);
    if (errno == ERANGE || end == s || *end)
        return false;
    *out = v;
    return true;
}

static bool parse_double_arg(const char *s, double *out) {
    if (!s || !*s)
        return false;
    errno = 0;
    char *end = NULL;
    const double v = strtod(s, &end);
    if (errno == ERANGE || end == s || *end || !isfinite(v))
        return false;
    *out = v;
    return true;
}

static int n_cpus(void) {
#ifdef LORA_BENCH_FORK
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#else
    return 1;
#endif
}

#ifdef LORA_BENCH_FORK
static void pin_to_cpu(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof(set), &set);
}
#endif

static size_t build_cfgs(const opts_t *o, cfg_t *out, size_t cap) {
    size_t n = 0;
    if (!o->all && o->sf < 0 && o->bw == 0 && o->cr == 0) {
        for (size_t i = 0; i < sizeof(DEFAULT_CFGS) / sizeof(DEFAULT_CFGS[0]); i++)
            out[n++] = DEFAULT_CFGS[i];
        return n;
    }
    static const uint32_t BWS[3] = {125000, 250000, 500000};
    for (uint8_t sf = LORA_SF_MIN; sf <= LORA_SF_MAX; sf++) {
        if (o->sf >= 0 && sf != o->sf)
            continue;
        for (size_t b = 0; b < 3; b++) {
            if (o->bw != 0 && BWS[b] != o->bw)
                continue;
            for (uint8_t cr = 1; cr <= 4; cr++) {
                if (o->cr != 0 && cr != o->cr)
                    continue;
                if (n < cap)
                    out[n++] = (cfg_t){sf, BWS[b], cr};
            }
        }
    }
    return n;
}

/* Time the two streaming-budget ratios over one signal, whatever its source.
 * ``expect`` / ``expect_len`` is the payload a correct decode must return.
 *
 * ``full`` additionally times lora_decode_iq on the same signal.  That is the
 * batch entry point, and it is *not* the path the streaming D6 budget
 * measures: it runs the detector over the whole input and then decodes each
 * candidate.  Measuring both shows the detector cost the split arm omits. */
static void measure_signal(const float *re, const float *im, size_t n,
                           const lora_params_t *p, uint32_t fs, uint32_t rf_hz,
                           const uint8_t *expect, size_t expect_len, int full,
                           row_t *row) {
    row->capture_s = (double)n / (double)fs;

    lora_detection_t dets[8];
    double t0 = tool_now_s();
    const int nd = lora_detect(re, im, n, p, fs, dets, 8);
    row->detect_s = tool_now_s() - t0;
    row->rt = row->capture_s > 0.0 ? row->detect_s / row->capture_s : 0.0;
    row->det_ok = nd >= 1;

    lora_decode_result_t r;
    if (nd >= 1 && g_trim_syms >= 0) {
        const size_t sps = (size_t)(1u << p->sf) * (fs / p->bw_hz);
        const size_t frame = (size_t)(tool_time_on_air_s(p, expect_len)
                                      * (double)fs + 0.5);
        const uint64_t end = dets[0].coarse + frame + (size_t)g_trim_syms * sps;
        if (end < dets[0].window_end)
            dets[0].window_end = end;
    }
    if (nd >= 1)
        row->win_s = (double)(dets[0].window_end - dets[0].window_start)
                     / (double)fs;
    if (nd >= 1) {
#ifdef LIBLORA_PROFILE
        lora_profile_reset();
#endif
        t0 = tool_now_s();
        const int rc = lora_decode_window(re, im, n, &dets[0], p, fs, rf_hz, &r);
        row->decode_s = tool_now_s() - t0;
#ifdef LIBLORA_PROFILE
        lora_profile_get(&row->prof);
#endif
        row->dec_ok = (rc == 0 && r.crc_ok && r.payload_len == expect_len
                       && memcmp(r.payload, expect, expect_len) == 0);
    }

    row->toa_s = tool_time_on_air_s(p, expect_len);
    row->duty = !row->dec_ok
        ? 0.0
        : (row->decode_s > 0.0 ? fmin(1.0, row->toa_s / row->decode_s) : 1.0);

    if (full) {
#ifdef LIBLORA_PROFILE
        lora_profile_reset();
#endif
        lora_decode_result_t fr;
        memset(&fr, 0, sizeof(fr));
        t0 = tool_now_s();
        const int frc = lora_decode_iq(re, im, n, p, fs, rf_hz, &fr, 1);
        row->full_s = tool_now_s() - t0;
#ifdef LIBLORA_PROFILE
        lora_profile_get(&row->full_prof);
#endif
        row->full_ok = (frc == 1 && fr.crc_ok && fr.payload_len == expect_len
                        && memcmp(fr.payload, expect, expect_len) == 0);
    }
}

static void measure_one(const cfg_t *c, const opts_t *o, row_t *row) {
    memset(row, 0, sizeof(*row));
    snprintf(row->name, sizeof(row->name), "sf%u_bw%u_cr%u", c->sf, c->bw / 1000,
             c->cr);

    uint8_t payload[LORA_PAYLOAD_MAX];
    for (size_t i = 0; i < o->plen; i++)
        payload[i] = (uint8_t)i;

    const lora_params_t p = lora_params(c->sf, c->bw, c->cr);
    uint16_t syms[LORA_SYMBOLS_MAX];
    size_t n_sym = 0;
    if (lora_encode_symbols(payload, o->plen, &p, syms, LORA_SYMBOLS_MAX, &n_sym) != 0)
        return;

    const size_t total = lora_modulate_sample_count(&p, o->fs, n_sym);
    const uint32_t os = o->fs / c->bw;
    /* Trailing slack so the worst-case (LDRO) symbol window can be extracted,
     * exactly as a real capture's post-packet samples provide.  A crystal
     * offset also needs lead-in: a compressed frame at sample 0 has no room
     * for the preamble anchor. */
    const size_t sps = (size_t)(1u << c->sf) * os;
    const size_t pad = 20 * sps;
    const size_t lead = (o->ppm != 0.0) ? 20 * sps : 0;
    float *re = calloc(lead + total + pad, sizeof(float));
    float *im = calloc(lead + total + pad, sizeof(float));
    if (!re || !im) {
        free(re);
        free(im);
        return;
    }
    size_t n = 0;
    if (lora_modulate(syms, n_sym, &p, o->fs, re + lead, im + lead, total, &n)
        != 0) {
        free(re);
        free(im);
        return;
    }
    const size_t pkt_len = n;
    n += lead + pad;

    /* A transmitter crystal ``ppm`` fast runs its sample clock fast and its
     * carrier high by the same fraction. */
    const double cfo_hz = (o->ppm != 0.0) ? o->ppm * 1e-6 * SYNTH_RF_HZ
                                          : o->cfo_hz;
    if (o->ppm != 0.0) {
        capture_t tmp = {0};
        tmp.re = re;
        tmp.im = im;
        tmp.n = n;
        capture_resample(&tmp, o->ppm * 1e-6);
    }
    if (cfo_hz != 0.0) {
        for (size_t i = 0; i < n; i++) {
            const double ph = 2.0 * M_PI * cfo_hz * (double)i / (double)o->fs;
            const float cf = (float)cos(ph), sf_ = (float)sin(ph);
            const float xr = re[i], xi = im[i];
            re[i] = xr * cf - xi * sf_;
            im[i] = xr * sf_ + xi * cf;
        }
    }
    if (o->drift_hz != 0.0 && pkt_len > 0) {
        const double dur = (double)pkt_len / (double)o->fs;
        for (size_t i = 0; i < n; i++) {
            const double t = (double)i / (double)o->fs;
            const double cyc = (t < dur)
                ? 0.5 * o->drift_hz * t * t / dur
                : o->drift_hz * (t - 0.5 * dur);
            const double ph = 2.0 * M_PI * cyc;
            const float cf = (float)cos(ph), sf_ = (float)sin(ph);
            const float xr = re[i], xi = im[i];
            re[i] = xr * cf - xi * sf_;
            im[i] = xr * sf_ + xi * cf;
        }
    }

    if (!isnan(o->snr_db)) {
        /* Unit-power signal; noise over the full rate so the in-band ratio
         * is snr_db.  Seeded per config so runs repeat. */
        const double sigma = sqrt((double)os * pow(10.0, -o->snr_db / 10.0) / 2.0);
        uint64_t st = 0x9E3779B97F4A7C15ull ^ ((uint64_t)c->sf << 32 | c->bw | c->cr);
        for (size_t i = 0; i < n; i++) {
            double u[2];
            for (int k = 0; k < 2; k++) {
                st = st * 6364136223846793005ull + 1442695040888963407ull;
                u[k] = ((double)(st >> 11) + 0.5) / 9007199254740992.0;
            }
            const double r = sigma * sqrt(-2.0 * log(u[0]));
            re[i] += (float)(r * cos(2.0 * M_PI * u[1]));
            im[i] += (float)(r * sin(2.0 * M_PI * u[1]));
        }
    }

    measure_signal(re, im, n, &p, o->fs, SYNTH_RF_HZ, payload, o->plen, o->full, row);
    free(re);
    free(im);
}

/* Same two budgets, on a real hardware capture.  The capture carries its own
 * SF/BW/CR, sample rate, and expected payload, so nothing is synthesized and
 * the real carrier offset is present.
 *
 * ``eps`` applies receiver-level clock calibration before the decode is timed,
 * because the D6 streaming budget measures the
 * decoder on a window at the measured clock, and the resample itself is
 * untimed.  Without it the split
 * decode path fails most captures outright.
 *
 * ``full`` is measured on the *un-calibrated* capture instead.  lora_decode_iq
 * predicts its own clock and retries at zero, and handing it a pre-calibrated
 * signal would measure a receiver that already knows the answer -- which no
 * monitor does. */
static int measure_capture(const char *path, double eps, int full, row_t *row) {
    memset(row, 0, sizeof(*row));
    capture_t cap;
    if (capture_load(path, &cap) != 0)
        return -1;

    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    const size_t blen = strlen(base);
    snprintf(row->name, sizeof(row->name), "%.*s",
             (int)((blen > 3) ? blen - 3 : blen), base);
    const lora_params_t p = lora_params(cap.sf, cap.bw_hz, cap.cr);

    if (full) {
        row_t fullrow;
        memset(&fullrow, 0, sizeof(fullrow));
        /* Time only the full path here; the split numbers come from the
         * calibrated pass below. */
        measure_signal(cap.re, cap.im, cap.n, &p, cap.fs, cap.rf_hz, cap.payload,
                       cap.payload_len, 1, &fullrow);
        row->full_s = fullrow.full_s;
        row->full_ok = fullrow.full_ok;
#ifdef LIBLORA_PROFILE
        row->full_prof = fullrow.full_prof;
#endif
    }

    capture_resample(&cap, eps);
    row_t split;
    memset(&split, 0, sizeof(split));
    measure_signal(cap.re, cap.im, cap.n, &p, cap.fs, cap.rf_hz, cap.payload, cap.payload_len,
                   0, &split);
    row->capture_s = split.capture_s;
    row->detect_s = split.detect_s;
    row->rt = split.rt;
    row->det_ok = split.det_ok;
    row->dec_ok = split.dec_ok;
    row->decode_s = split.decode_s;
    row->win_s = split.win_s;
    row->toa_s = split.toa_s;
    row->duty = split.duty;
#ifdef LIBLORA_PROFILE
    row->prof = split.prof;
#endif
    capture_free(&cap);
    return 0;
}

static int row_cmp(const void *a, const void *b) {
    const row_t *ra = a, *rb = b;
    if (ra->duty < rb->duty)
        return -1;
    if (ra->duty > rb->duty)
        return 1;
    return 0;
}

/* Run the whole sweep once, writing its wall time and returning nonzero on
 * error.  ``print_table`` prints the full per-config table (single-worker
 * runs); otherwise a one-line summary is printed so concurrent workers stay
 * readable. */
static int run_sweep(const opts_t *o, int print_table, double *wall_out) {
    cfg_t cfgs[128];
    row_t rows[128];
    size_t nc;
    double wall;
    int status = 0;

    if (o->n_captures > 0) {
        nc = 0;
        size_t failed = 0;
        const double t0 = tool_now_s();
        for (size_t i = 0; i < o->n_captures && nc < 128; i++) {
            if (measure_capture(o->captures[i], o->eps, o->full,
                                &rows[nc]) == 0)
                nc++;
            else
                failed++;
        }
        wall = tool_now_s() - t0;
        if (nc == 0) {
            fprintf(stderr, "no captures loaded\n");
            if (wall_out)
                *wall_out = wall;
            return 1;
        }
        if (failed > 0) {
            fprintf(stderr, "%zu capture(s) failed to load\n", failed);
            status = 1;
        }
    } else {
        nc = build_cfgs(o, cfgs, 128);
        if (nc == 0) {
            fprintf(stderr, "no configs selected\n");
            if (wall_out)
                *wall_out = 0.0;
            return 1;
        }
        if (o->fs == 0) {
            fprintf(stderr, "bad --fs\n");
            if (wall_out)
                *wall_out = 0.0;
            return 1;
        }
        for (size_t i = 0; i < nc; i++) {
            if (cfgs[i].bw == 0 || o->fs % cfgs[i].bw != 0) {
                fprintf(stderr, "bad --fs %u: not a multiple of bw %u\n",
                        o->fs, cfgs[i].bw);
                if (wall_out)
                    *wall_out = 0.0;
                return 1;
            }
        }
        const double t0 = tool_now_s();
        for (size_t i = 0; i < nc; i++)
            measure_one(&cfgs[i], o, &rows[i]);
        wall = tool_now_s() - t0;
    }

    qsort(rows, nc, sizeof(rows[0]), row_cmp);
    double log_rt = 0.0, log_duty = 0.0, max_rt = 0.0, min_duty = 1.0;
    int n_det = 0, n_dec = 0, n_rt = 0, n_u = 0;
    for (size_t i = 0; i < nc; i++) {
        if (rows[i].det_ok)
            n_det++;
        if (rows[i].dec_ok)
            n_dec++;
        if (rows[i].rt <= 1.0)
            n_rt++;
        if (rows[i].duty >= U_STAR)
            n_u++;
        if (rows[i].rt > max_rt)
            max_rt = rows[i].rt;
        if (rows[i].duty < min_duty)
            min_duty = rows[i].duty;
        log_rt += log(fmax(rows[i].rt, 1e-9));
        log_duty += log(fmax(rows[i].duty, 1e-4));
    }
    const double gm_rt = exp(log_rt / (double)nc);
    const double gm_duty = exp(log_duty / (double)nc);

    printf("  detector %d/%zu locked, rt geomean %.3fx max %.3fx, %d/%zu real-time\n",
           n_det, nc, gm_rt, max_rt, n_rt, nc);
    printf("  decoder  %d/%zu matched, duty geomean %.1f%% min %.1f%%, %d/%zu >= U*\n",
           n_dec, nc, 100.0 * gm_duty, 100.0 * min_duty, n_u, nc);

    if (o->full) {
        /* The full receiver vs one split decode, same signal.  Since D8 the
         * full path is the same split composition plus its own detect pass. */
        double split_tot = 0.0, full_tot = 0.0, max_ratio = 0.0;
        int n_full_ok = 0;
        for (size_t i = 0; i < nc; i++) {
            split_tot += rows[i].decode_s;
            full_tot += rows[i].full_s;
            if (rows[i].full_ok)
                n_full_ok++;
            const double ratio = rows[i].decode_s > 0.0
                                     ? rows[i].full_s / rows[i].decode_s
                                     : 0.0;
            if (ratio > max_ratio)
                max_ratio = ratio;
        }
        printf("  full     %d/%zu matched, %.2f s vs split %.2f s"
               " (%.1fx, worst config %.1fx)\n",
               n_full_ok, nc, full_tot, split_tot,
               split_tot > 0.0 ? full_tot / split_tot : 0.0, max_ratio);
    }

#ifdef LIBLORA_PROFILE
    if (print_table) {
        lora_profile_t p;
        memset(&p, 0, sizeof(p));
        for (size_t i = 0; i < nc; i++) {
            p.estimate_s += rows[i].prof.estimate_s;
            p.estimate_coarse_s += rows[i].prof.estimate_coarse_s;
            p.estimate_dechirp_s += rows[i].prof.estimate_dechirp_s;
            p.grid_s += rows[i].prof.grid_s;
            p.cfo_table_s += rows[i].prof.cfo_table_s;
            p.extract_s += rows[i].prof.extract_s;
            p.fec_s += rows[i].prof.fec_s;
            p.n_candidates += rows[i].prof.n_candidates;
            p.n_grid_entries += rows[i].prof.n_grid_entries;
        }
        const double sum = p.estimate_s + p.grid_s;
        const double pct = sum > 0.0 ? 100.0 / sum : 0.0;
        printf("  decode-phase profile (sum over %zu configs, %.2f s):\n", nc, sum);
        printf("    estimate %8.3f s %5.1f%%  (scan %.3f, dechirp %.3f)\n",
               p.estimate_s, p.estimate_s * pct, p.estimate_coarse_s,
               p.estimate_dechirp_s);
        printf("    grid     %8.3f s %5.1f%%  (tables %.3f, extract %.3f, fec %.3f)\n",
               p.grid_s, p.grid_s * pct, p.cfo_table_s, p.extract_s, p.fec_s);
        printf("    candidates %u, grid entries %u\n", p.n_candidates,
               p.n_grid_entries);

        /* Per-config rows.  The aggregate hides the grid-entry index, which is
         * the number that shows whether the residual-CFO estimate is landing on
         * the first entry. */
        printf("\n%-24s %9s %9s %9s %9s %6s %5s\n", "config", "est(s)",
               "scan(s)", "extr(s)", "fec(s)", "grid", "cand");
        for (size_t i = 0; i < nc; i++)
            printf("%-24s %9.3f %9.3f %9.3f %9.4f %6u %5u\n", rows[i].name,
                   rows[i].prof.estimate_s, rows[i].prof.estimate_coarse_s,
                   rows[i].prof.extract_s, rows[i].prof.fec_s,
                   rows[i].prof.n_grid_entries, rows[i].prof.n_candidates);

        if (o->full) {
            /* The shipped path's own breakdown.  ``scan`` is the
             * receiver-level cost the split path never pays: one preamble
             * scan over the whole input. */
            printf("\n%-24s %9s %9s %6s\n", "config (full path)", "full(s)",
                   "scan(s)", "scans");
            for (size_t i = 0; i < nc; i++)
                printf("%-24s %9.3f %9.3f %6u\n", rows[i].name,
                       rows[i].full_s, rows[i].full_prof.detect_scan_s,
                       rows[i].full_prof.n_detect_calls);
            /* Where the shipped path's decode time goes, per phase.  The
             * split path's table above cannot show the detector/resample
             * share. */
            printf("\n%-24s %9s %9s %9s %9s %6s %5s\n", "config (full phases)",
                   "est(s)", "extr(s)", "fec(s)", "grid(s)", "gridn", "cand");
            for (size_t i = 0; i < nc; i++)
                printf("%-24s %9.3f %9.3f %9.4f %9.3f %6u %5u\n", rows[i].name,
                       rows[i].full_prof.estimate_s, rows[i].full_prof.extract_s,
                       rows[i].full_prof.fec_s, rows[i].full_prof.grid_s,
                       rows[i].full_prof.n_grid_entries,
                       rows[i].full_prof.n_candidates);
        }
    }
#endif

    if (print_table) {
        printf("\n%-18s %8s %8s %7s %9s %7s  ok  %7s\n", "config", "cap(s)",
               "det(s)", "rt", "dec(s)", "duty", "win(s)");
        for (size_t i = 0; i < nc; i++)
            printf("%-18s %8.3f %8.4f %6.2fx %9.4f %6.1f%%  %c%c  %7.3f\n",
                   rows[i].name, rows[i].capture_s, rows[i].detect_s, rows[i].rt,
                   rows[i].decode_s, 100.0 * rows[i].duty,
                   rows[i].det_ok ? 'D' : '-', rows[i].dec_ok ? 'C' : '-',
                   rows[i].win_s);
        if (o->full) {
            printf("\n%-18s %9s %9s %8s  ok\n", "config", "split(s)", "full(s)",
                   "ratio");
            for (size_t i = 0; i < nc; i++)
                printf("%-18s %9.4f %9.4f %7.1fx  %c\n", rows[i].name,
                       rows[i].decode_s, rows[i].full_s,
                       rows[i].decode_s > 0.0 ? rows[i].full_s / rows[i].decode_s
                                              : 0.0,
                       rows[i].full_ok ? 'F' : '-');
        }
    }
    if (wall_out)
        *wall_out = wall;
    return status;
}

#ifdef LORA_BENCH_FORK
/* Fork ``ncores`` workers, each pinned to a distinct CPU, each running the
 * sweep once.  Returns the wall time of the concurrent run; the workers print
 * their own summaries.  The parent does no FFT work, so the fork is clean. */
static double run_forked(const opts_t *o, int ncores, int print_table,
                         int *failed) {
    const int ncpu = n_cpus();
    pid_t pids[8];
    size_t spawned = 0;
    const double t0 = tool_now_s();
    fflush(NULL);
    for (int i = 0; i < ncores; i++) {
        const pid_t pid = fork();
        if (pid == 0) {
            pin_to_cpu(i % ncpu);
            double wall = 0.0;
            const int rc = run_sweep(o, print_table, &wall);
            fflush(NULL);
            _exit(rc == 0 ? 0 : 1);
        }
        if (pid < 0) {
            *failed = 1;
            break;
        }
        pids[spawned++] = pid;
    }
    for (size_t i = 0; i < spawned; i++) {
        int st = 0;
        pid_t w;
        do {
            w = waitpid(pids[i], &st, 0);
        } while (w < 0 && errno == EINTR);
        if (w != pids[i] || !WIFEXITED(st) || WEXITSTATUS(st) != 0)
            *failed = 1;
    }
    return tool_now_s() - t0;
}
#endif

static void usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s [--plen N] [--fs HZ] [--cfo HZ] [--drift HZ]\n"
            "          [--cores 1|2|both] [--trim SYMS] [--ppm PPM] [--snr DB]\n"
            "          [--all] [--sf N] [--bw KHZ] [--cr N]\n"
            "       %s [--cores 1|2|both] --capture FILE.iq [FILE.iq ...]\n"
            "  Offline batch timing of the detector (rt) and decoder (duty) ratios.\n"
            "  Default: synthesizes IQ in-process; 10-config subset, plen 32,\n"
            "  fs 2.5 MSPS, one core.  --cores both reports dual-core speedup.\n"
            "  --capture measures real hardware captures instead, which carry\n"
            "  their own config, sample rate, payload, and real carrier and\n"
            "  sample-clock offsets.  A synthetic frame has neither offset, so\n"
            "  it understates the clock-prediction cost (see\n"
            "  docs/validation.md#measurement-rules).  With --capture, the\n"
            "  config and payload options are ignored; --eps sets the clock\n"
            "  ratio applied\n"
            "  (untimed) before the decode, default -1.8e-5.\n"
            "  --full additionally times lora_decode_iq, the batch\n"
            "  detect-then-decode entry point.  The streaming D6 split times one\n"
            "  caller-supplied detection; the full path also runs the detector.\n"
            "  With --capture the full path is measured on the un-calibrated\n"
            "  signal, since it predicts its own clock.\n",
            argv0, argv0);
}

int main(int argc, char **argv) {
    /* The default sample-clock ratio (-1.8e-5) is the golden captures' TX/RX
     * pair.  It applies only when no measured prior is passed. */
    opts_t o = {0, -1, 0, 0, 32, 2500000, 0.0, 0.0, 0.0, NAN, 1, -1.8e-5, 0,
                NULL, 0};
    const char *caps[128];
    bool cfo_set = false, ppm_set = false;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *val = (i + 1 < argc) ? argv[i + 1] : NULL;
        tool_phy_value_t pv;
        const tool_phy_opt_t po = tool_parse_phy_opt(a, val, &pv);
        if (po == TOOL_PHY_BAD) {
            usage(argv[0]);
            return 2;
        }
        if (po == TOOL_PHY_SF) {
            if (pv.sf < LORA_SF_MIN || pv.sf > LORA_SF_MAX) {
                fprintf(stderr, "bad --sf: want %d..%d\n", LORA_SF_MIN,
                        LORA_SF_MAX);
                return 2;
            }
            o.sf = pv.sf;
            i++;
            continue;
        }
        if (po == TOOL_PHY_BW) {
            if (pv.bw_hz != 125000 && pv.bw_hz != 250000
                && pv.bw_hz != 500000) {
                fprintf(stderr, "bad --bw: want 125, 250, or 500 kHz\n");
                return 2;
            }
            o.bw = pv.bw_hz;
            i++;
            continue;
        }
        if (po == TOOL_PHY_CR) {
            if (pv.cr < 1 || pv.cr > 4) {
                fprintf(stderr, "bad --cr: want 1..4\n");
                return 2;
            }
            o.cr = pv.cr;
            i++;
            continue;
        }
        if (po == TOOL_PHY_FS) {
            if (pv.fs == 0) {
                fprintf(stderr, "bad --fs\n");
                return 2;
            }
            o.fs = pv.fs;
            i++;
            continue;
        }
        if (!strcmp(a, "--plen") && val) {
            long v;
            if (!parse_long_arg(val, &v) || v < LORA_PAYLOAD_MIN
                || v > LORA_PAYLOAD_MAX) {
                fprintf(stderr, "bad --plen %s\n", val);
                return 2;
            }
            o.plen = (size_t)v;
            i++;
        } else if (!strcmp(a, "--cfo") && val) {
            if (!parse_double_arg(val, &o.cfo_hz)) {
                fprintf(stderr, "bad --cfo %s\n", val);
                return 2;
            }
            cfo_set = true;
            i++;
        } else if (!strcmp(a, "--drift") && val) {
            if (!parse_double_arg(val, &o.drift_hz)) {
                fprintf(stderr, "bad --drift %s\n", val);
                return 2;
            }
            i++;
        } else if (!strcmp(a, "--cores") && val) {
            if (!strcmp(val, "both")) {
                o.cores = 3;
            } else {
                long v;
                if (!parse_long_arg(val, &v) || v < 1 || v > 3) {
                    fprintf(stderr, "bad --cores %s\n", val);
                    return 2;
                }
                o.cores = (int)v;
            }
            i++;
        } else if (!strcmp(a, "--capture")) {
            /* Consume every following non-flag argument as a capture path. */
            while (i + 1 < argc && argv[i + 1][0] != '-'
                   && o.n_captures < sizeof(caps) / sizeof(caps[0])) {
                caps[o.n_captures++] = argv[++i];
            }
            if (o.n_captures == 0) {
                fprintf(stderr, "--capture needs at least one .iq path\n");
                return 2;
            }
            o.captures = caps;
        } else if (!strcmp(a, "--all")) {
            o.all = 1;
        } else if (!strcmp(a, "--full")) {
            o.full = 1;
        } else if (!strcmp(a, "--ppm") && val) {
            if (!parse_double_arg(val, &o.ppm)) {
                fprintf(stderr, "bad --ppm %s\n", val);
                return 2;
            }
            ppm_set = true;
            i++;
        } else if (!strcmp(a, "--snr") && val) {
            if (!parse_double_arg(val, &o.snr_db)) {
                fprintf(stderr, "bad --snr %s\n", val);
                return 2;
            }
            i++;
        } else if (!strcmp(a, "--trim") && val) {
            long v;
            if (!parse_long_arg(val, &v) || v < INT_MIN || v > INT_MAX) {
                fprintf(stderr, "bad --trim %s\n", val);
                return 2;
            }
            g_trim_syms = (int)v;
            i++;
        } else if (!strcmp(a, "--eps") && val) {
            if (!parse_double_arg(val, &o.eps)) {
                fprintf(stderr, "bad --eps %s\n", val);
                return 2;
            }
            i++;
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    if (cfo_set && ppm_set) {
        fprintf(stderr, "--ppm and --cfo cannot be combined\n");
        return 2;
    }
    if (o.plen < LORA_PAYLOAD_MIN || o.plen > LORA_PAYLOAD_MAX) {
        fprintf(stderr, "bad --plen %zu\n", o.plen);
        return 2;
    }
    if (o.fs == 0) {
        fprintf(stderr, "bad --fs\n");
        return 2;
    }

    if (o.n_captures > 0)
        printf("lora_bench: %zu capture(s), eps %.2e, cpus %d\n", o.n_captures,
               o.eps, n_cpus());
    else
        printf("lora_bench: plen %zu, fs %u Hz, cfo %.0f Hz, drift %.0f Hz, "
               "cpus %d\n", o.plen, o.fs, o.cfo_hz, o.drift_hz, n_cpus());

    int failed = 0;
#ifndef LORA_BENCH_FORK
    if (o.cores != 1) {
        fprintf(stderr, "multi-core mode requires Linux (this host is %s)\n",
                "non-Linux");
        return 2;
    }
    double w = 0.0;
    failed = run_sweep(&o, 1, &w);
    if (!failed)
        printf("\nsingle-core sweep wall %.2f s\n", w);
#else
    if (o.cores == 1) {
        double w = 0.0;
        failed = run_sweep(&o, 1, &w);
        if (!failed)
            printf("\nsingle-core sweep wall %.2f s\n", w);
    } else if (o.cores == 2) {
        const double w = run_forked(&o, 2, 0, &failed);
        if (!failed)
            printf("\ndual-core wall %.2f s for 2 concurrent sweeps\n", w);
    } else {
        printf("\n[single core]\n");
        const double w1 = run_forked(&o, 1, 1, &failed);
        if (!failed) {
            printf("[two cores]\n");
            const double w2 = run_forked(&o, 2, 0, &failed);
            if (!failed)
                printf("\nsingle %.2f s, dual %.2f s -> aggregate speedup %.2fx\n",
                       w1, w2, 2.0 * w1 / w2);
        }
    }
#endif
    return failed ? 1 : 0;
}
