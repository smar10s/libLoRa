/* lora_sensitivity.c -- AWGN sensitivity sweep for the C decoder.
 *
 * Synthesizes LoRa waveforms, adds calibrated AWGN, decodes with the shipped
 * path (lora_decode_iq, carrier-predicted clock plus zero retry), and reports
 * PER at each in-band SNR point.  Mirrors python/tools/sensitivity_sweep.py,
 * using the same noise calibration (in-band SNR convention).
 *
 * Usage:
 *   lora_sensitivity [--sf N] [--cr N] [--plen N] [--trials N] [--bw BW]
 *                    [--snr-lo LO --snr-hi HI --snr-step STEP] [--seed N]
 */

#include "liblora/liblora.h"
#include "phy_opt.h"
#include "rng.h"

#ifdef LIBLORA_PROFILE
#include "liblora/profile.h"
static double g_diag_prior;
#endif

/* Carrier-only control: a detuned generator with an exact sample clock.
 * Applied instead of the coherent crystal offset when nonzero. */
static double g_carrier_only_hz = 0.0;

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ── Impairment / oracle helpers ─────────────────────────────────────────── */

enum {
    MODE_FULL = 0,
    MODE_ORACLE = 1,
    MODE_ZERO = 2,
    MODE_RESAMPLED = 3,
    MODE_AB = 4,
};

static const char *mode_name(int mode) {
    return mode == MODE_ORACLE ? "oracle"
         : mode == MODE_ZERO ? "zero"
         : mode == MODE_RESAMPLED ? "resampled"
         : mode == MODE_AB ? "ab"
         : "full";
}

/* Read the signal at time index i * factor (linear interpolation), in place.
 * A factor above one reads ahead (fast transmitter clock); past the end is
 * zero-filled, matching the decoder's own SFO reader. */
static int resample_time(float *re, float *im, size_t n, double factor) {
    float *sr = malloc(n * sizeof(float));
    float *si = malloc(n * sizeof(float));
    if (!sr || !si) {
        free(sr);
        free(si);
        return -1;
    }
    memcpy(sr, re, n * sizeof(float));
    memcpy(si, im, n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        const double t = (double)i * factor;
        const size_t i0 = (size_t)t;
        if (t < 0.0 || i0 + 1 >= n) {
            re[i] = 0.0f;
            im[i] = 0.0f;
            continue;
        }
        const float f = (float)(t - (double)i0);
        re[i] = sr[i0] * (1.0f - f) + sr[i0 + 1] * f;
        im[i] = si[i0] * (1.0f - f) + si[i0 + 1] * f;
    }
    free(sr);
    free(si);
    return 0;
}

/* Model a transmitter crystal: compress/stretch the samples by (1 + ppm) and
 * move the carrier by the same fraction.  This is the coupling a coherent
 * radio produces; it is what the carrier prediction assumes. */
static int apply_crystal(float *re, float *im, size_t n, double ppm,
                         uint32_t fs, uint32_t rf_hz) {
    if (ppm == 0.0)
        return 0;
    const double frac = ppm * 1e-6;
    if (resample_time(re, im, n, 1.0 + frac) != 0)
        return -1;
    for (size_t i = 0; i < n; i++) {
        const double ph = 2.0 * M_PI * frac * (double)rf_hz * (double)i
                        / (double)fs;
        const float c = (float)cos(ph), s = (float)sin(ph);
        const float xr = re[i], xi = im[i];
        re[i] = xr * c - xi * s;
        im[i] = xr * s + xi * c;
    }
    return 0;
}

/* Decode one caller-supplied window (the split decoder).  Used for the oracle
 * (clock already corrected) and zero (no correction) arms. */
static int decode_split(const float *re, const float *im, size_t n,
                        const lora_params_t *p, uint32_t fs, uint32_t rf_hz,
                        lora_decode_result_t *out) {
    lora_detection_t dets[8];
    const int nd = lora_detect(re, im, n, p, fs, dets, 8);
    if (nd < 1)
        return 1;
    return lora_decode_window(re, im, n, &dets[0], p, fs, rf_hz, out);
}

/* ── Trial runner ────────────────────────────────────────────────────────── */

/* ── Trial synthesis ─────────────────────────────────────────────────────── */

typedef struct {
    float *re;
    float *im;
    size_t total;
    size_t pad;
    lora_params_t p;
    uint8_t payload[LORA_PAYLOAD_MAX];
} synth_t;

/* Encode a random payload, modulate it into silence padding, then apply a
 * coherent crystal offset and calibrated AWGN.  Returns 0 on success. */
static int synth_trial(uint8_t sf, uint32_t bw_hz, uint8_t cr, size_t plen,
                       uint32_t fs, double snr_db, double clock_ppm,
                       tool_rng_t *rng, synth_t *s) {
    memset(s, 0, sizeof(*s));
    s->p = lora_params(sf, bw_hz, cr);
    tool_rng_bytes(rng, s->payload, plen);

    uint16_t syms[LORA_SYMBOLS_MAX];
    size_t n_sym = 0;
    if (lora_encode_symbols(s->payload, plen, &s->p, syms, LORA_SYMBOLS_MAX, &n_sym) != 0)
        return -1;

    const size_t modulated = lora_modulate_sample_count(&s->p, fs, n_sym);
    const uint32_t os = fs / bw_hz;
    const uint32_t N = 1u << sf;
    /* Silence padding: 2 symbol durations on each side. */
    s->pad = 2 * (size_t)N * os;
    s->total = s->pad + modulated + s->pad;
    s->re = calloc(s->total, sizeof(float));
    s->im = calloc(s->total, sizeof(float));
    if (!s->re || !s->im)
        goto fail;

    size_t n = 0;
    if (lora_modulate(syms, n_sym, &s->p, fs, s->re + s->pad, s->im + s->pad,
                      modulated, &n) != 0)
        goto fail;

    double p_sig = 0.0;
    for (size_t i = 0; i < n; i++)
        p_sig += (double)s->re[s->pad + i] * s->re[s->pad + i]
               + (double)s->im[s->pad + i] * s->im[s->pad + i];
    p_sig /= (double)n;

    if (g_carrier_only_hz != 0.0) {
        for (size_t i = 0; i < s->total; i++) {
            const double ph = 2.0 * M_PI * g_carrier_only_hz * (double)i
                            / (double)fs;
            const float c = (float)cos(ph), sn = (float)sin(ph);
            const float xr = s->re[i], xi = s->im[i];
            s->re[i] = xr * c - xi * sn;
            s->im[i] = xr * sn + xi * c;
        }
    } else if (apply_crystal(s->re, s->im, s->total, clock_ppm, fs,
                             915000000u) != 0) {
        goto fail;
    }

    /* AWGN: in-band SNR.  sigma^2 = p_sig * os / 10^(snr/10); per-component
     * stddev = sqrt(sigma^2 / 2). */
    const double p_noise = p_sig * (double)os / pow(10.0, snr_db / 10.0);
    const float scale = (float)sqrt(p_noise / 2.0);
    for (size_t i = 0; i < s->total; i += 2) {
        float g0, g1;
        tool_rng_gaussian_pair(rng, &g0, &g1);
        s->re[i] += scale * g0;
        s->im[i] += scale * g1;
        if (i + 1 < s->total) {
            tool_rng_gaussian_pair(rng, &g0, &g1);
            s->re[i + 1] += scale * g0;
            s->im[i + 1] += scale * g1;
        }
    }
    return 0;

fail:
    free(s->re);
    free(s->im);
    s->re = NULL;
    s->im = NULL;
    return -1;
}

static void synth_free(synth_t *s) {
    free(s->re);
    free(s->im);
    s->re = NULL;
    s->im = NULL;
}

static int payload_ok(const lora_decode_result_t *r, const synth_t *s,
                      size_t plen) {
    return r->crc_ok && r->payload_len == plen
           && memcmp(r->payload, s->payload, plen) == 0;
}

/* ── Trial runner ────────────────────────────────────────────────────────── */

/* Run one trial on a shipped arm.
 *
 * ``clock_ppm`` moves carrier and sample clock together.  ``mode`` selects
 * which receiver path measures the result:
 *   full   -- shipped lora_decode_iq (detect, predict clock, zero retry)
 *   oracle -- the true clock is resampled away first, then one split decode
 *   zero   -- no clock correction, one split decode
 * Arms use the same signal and noise realization for a given seed. */
static int run_trial(uint8_t sf, uint32_t bw_hz, uint8_t cr, size_t plen,
                     uint32_t fs, double snr_db, double clock_ppm,
                     double oracle_error_ppm, int mode, tool_rng_t *rng) {
    synth_t s;
    if (synth_trial(sf, bw_hz, cr, plen, fs, snr_db, clock_ppm, rng, &s) != 0)
        return 0;

    lora_decode_result_t result;
    int rc;
    if (mode == MODE_ORACLE) {
        const double frac = clock_ppm * 1e-6;
        const double err = oracle_error_ppm * 1e-6;
        if (resample_time(s.re, s.im, s.total,
                          (1.0 + err) / (1.0 + frac)) != 0) {
            synth_free(&s);
            return 0;
        }
#ifdef LIBLORA_PROFILE
        lora_profile_force_prior(1, 0.0);
#endif
        rc = decode_split(s.re, s.im, s.total, &s.p, fs, 915000000u, &result);
#ifdef LIBLORA_PROFILE
        lora_profile_force_prior(0, 0.0);
#endif
    } else if (mode == MODE_ZERO) {
#ifdef LIBLORA_PROFILE
        lora_profile_force_prior(1, 0.0);
#endif
        rc = decode_split(s.re, s.im, s.total, &s.p, fs, 915000000u, &result);
#ifdef LIBLORA_PROFILE
        lora_profile_force_prior(0, 0.0);
#endif
#ifdef LIBLORA_PROFILE
    } else if (mode == MODE_RESAMPLED) {
        const double frac = clock_ppm * 1e-6;
        if (resample_time(s.re, s.im, s.total, 1.0 / (1.0 + frac)) != 0) {
            synth_free(&s);
            return 0;
        }
        lora_profile_force_prior(1, 0.0);
        const int n = lora_decode_iq(s.re, s.im, s.total, &s.p, fs,
                                     915000000u, &result, 1);
        rc = (n == 1) ? 0 : (n < 0 ? n : 1);
        lora_profile_force_prior(0, 0.0);
#endif
    } else {
        const int n = lora_decode_iq(s.re, s.im, s.total, &s.p, fs,
                                     915000000u, &result, 1);
        rc = (n == 1) ? 0 : (n < 0 ? n : 1);
#ifdef LIBLORA_PROFILE
        g_diag_prior = lora_profile_last_prior();
#endif
    }
    const int ok = (rc == 0 && payload_ok(&result, &s, plen));
    synth_free(&s);
    return ok;
}

#ifdef LIBLORA_PROFILE
/* ── Clock A/B ───────────────────────────────────────────────────────────── */

/* One synthesized signal, one detection, one prior, five arms (indices):
 *   0 zero       split decode with no correction
 *   1 fused      ratio fused into the dechirp reads
 *   2 mapped     window resample + mapped coarse + one decode
 *   3 redetect   window resample + re-detect + one decode
 *   4 oracle     window resample by the true clock + re-detect + one decode */
typedef struct {
    int ok[5];
    double eps;
} ab_result_t;

static void copy_window(const synth_t *s, const lora_detection_t *det,
                        float **out_re, float **out_im, size_t *out_n) {
    const size_t n = det->window_end - det->window_start;
    float *re = malloc(n * sizeof(float));
    float *im = malloc(n * sizeof(float));
    if (re)
        memcpy(re, s->re + det->window_start, n * sizeof(float));
    if (im)
        memcpy(im, s->im + det->window_start, n * sizeof(float));
    *out_re = re;
    *out_im = im;
    *out_n = n;
}

/* Resample a window in place (output[i] reads source i * factor), then either
 * re-detect or map the original coarse into the resampled domain. */
static int decode_resampled(float *re, float *im, size_t n, double factor,
                            const lora_params_t *p, uint32_t fs, int redetect,
                            const lora_detection_t *orig, size_t orig_ws,
                            lora_decode_result_t *out) {
    if (resample_time(re, im, n, factor) != 0)
        return 0;
    if (redetect) {
        lora_detection_t dets[8];
        if (lora_detect(re, im, n, p, fs, dets, 8) < 1)
            return 0;
        lora_profile_force_prior(1, 0.0);
        const int ok = lora_decode_window(re, im, n, &dets[0], p, fs,
                                          915000000u, out) == 0;
        lora_profile_force_prior(0, 0.0);
        return ok;
    }
    lora_detection_t det = *orig;
    det.window_start = 0;
    det.window_end = n;
    size_t c = (size_t)llround((double)(orig->coarse - orig_ws) / factor);
    if (c >= n)
        c = n - 1;
    det.coarse = c;
    lora_profile_force_prior(1, 0.0);
    const int ok = lora_decode_window(re, im, n, &det, p, fs, 915000000u, out)
                   == 0;
    lora_profile_force_prior(0, 0.0);
    return ok;
}

static int run_ab_trial(uint8_t sf, uint32_t bw_hz, uint8_t cr, size_t plen,
                        uint32_t fs, double snr_db, double clock_ppm,
                        tool_rng_t *rng, ab_result_t *ab) {
    memset(ab, 0, sizeof(*ab));
    synth_t s;
    if (synth_trial(sf, bw_hz, cr, plen, fs, snr_db, clock_ppm, rng, &s) != 0)
        return -1;

    lora_detection_t dets[8];
    if (lora_detect(s.re, s.im, s.total, &s.p, fs, dets, 8) < 1) {
        synth_free(&s);
        return 0;
    }
    const lora_detection_t det = dets[0];

    lora_decode_result_t r;
    lora_profile_force_prior(1, 0.0);
    ab->ok[0] = (lora_decode_window(s.re, s.im, s.total, &det, &s.p, fs,
                                    915000000u, &r) == 0
                 && payload_ok(&r, &s, plen));
    lora_profile_force_prior(0, 0.0);

    double eps = 0.0;
    if (lora_profile_window_prior(s.re, s.im, s.total, &det, &s.p, fs,
                                  915000000u, &eps) != 0) {
        synth_free(&s);
        return 0;
    }
    ab->eps = eps;

    ab->ok[1] = (lora_profile_decode_window_fused(s.re, s.im, s.total, &det,
                                                  &s.p, fs, 915000000u, eps,
                                                  &r) == 0
                 && payload_ok(&r, &s, plen));

    float *wr = NULL, *wi = NULL;
    size_t wn = 0;
    copy_window(&s, &det, &wr, &wi, &wn);
    if (wr && wi && wn > 0) {
        float *br = malloc(wn * sizeof(float));
        float *bi = malloc(wn * sizeof(float));
        if (br && bi) {
            memcpy(br, wr, wn * sizeof(float));
            memcpy(bi, wi, wn * sizeof(float));
            ab->ok[2] = decode_resampled(br, bi, wn, 1.0 + eps, &s.p, fs, 0,
                                         &det, det.window_start, &r)
                        && payload_ok(&r, &s, plen);
        }
        free(br);
        free(bi);
        ab->ok[3] = decode_resampled(wr, wi, wn, 1.0 + eps, &s.p, fs, 1, &det,
                                     det.window_start, &r)
                    && payload_ok(&r, &s, plen);
    }
    free(wr);
    free(wi);

    float *tr = NULL, *ti = NULL;
    size_t tn = 0;
    copy_window(&s, &det, &tr, &ti, &tn);
    if (tr && ti && tn > 0) {
        const double frac = clock_ppm * 1e-6;
        ab->ok[4] = decode_resampled(tr, ti, tn, 1.0 / (1.0 + frac), &s.p, fs,
                                     1, &det, det.window_start, &r)
                    && payload_ok(&r, &s, plen);
    }
    free(tr);
    free(ti);

    synth_free(&s);
    return 0;
}
#endif /* LIBLORA_PROFILE */

/* ── Config / auto-range ─────────────────────────────────────────────────── */

typedef struct {
    int    sf;
    int    cr;
    size_t plen;
    uint32_t bw_hz;
    uint32_t fs;
    int    trials;
    double snr_lo, snr_hi, snr_step;
    uint64_t base_seed;
    int    json;
    double clock_ppm;
    double carrier_only_hz;
    double oracle_error_ppm;
    int    mode;
#ifdef LIBLORA_PROFILE
    int    diag;
#endif
} opts_t;

/* Default in-band SNR sweep ranges per SF (high to low).  The measured
 * SF7-12 points move 3 dB per SF; SF5/6 extrapolate that trend and are
 * unmeasured. */
static void auto_snr(int sf, double *lo, double *hi, double *step) {
    *step = -1.0;
    *lo = -2.0 + 3.0 * (double)(7 - sf);
    *hi = *lo - 8.0;
}

static void usage(void) {
    fprintf(stderr,
        "Usage: lora_sensitivity [OPTIONS]\n"
        "  --sf N         Spreading factor (5-12, default: all)\n"
        "  --cr N         Coding rate (1-4, default: 1,4)\n"
        "  --plen N       Payload length (default: 32)\n"
        "  --bw N         Bandwidth in kHz (default: 125)\n"
        "  --fs N         Sample rate in Hz (default: 2500000)\n"
        "  --trials N     Trials per SNR point (default: 100)\n"
        "  --snr-lo F     SNR start (dB, high end)\n"
        "  --snr-hi F     SNR end (dB, low end)\n"
        "  --snr-step F   SNR step (dB, negative)\n"
        "  --seed N       Base seed (default: 42)\n"
        "  --clock-ppm F  Coherent carrier+sample clock offset (default: 0)\n"
        "  --carrier-only-hz F  Carrier offset alone; exact sample clock\n"
        "  --oracle-error-ppm F  Residual clock error left in the oracle arm\n"
        "  --mode M       full | oracle | zero | resampled | ab (default: full)\n"
#ifdef LIBLORA_PROFILE
        "  --diag         Print the C clock prior per trial (profile build only)\n"
        "  --force-prior-ppm F  Replace the predicted clock with -F ppm\n"
#endif
        "  --json         JSON output\n"
    );
}

static int parse_long(const char *s, long lo, long hi, long *out) {
    char *end = NULL;
    const long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < lo || v > hi)
        return -1;
    *out = v;
    return 0;
}

static int parse_double(const char *s, double *out) {
    char *end = NULL;
    const double v = strtod(s, &end);
    if (end == s || *end != '\0' || !isfinite(v))
        return -1;
    *out = v;
    return 0;
}

static int parse_opts(int argc, char **argv, opts_t *o) {
    memset(o, 0, sizeof(*o));
    o->sf = -1;
    o->cr = -1;
    o->plen = 32;
    o->bw_hz = 125000;
    o->fs = 2500000;
    o->trials = 100;
    o->snr_lo = 999.0; /* sentinel: use auto */
    o->snr_hi = 999.0;
    o->snr_step = -1.0;
    o->base_seed = 42;
    o->json = 0;
    o->clock_ppm = 0.0;
    o->carrier_only_hz = 0.0;
    o->oracle_error_ppm = 0.0;
    o->mode = MODE_FULL;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *val = (i + 1 < argc) ? argv[i + 1] : NULL;
        tool_phy_value_t pv;
        const tool_phy_opt_t po = tool_parse_phy_opt(a, val, &pv);
        if (po == TOOL_PHY_BAD) {
            fprintf(stderr, "bad argument: %s\n", a);
            return -1;
        }
        if (po == TOOL_PHY_SF) {
            o->sf = pv.sf;
            i++;
        } else if (po == TOOL_PHY_CR) {
            o->cr = pv.cr;
            i++;
        } else if (po == TOOL_PHY_BW) {
            o->bw_hz = pv.bw_hz;
            i++;
        } else if (po == TOOL_PHY_FS) {
            o->fs = pv.fs;
            i++;
        } else if (!strcmp(a, "--plen") && val) {
            long v;
            if (parse_long(val, 1, LORA_PAYLOAD_MAX, &v) != 0) {
                fprintf(stderr, "bad --plen: want 1..%d\n",
                        (int)LORA_PAYLOAD_MAX);
                return -1;
            }
            o->plen = (size_t)v;
            i++;
        } else if (!strcmp(a, "--trials") && val) {
            long v;
            if (parse_long(val, 1, 1000000, &v) != 0) {
                fprintf(stderr, "bad --trials: want 1..1000000\n");
                return -1;
            }
            o->trials = (int)v;
            i++;
        } else if (!strcmp(a, "--snr-lo") && val) {
            if (parse_double(val, &o->snr_lo) != 0) {
                fprintf(stderr, "bad --snr-lo: %s\n", val);
                return -1;
            }
            i++;
        } else if (!strcmp(a, "--snr-hi") && val) {
            if (parse_double(val, &o->snr_hi) != 0) {
                fprintf(stderr, "bad --snr-hi: %s\n", val);
                return -1;
            }
            i++;
        } else if (!strcmp(a, "--snr-step") && val) {
            if (parse_double(val, &o->snr_step) != 0
                || !(o->snr_step < 0.0)) {
                fprintf(stderr, "bad --snr-step: want a negative number\n");
                return -1;
            }
            i++;
        } else if (!strcmp(a, "--seed") && val) {
            char *end = NULL;
            errno = 0;
            if (val[0] < '0' || val[0] > '9') {
                fprintf(stderr, "bad --seed: %s\n", val);
                return -1;
            }
            const uint64_t seed = (uint64_t)strtoull(val, &end, 0);
            if (errno == ERANGE || end == val || *end) {
                fprintf(stderr, "bad --seed: %s\n", val);
                return -1;
            }
            o->base_seed = seed;
            i++;
        } else if (!strcmp(a, "--clock-ppm") && val) {
            if (parse_double(val, &o->clock_ppm) != 0) {
                fprintf(stderr, "bad --clock-ppm: %s\n", val);
                return -1;
            }
            i++;
        } else if (!strcmp(a, "--carrier-only-hz") && val) {
            if (parse_double(val, &o->carrier_only_hz) != 0) {
                fprintf(stderr, "bad --carrier-only-hz: %s\n", val);
                return -1;
            }
            i++;
#ifdef LIBLORA_PROFILE
        } else if (!strcmp(a, "--diag")) {
            o->diag = 1;
        } else if (!strcmp(a, "--force-prior-ppm") && val) {
            double f;
            if (parse_double(val, &f) != 0) {
                fprintf(stderr, "bad --force-prior-ppm: %s\n", val);
                return -1;
            }
            lora_profile_force_prior(1, -f * 1e-6 / (1.0 + f * 1e-6));
            i++;
#endif
        } else if (!strcmp(a, "--oracle-error-ppm") && val) {
            if (parse_double(val, &o->oracle_error_ppm) != 0) {
                fprintf(stderr, "bad --oracle-error-ppm: %s\n", val);
                return -1;
            }
            i++;
        } else if (!strcmp(a, "--mode") && val) {
            const char *m = val;
            i++;
            if (!strcmp(m, "full"))
                o->mode = MODE_FULL;
            else if (!strcmp(m, "oracle"))
                o->mode = MODE_ORACLE;
            else if (!strcmp(m, "zero"))
                o->mode = MODE_ZERO;
#ifdef LIBLORA_PROFILE
            else if (!strcmp(m, "resampled"))
                o->mode = MODE_RESAMPLED;
            else if (!strcmp(m, "ab"))
                o->mode = MODE_AB;
#endif
            else {
                fprintf(stderr, "unknown mode: %s\n", m);
                return -1;
            }
        } else if (!strcmp(a, "--json")) {
            o->json = 1;
        } else if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            usage();
            exit(0);
        } else {
            fprintf(stderr, "unknown arg: %s\n", a);
            usage();
            return -1;
        }
    }
    if (o->sf != -1 && (o->sf < LORA_SF_MIN || o->sf > LORA_SF_MAX)) {
        fprintf(stderr, "bad --sf: want %d..%d\n", LORA_SF_MIN, LORA_SF_MAX);
        return -1;
    }
    if (o->cr != -1 && (o->cr < 1 || o->cr > 4)) {
        fprintf(stderr, "bad --cr: want 1..4\n");
        return -1;
    }
    if (o->bw_hz != 125000 && o->bw_hz != 250000 && o->bw_hz != 500000) {
        fprintf(stderr, "bad --bw: want 125, 250, or 500 kHz\n");
        return -1;
    }
    if (o->fs == 0 || o->fs % o->bw_hz != 0) {
        fprintf(stderr, "bad --fs %u: want a multiple of bw %u\n", o->fs,
                o->bw_hz);
        return -1;
    }
    return 0;
}

/* ── Main ────────────────────────────────────────────────────────────────── */

int main(int argc, char **argv) {
    opts_t o;
    if (parse_opts(argc, argv, &o) != 0)
        return 1;
    g_carrier_only_hz = o.carrier_only_hz;

    /* Build config list. */
    int sfs[8], n_sf = 0;
    if (o.sf >= 5 && o.sf <= 12) {
        sfs[0] = o.sf;
        n_sf = 1;
    } else {
        for (int s = 5; s <= 12; s++)
            sfs[n_sf++] = s;
    }

    int crs[4], n_cr = 0;
    if (o.cr >= 1 && o.cr <= 4) {
        crs[0] = o.cr;
        n_cr = 1;
    } else {
        crs[0] = 1;
        crs[1] = 4;
        n_cr = 2;
    }

#ifdef LIBLORA_PROFILE
    if (o.mode == MODE_AB) {
        for (int si = 0; si < n_sf; si++) {
            for (int ci = 0; ci < n_cr; ci++) {
                const int sf = sfs[si];
                const int cr = crs[ci];
                double snr_lo, snr_hi, snr_step;
                if (o.snr_lo < 900.0) {
                    snr_lo = o.snr_lo;
                    snr_hi = o.snr_hi;
                    snr_step = o.snr_step;
                } else {
                    auto_snr(sf, &snr_lo, &snr_hi, &snr_step);
                }
                printf("SF%d CR%d BW%u plen=%zu trials=%d clock=%+.1f ppm\n",
                       sf, cr, o.bw_hz / 1000, o.plen, o.trials, o.clock_ppm);
                printf("  SNR(dB)  zero fused mapped redetect oracle  prior(ppm)\n");
                for (double snr = snr_lo; snr >= snr_hi - 0.05;
                     snr += snr_step) {
                    int ok[5] = {0, 0, 0, 0, 0};
                    double eps_sum = 0.0;
                    int eps_n = 0;
                    for (int t = 0; t < o.trials; t++) {
                        tool_rng_t rng;
                        tool_rng_seed(&rng,
                                 o.base_seed
                                     + (uint64_t)(sf * 10000 + cr * 1000)
                                     + (uint64_t)(int)round(snr * 10.0) * 100
                                     + (uint64_t)t);
                        ab_result_t ab;
                        if (run_ab_trial((uint8_t)sf, o.bw_hz, (uint8_t)cr,
                                         o.plen, o.fs, snr, o.clock_ppm,
                                         &rng, &ab) == 0) {
                            for (int k = 0; k < 5; k++)
                                ok[k] += ab.ok[k];
                            eps_sum += 1e6 * ab.eps;
                            eps_n++;
                        }
                    }
                    printf("  %6.1f  %4d %5d %6d %8d %6d  %+8.2f\n", snr,
                           ok[0], ok[1], ok[2], ok[3], ok[4],
                           eps_n ? eps_sum / eps_n : 0.0);
                    fflush(stdout);
                }
                printf("\n");
            }
        }
        return 0;
    }
#endif

    if (o.json)
        printf("[\n");
    int first_json = 1;

    for (int si = 0; si < n_sf; si++) {
        const int sf = sfs[si];
        for (int ci = 0; ci < n_cr; ci++) {
            const int cr = crs[ci];

            double snr_lo, snr_hi, snr_step;
            if (o.snr_lo < 900.0) {
                snr_lo = o.snr_lo;
                snr_hi = o.snr_hi;
                snr_step = o.snr_step;
            } else {
                auto_snr(sf, &snr_lo, &snr_hi, &snr_step);
            }

            if (!o.json)
                printf("SF%d CR%d BW%u plen=%zu trials=%d mode=%s clock=%+.1f ppm\n",
                       sf, cr, o.bw_hz / 1000, o.plen, o.trials,
                       mode_name(o.mode), o.clock_ppm);

            int zero_streak = 0;
            for (double snr = snr_lo; snr >= snr_hi - 0.05; snr += snr_step) {
                int ok = 0;
                for (int t = 0; t < o.trials; t++) {
                    tool_rng_t rng;
                    tool_rng_seed(&rng, o.base_seed + (uint64_t)(sf * 10000 + cr * 1000)
                                 + (uint64_t)(int)round(snr * 10.0) * 100
                                 + (uint64_t)t);
                    ok += run_trial((uint8_t)sf, o.bw_hz, (uint8_t)cr, o.plen,
                                    o.fs, snr, o.clock_ppm, o.oracle_error_ppm,
                                    o.mode, &rng);
#ifdef LIBLORA_PROFILE
                    if (o.diag && o.mode == MODE_FULL)
                        printf("diag t=%d prior=%+.4f ppm truth=%+.4f ppm\n",
                               t, 1e6 * g_diag_prior, -o.clock_ppm);
#endif
                }
                const double per = 1.0 - (double)ok / (double)o.trials;

                if (o.json) {
                    if (!first_json) printf(",\n");
                    first_json = 0;
                    printf("  {\"sf\":%d,\"cr\":%d,\"bw_khz\":%u,\"plen\":%zu,"
                           "\"snr_db\":%.1f,\"ok\":%d,\"trials\":%d,\"per\":%.3f,"
                           "\"mode\":\"%s\",\"clock_ppm\":%.1f}",
                           sf, cr, o.bw_hz / 1000, o.plen, snr, ok, o.trials, per,
                           mode_name(o.mode), o.clock_ppm);
                } else {
                    printf("  SNR %5.1f dB: %3d/%3d ok, PER %.1f%%\n",
                           snr, ok, o.trials, per * 100.0);
                }
                fflush(stdout);

                /* Early stop: if PER is 100% for two consecutive points, done. */
                zero_streak = ok == 0 ? zero_streak + 1 : 0;
                if (zero_streak >= 2)
                    break;
            }
            if (!o.json)
                printf("\n");
        }
    }

    if (o.json)
        printf("\n]\n");
    return 0;
}
