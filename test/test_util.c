#include "test_util.h"

#include "liblora/mod.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

test_state g_test_state = {.passed = 0, .failed = 0, .current_test = NULL};

bool assert_uint_eq(uint64_t expected, uint64_t actual, const char *label) {
    if (expected != actual) {
        printf("    %s: expected 0x%llx (%llu), got 0x%llx (%llu)\n",
               label,
               (unsigned long long)expected,
               (unsigned long long)expected,
               (unsigned long long)actual,
               (unsigned long long)actual);
        return false;
    }
    return true;
}

bool assert_float_close(
    const float *expected, const float *actual, size_t n, float tol, const char *label) {
    float worst = 0.0f;
    size_t worst_idx = 0;
    for (size_t i = 0; i < n; i++) {
        const float err = fabsf(expected[i] - actual[i]);
        if (err > worst) {
            worst = err;
            worst_idx = i;
        }
    }
    if (worst > tol) {
        printf("    %s: worst error %.3e at index %zu (expected %.6f, got %.6f)\n",
               label,
               worst,
               worst_idx,
               expected[worst_idx],
               actual[worst_idx]);
        return false;
    }
    return true;
}

void test_rng_seed(test_rng_t *rng, uint32_t seed) {
    rng->state = seed ? seed : 0x12345678u;
}

uint32_t test_rng_next(test_rng_t *rng) {
    uint32_t x = rng->state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng->state = x;
    return x;
}

double test_rng_uniform(test_rng_t *rng) {
    return (double)test_rng_next(rng) / 4294967296.0;
}

static void rng_gaussian_double_pair(test_rng_t *rng, double *g0, double *g1) {
    double u1 = test_rng_uniform(rng);
    if (u1 < 1e-12)
        u1 = 1e-12;
    const double u2 = test_rng_uniform(rng);
    const double radius = sqrt(-2.0 * log(u1));
    const double theta = 2.0 * M_PI * u2;
    *g0 = radius * cos(theta);
    *g1 = radius * sin(theta);
}

void test_rng_gaussian_pair(test_rng_t *rng, float *g0, float *g1) {
    double a = 0.0, b = 0.0;
    rng_gaussian_double_pair(rng, &a, &b);
    *g0 = (float)a;
    *g1 = (float)b;
}

double test_rng_gaussian(test_rng_t *rng) {
    double a = 0.0, b = 0.0;
    rng_gaussian_double_pair(rng, &a, &b);
    return a;
}

void test_rng_bytes(test_rng_t *rng, uint8_t *buf, size_t n) {
    for (size_t i = 0; i < n; i++)
        buf[i] = (uint8_t)(test_rng_next(rng) & 0xFFu);
}

void test_fill_payload(uint8_t *payload, size_t len) {
    if (len <= 2) {
        if (len >= 1)
            payload[0] = 0x5A;
        if (len >= 2)
            payload[1] = 0xC3;
    } else {
        for (size_t i = 0; i < len; i++)
            payload[i] = (uint8_t)i;
    }
}

size_t test_packet_samples(const lora_params_t *params, uint32_t fs,
                           size_t payload_len) {
    if (!params || payload_len < 1 || payload_len > LORA_PAYLOAD_MAX)
        return 0;
    const size_t n_sym = lora_total_symbol_count(
        params->sf, params->cr, (uint8_t)payload_len, params->has_crc,
        lora_ldro(params));
    return lora_modulate_sample_count(params, fs, n_sym);
}

size_t test_synth_packet(const lora_params_t *params, uint32_t fs,
                         const uint8_t *payload, size_t payload_len,
                         float *re, float *im, size_t sample_cap) {
    uint16_t syms[LORA_SYMBOLS_MAX];
    size_t n_sym = 0;
    if (lora_encode_symbols(payload, payload_len, params, syms,
                            LORA_SYMBOLS_MAX, &n_sym) != LORA_OK)
        return 0;
    size_t n = 0;
    if (lora_modulate(syms, n_sym, params, fs, re, im, sample_cap, &n)
        != LORA_OK)
        return 0;
    return n;
}

int test_synth_padded(const lora_params_t *params, uint32_t fs,
                      const uint8_t *payload, size_t payload_len,
                      size_t lead, size_t trail,
                      float **out_re, float **out_im, size_t *out_n) {
    uint16_t syms[LORA_SYMBOLS_MAX];
    size_t n_sym = 0;
    if (lora_encode_symbols(payload, payload_len, params, syms,
                            LORA_SYMBOLS_MAX, &n_sym) != LORA_OK)
        return -1;
    const size_t total = lora_modulate_sample_count(params, fs, n_sym);
    if (total == 0)
        return -1;
    float *re = calloc(lead + total + trail, sizeof(float));
    float *im = calloc(lead + total + trail, sizeof(float));
    if (!re || !im) {
        free(re);
        free(im);
        return -1;
    }
    size_t n_mod = 0;
    if (lora_modulate(syms, n_sym, params, fs, re + lead, im + lead, total,
                      &n_mod) != LORA_OK) {
        free(re);
        free(im);
        return -1;
    }
    *out_re = re;
    *out_im = im;
    *out_n = lead + n_mod + trail;
    return 0;
}

int test_compress_clock(float *re, float *im, size_t n, double eps) {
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
        const double t = (double)i * (1.0 + eps);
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

void test_apply_cfo(float *re, float *im, size_t n, double cfo_hz,
                    uint32_t fs) {
    if (cfo_hz == 0.0)
        return;
    for (size_t i = 0; i < n; i++) {
        const double ph = 2.0 * M_PI * cfo_hz * (double)i / (double)fs;
        const float c = (float)cos(ph), s = (float)sin(ph);
        const float xr = re[i], xi = im[i];
        re[i] = xr * c - xi * s;
        im[i] = xr * s + xi * c;
    }
}

int test_apply_crystal(float *re, float *im, size_t n, double ppm,
                       uint32_t fs, uint32_t rf_hz) {
    if (ppm == 0.0)
        return 0;
    const double eps = ppm * 1e-6;
    if (test_compress_clock(re, im, n, eps) != 0)
        return -1;
    test_apply_cfo(re, im, n, eps * (double)rf_hz, fs);
    return 0;
}

static int json_int(const char *buf, const char *key, long *out) {
    const char *p = strstr(buf, key);
    if (!p)
        return -1;
    p = strchr(p, ':');
    if (!p)
        return -1;
    *out = strtol(p + 1, NULL, 10);
    return 0;
}

static int json_str(const char *buf, const char *key, char *out, size_t cap) {
    const char *p = strstr(buf, key);
    if (!p)
        return -1;
    p = strchr(p, ':');
    if (!p)
        return -1;
    p = strchr(p, '"');
    if (!p)
        return -1;
    p++;
    const char *q = strchr(p, '"');
    if (!q)
        return -1;
    const size_t len = (size_t)(q - p);
    if (len >= cap)
        return -1;
    memcpy(out, p, len);
    out[len] = '\0';
    return 0;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
        return c - 'A' + 10;
    return -1;
}

int test_sidecar_load(const char *iq_path, test_sidecar_t *out) {
    memset(out, 0, sizeof(*out));
    out->preamble_len = -1;
    out->detection_coarse = -1;

    char json_path[4096];
    snprintf(json_path, sizeof(json_path), "%s", iq_path);
    char *dot = strrchr(json_path, '.');
    if (!dot)
        return -1;
    snprintf(dot, sizeof(json_path) - (size_t)(dot - json_path), ".json");

    FILE *jf = fopen(json_path, "r");
    if (!jf)
        return -1;
    fseek(jf, 0, SEEK_END);
    const long jsz = ftell(jf);
    rewind(jf);
    if (jsz < 0) {
        fclose(jf);
        return -1;
    }
    char *buf = malloc((size_t)jsz + 1);
    if (!buf || fread(buf, 1, (size_t)jsz, jf) != (size_t)jsz) {
        free(buf);
        fclose(jf);
        return -1;
    }
    buf[jsz] = '\0';
    fclose(jf);

    long sf = 0, bw_khz = 0, cr = 0, fs = 0, rf_hz = 0;
    char payload_hex[2 * LORA_PAYLOAD_MAX + 1];
    const int have = json_int(buf, "\"sf\"", &sf) == 0
                     && json_int(buf, "\"bw_khz\"", &bw_khz) == 0
                     && json_int(buf, "\"cr\"", &cr) == 0
                     && json_int(buf, "\"sample_rate_hz\"", &fs) == 0
                     && json_int(buf, "\"freq_hz\"", &rf_hz) == 0
                     && json_str(buf, "\"payload_hex\"", payload_hex,
                                 sizeof(payload_hex)) == 0;
    if (have) {
        long pre = 0;
        if (json_int(buf, "\"preamble_len\"", &pre) == 0)
            out->preamble_len = (int)pre;
        long coarse = 0;
        if (json_int(buf, "\"detection_coarse\"", &coarse) == 0)
            out->detection_coarse = coarse;
    }
    free(buf);
    if (!have)
        return -1;
    if (sf < 0 || sf > 255 || bw_khz < 0 || bw_khz > UINT32_MAX / 1000u
        || cr < 0 || cr > 255 || fs < 0 || rf_hz < 0)
        return -1;

    const size_t plen = strlen(payload_hex) / 2;
    if (plen < 1 || plen > LORA_PAYLOAD_MAX || (strlen(payload_hex) & 1u) != 0)
        return -1;
    for (size_t i = 0; i < plen; i++) {
        const int hi = hex_nibble(payload_hex[2 * i]);
        const int lo = hex_nibble(payload_hex[2 * i + 1]);
        if (hi < 0 || lo < 0)
            return -1;
        out->payload[i] = (uint8_t)((hi << 4) | lo);
    }
    out->sf = (uint8_t)sf;
    out->bw_khz = (uint32_t)bw_khz;
    out->cr = (uint8_t)cr;
    out->fs = (uint32_t)fs;
    out->rf_hz = (uint32_t)rf_hz;
    out->payload_len = plen;
    return 0;
}

void test_fill_upchirp(float *re, float *im, uint32_t N, uint32_t os,
                       uint32_t sym) {
    const double nf = (double)(N - sym) * (double)os;
    for (uint32_t n = 0; n < N * os; n++) {
        const double k = (double)n / (double)os;
        const double base = k * k / (2.0 * (double)N);
        const double coef = (double)sym / (double)N
                          - ((double)n < nf ? 0.5 : 1.5);
        const double ph = 2.0 * M_PI * (base + coef * k);
        re[n] = (float)cos(ph);
        im[n] = (float)sin(ph);
    }
}
