/* capture_io.h -- read a golden capture (.iq + .json sidecar) into float IQ.
 *
 * Header-only so the diagnostic tools can share it without a new library
 * target.  The .json parsing is deliberately a substring scan, not a real JSON
 * parser: the sidecars are machine-written with a fixed shape, and a tool that
 * reads them must not grow a dependency.
 *
 * Capture format: 2.5 MSPS, 12-bit, int16 interleaved little-endian,
 * left-justified x16, DC-centred.
 *
 * The IQ read is chunked.  A 255 B SF12/BW125 capture is ~144 MB on disk and
 * expands to ~288 MB of float, so holding the raw and the float form at once
 * would not fit the Pluto's ~274 MB.  Chunking bounds the raw side to one
 * block.
 */

#ifndef LIBLORA_TOOLS_CAPTURE_IO_H
#define LIBLORA_TOOLS_CAPTURE_IO_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint8_t  sf;
    uint32_t bw_hz;
    uint8_t  cr;
    uint32_t fs;
    uint32_t rf_hz;  /* RF carrier the capture was tuned to */
    uint8_t  payload[256];
    size_t   payload_len;
    float   *re, *im;
    size_t   n;
} capture_t;

static int cap_json_int(const char *buf, const char *key, long *out) {
    const char *p = strstr(buf, key);
    if (!p)
        return -1;
    p = strchr(p, ':');
    if (!p)
        return -1;
    *out = strtol(p + 1, NULL, 10);
    return 0;
}

static int cap_json_str(const char *buf, const char *key, char *out, size_t cap) {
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

static int cap_hex_nibble(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
        return c - 'A' + 10;
    return -1;
}

static int cap_hex_ok(const char *s) {
    const size_t n = strlen(s);
    if (n == 0 || (n & 1u) != 0)
        return 0;
    for (size_t i = 0; i < n; i++)
        if (cap_hex_nibble(s[i]) < 0)
            return 0;
    return 1;
}

static void capture_free(capture_t *c) {
    free(c->re);
    free(c->im);
    c->re = c->im = NULL;
    c->n = 0;
}

/* Resample in place by (1 + eps) with linear interpolation, length preserved.
 * Mirrors acquire._resample / the C resample(), and exists so a tool can apply
 * receiver-level clock calibration *before* timing a decode.
 *
 * D6 charges the clock search to the receiver, not to the decoder: the decoder
 * budget is measured at a known sample clock.  A capture from a real TX/RX pair
 * carries a real clock offset, so a decoder measured on the raw capture is
 * measuring the wrong thing -- or failing outright, since the split decode path
 * has no clock search at all.
 *
 * The operation is in place.  For ``scale < 1`` the source index is below the
 * destination, so walk down; for ``scale > 1`` walk up.  A source index may
 * equal the destination (when the fraction is near 0 or 1), so read both taps
 * before writing.  Avoiding a second full-size buffer lets the largest golden
 * captures fit the Pluto's memory. */
__attribute__((unused))
static void capture_resample(capture_t *c, double eps) {
    if (eps == 0.0 || c->n == 0)
        return;
    const size_t n = c->n;
    const double scale = 1.0 + eps;

#define CAP_RESAMPLE_AT(i)                                                    \
    do {                                                                      \
        const double t_ = (double)(i) * scale;                                \
        if (t_ < 0.0 || t_ > (double)(n - 1)) {                               \
            c->re[i] = 0.0f;                                                  \
            c->im[i] = 0.0f;                                                  \
            break;                                                            \
        }                                                                     \
        const size_t i0_ = (size_t)t_;                                        \
        const float frac_ = (float)(t_ - (double)i0_);                        \
        const size_t i1_ = (i0_ + 1 < n) ? i0_ + 1 : n - 1;                   \
        const float ar_ = c->re[i0_], ai_ = c->im[i0_];                       \
        const float br_ = c->re[i1_], bi_ = c->im[i1_];                       \
        c->re[i] = ar_ * (1.0f - frac_) + br_ * frac_;                        \
        c->im[i] = ai_ * (1.0f - frac_) + bi_ * frac_;                        \
    } while (0)

    if (scale < 1.0) {
        for (size_t i = n; i-- > 0;)
            CAP_RESAMPLE_AT(i);
    } else {
        for (size_t i = 0; i < n; i++)
            CAP_RESAMPLE_AT(i);
    }
#undef CAP_RESAMPLE_AT
}

/* Load ``iq_path`` and its .json sidecar.  Returns 0 on success; on failure
 * writes a reason to stderr and leaves *c zeroed. */
static int capture_load(const char *iq_path, capture_t *c) {
    memset(c, 0, sizeof(*c));

    char json_path[4096];
    snprintf(json_path, sizeof(json_path), "%s", iq_path);
    char *dot = strrchr(json_path, '.');
    if (!dot) {
        fprintf(stderr, "capture: %s has no extension\n", iq_path);
        return -1;
    }
    snprintf(dot, sizeof(json_path) - (size_t)(dot - json_path), ".json");

    FILE *jf = fopen(json_path, "r");
    if (!jf) {
        fprintf(stderr, "capture: cannot open sidecar %s\n", json_path);
        return -1;
    }
    fseek(jf, 0, SEEK_END);
    const long jsz = ftell(jf);
    rewind(jf);
    char *jbuf = malloc((size_t)jsz + 1);
    if (!jbuf || fread(jbuf, 1, (size_t)jsz, jf) != (size_t)jsz) {
        free(jbuf);
        fclose(jf);
        fprintf(stderr, "capture: cannot read %s\n", json_path);
        return -1;
    }
    jbuf[jsz] = '\0';
    fclose(jf);

    long sf = 0, bw_khz = 0, cr = 0, fs = 0, rf_hz = 0;
    char phex[600];
    /* Golden vectors carry payload_hex; other capture sidecars may carry
     * expected_hex and leave payload_hex null.  Accept either, and reject a
     * null or malformed string. */
    int have_hex = cap_json_str(jbuf, "\"payload_hex\"", phex, sizeof(phex)) == 0
                   && cap_hex_ok(phex);
    if (!have_hex)
        have_hex = cap_json_str(jbuf, "\"expected_hex\"", phex,
                                sizeof(phex)) == 0
                   && cap_hex_ok(phex);
    const int have = cap_json_int(jbuf, "\"sf\"", &sf) == 0
                     && cap_json_int(jbuf, "\"bw_khz\"", &bw_khz) == 0
                     && cap_json_int(jbuf, "\"cr\"", &cr) == 0
                     && cap_json_int(jbuf, "\"sample_rate_hz\"", &fs) == 0
                     && cap_json_int(jbuf, "\"freq_hz\"", &rf_hz) == 0
                     && have_hex;
    free(jbuf);
    if (!have) {
        fprintf(stderr, "capture: %s missing required fields\n", json_path);
        return -1;
    }

    const size_t plen = strlen(phex) / 2;
    if (plen < 1 || plen > sizeof(c->payload)) {
        fprintf(stderr, "capture: bad payload_hex length in %s\n", json_path);
        return -1;
    }
    for (size_t i = 0; i < plen; i++) {
        const int hi = cap_hex_nibble(phex[2 * i]);
        const int lo = cap_hex_nibble(phex[2 * i + 1]);
        if (hi < 0 || lo < 0) {
            fprintf(stderr, "capture: bad hex in %s\n", json_path);
            return -1;
        }
        c->payload[i] = (uint8_t)((hi << 4) | lo);
    }

    FILE *f = fopen(iq_path, "rb");
    if (!f) {
        fprintf(stderr, "capture: cannot open %s\n", iq_path);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    const long bytes = ftell(f);
    rewind(f);
    if (bytes <= 0 || bytes % 4 != 0) {
        fclose(f);
        fprintf(stderr, "capture: %s is not interleaved int16 pairs\n", iq_path);
        return -1;
    }
    const size_t n = (size_t)bytes / 4;

    /* One block of raw at a time, so peak is the float arrays plus 64 KB. */
    enum { BLK = 8192 };
    int16_t raw[2 * BLK];
    c->re = malloc(n * sizeof(float));
    c->im = malloc(n * sizeof(float));
    if (!c->re || !c->im) {
        fclose(f);
        capture_free(c);
        fprintf(stderr, "capture: out of memory for %zu samples (%.1f MB)\n", n,
                (double)n * 8.0 / 1048576.0);
        return -1;
    }
    size_t got = 0;
    while (got < n) {
        const size_t want = (n - got < BLK) ? (n - got) : BLK;
        if (fread(raw, sizeof(int16_t), 2 * want, f) != 2 * want) {
            fclose(f);
            capture_free(c);
            fprintf(stderr, "capture: short read on %s\n", iq_path);
            return -1;
        }
        for (size_t i = 0; i < want; i++) {
            c->re[got + i] = (float)raw[2 * i] / 32768.0f;
            c->im[got + i] = (float)raw[2 * i + 1] / 32768.0f;
        }
        got += want;
    }
    fclose(f);

    c->sf = (uint8_t)sf;
    c->bw_hz = (uint32_t)bw_khz * 1000u;
    c->cr = (uint8_t)cr;
    c->fs = (uint32_t)fs;
    c->rf_hz = (uint32_t)rf_hz;
    c->payload_len = plen;
    c->n = n;
    return 0;
}

#endif /* LIBLORA_TOOLS_CAPTURE_IO_H */
