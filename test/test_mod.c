/* test_mod.c -- encoder: symbol counts, reference symbols, and a modulate ->
 * dechirp round-trip through the FFT backend. */

#include "liblora/fft.h"
#include "liblora/mod.h"
#include "test_util.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Total symbol count for representative (sf, bw_khz, cr, payload_len).  These
 * equal the SX1262 time-on-air symbol count and are pinned against the Python
 * oracle's _total_symbol_count (see test_common for the primitives). */
typedef struct {
    uint8_t sf;
    uint32_t bw_hz;
    uint8_t cr;
    size_t payload_len;
    size_t n_symbols;
} count_case_t;

static const count_case_t COUNTS[] = {
    {7, 125000, 1, 1, 13},
    {7, 125000, 1, 32, 58},
    {7, 125000, 1, 255, 378},
    {7, 125000, 4, 32, 88},
    {7, 125000, 4, 255, 600},
    {5, 125000, 1, 32, 78},
    {5, 125000, 4, 255, 832},
    {6, 125000, 1, 32, 68},
    {6, 125000, 4, 255, 696},
    {9, 250000, 2, 32, 56},
    {11, 125000, 1, 32, 48},
    {11, 125000, 4, 255, 464},
    {12, 125000, 2, 1, 14},
    {12, 125000, 2, 32, 50},
    {12, 250000, 4, 255, 416},
    {12, 500000, 4, 32, 56},
};

static void test_symbol_counts(void) {
    TEST_BEGIN("encode_symbols counts");
    bool ok = true;
    uint8_t payload[LORA_PAYLOAD_MAX];
    for (size_t i = 0; i < LORA_PAYLOAD_MAX; i++)
        payload[i] = (uint8_t)i;
    for (size_t c = 0; c < sizeof(COUNTS) / sizeof(COUNTS[0]); c++) {
        const count_case_t *t = &COUNTS[c];
        const lora_params_t p = lora_params(t->sf, t->bw_hz, t->cr);
        uint16_t syms[LORA_SYMBOLS_MAX];
        size_t n = 0;
        int rc = lora_encode_symbols(payload, t->payload_len, &p, syms, LORA_SYMBOLS_MAX, &n);
        if (rc != 0) {
            ok = false;
            TEST_FAIL("encode failed sf%u bw%u cr%u len%zu", t->sf, t->bw_hz,
                      t->cr, t->payload_len);
            continue;
        }
        if (n != t->n_symbols) {
            ok = false;
            TEST_FAIL("sf%u bw%u cr%u len%zu: expected %zu symbols, got %zu",
                      t->sf, t->bw_hz, t->cr, t->payload_len, t->n_symbols, n);
        }
        const uint32_t N = 1u << t->sf;
        for (size_t i = 0; i < n; i++) {
            if (syms[i] >= N) {
                ok = false;
                TEST_FAIL("symbol %zu out of range: %u >= %u", i, syms[i], N);
                break;
            }
        }
    }
    if (ok)
        TEST_PASS();
}

static void test_reference_symbols(void) {
    TEST_BEGIN("encode_symbols vs Python oracle (sf7/bw125/cr1)");
    uint8_t payload[32];
    for (int i = 0; i < 32; i++)
        payload[i] = (uint8_t)i;
    const lora_params_t p = lora_params(7, 125000, 1);
    static const uint16_t expected[24] = {
        32, 76, 28, 12, 112, 100, 96, 8, 74, 85, 74, 85, 6, 6, 115, 85, 108,
        98, 71, 115, 24, 60, 18, 91,
    };
    uint16_t syms[LORA_SYMBOLS_MAX];
    size_t n = 0;
    bool ok = (lora_encode_symbols(payload, 32, &p, syms, LORA_SYMBOLS_MAX, &n) == 0);
    for (size_t i = 0; ok && i < 24; i++)
        ok &= assert_uint_eq(expected[i], syms[i], "symbol");
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("reference symbol mismatch");
}

/* Fold os samples/chip to the chip rate and dechirp against ``ref`` (the
 * preamble chirp), returning the FFT argmax bin. */
static int dechirp_bin(const float *re, const float *im, size_t off, uint32_t N,
                       uint32_t os, const float *refr, const float *refi,
                       lora_fft_plan *plan) {
    float *mr = lora_fft_alloc(N);
    float *mi = lora_fft_alloc(N);
    float *fr = lora_fft_alloc(N);
    float *fi = lora_fft_alloc(N);
    for (uint32_t n = 0; n < N; n++) {
        double sr = 0.0, si = 0.0;
        for (uint32_t j = 0; j < os; j++) {
            const size_t idx = off + (size_t)n * os + j;
            sr += re[idx];
            si += im[idx];
        }
        sr /= os;
        si /= os;
        mr[n] = (float)(sr * refr[n] + si * refi[n]);
        mi[n] = (float)(si * refr[n] - sr * refi[n]);
    }
    lora_fft_forward(plan, mr, mi, fr, fi);
    int best = 0;
    float best_mag = -1.0f;
    for (uint32_t n = 0; n < N; n++) {
        const float mag = fr[n] * fr[n] + fi[n] * fi[n];
        if (mag > best_mag) {
            best_mag = mag;
            best = (int)n;
        }
    }
    lora_fft_free(mr);
    lora_fft_free(mi);
    lora_fft_free(fr);
    lora_fft_free(fi);
    return best;
}

static void test_modulate_dechirp(void) {
    TEST_BEGIN("modulate -> dechirp recovers symbols (sf7/bw125/cr1)");
    const lora_params_t p = lora_params(7, 125000, 1);
    const uint32_t fs = 2500000;
    const uint32_t N = 1u << p.sf;
    const uint32_t os = fs / p.bw_hz;
    const uint32_t sps = N * os;

    uint8_t payload[32];
    for (int i = 0; i < 32; i++)
        payload[i] = (uint8_t)i;
    uint16_t syms[LORA_SYMBOLS_MAX];
    size_t n_sym = 0;
    if (lora_encode_symbols(payload, 32, &p, syms, LORA_SYMBOLS_MAX, &n_sym) != 0) {
        TEST_FAIL("encode failed");
        return;
    }
    const size_t total = lora_modulate_sample_count(&p, fs, n_sym);
    float *re = malloc(total * sizeof(float));
    float *im = malloc(total * sizeof(float));
    size_t n_out = 0;
    if (lora_modulate(syms, n_sym, &p, fs, re, im, total, &n_out) != 0) {
        free(re);
        free(im);
        TEST_FAIL("modulate failed");
        return;
    }

    /* Exact chip-rate reference: modulate at os=1 (fs == bw) and take the
     * first preamble chirp (upchirp symbol 0).  This is the same reference a
     * chip-rate dechirp uses, without duplicating the chirp formula here. */
    const uint32_t fs_chip = p.bw_hz;
    uint16_t ref_sym[1] = {0};
    const size_t ref_total = lora_modulate_sample_count(&p, fs_chip, 1);
    float *refr = malloc(ref_total * sizeof(float));
    float *refi = malloc(ref_total * sizeof(float));
    size_t ref_n = 0;
    if (lora_modulate(ref_sym, 1, &p, fs_chip, refr, refi, ref_total, &ref_n)
            != 0
        || ref_n < N) {
        free(refr);
        free(refi);
        free(re);
        free(im);
        TEST_FAIL("chip-rate reference modulate failed");
        return;
    }

    lora_fft_plan *plan = lora_fft_plan_create(N);
    /* The SFD quarter is one chip short of 2.25 symbols on the SX1262. */
    const size_t data_off = 12 * sps + sps / 4 - os;
    bool ok = (n_out == total);
    for (size_t k = 0; ok && k < n_sym; k++) {
        const int bin = dechirp_bin(re, im, data_off + k * sps, N, os, refr,
                                    refi, plan);
        if (bin != (int)syms[k]) {
            ok = false;
            TEST_FAIL("symbol %zu: dechirp bin %d != %u", k, bin, syms[k]);
        }
    }

    lora_fft_plan_destroy(plan);
    free(refr);
    free(refi);
    free(re);
    free(im);
    if (ok)
        TEST_PASS();
}

static void test_modulate_range_matches_full(void) {
    TEST_BEGIN("modulate_range matches modulate in chunks");
    const lora_params_t p = lora_params(7, 125000, 1);
    const uint32_t fs = 2500000;

    uint8_t payload[32];
    for (int i = 0; i < 32; i++)
        payload[i] = (uint8_t)i;
    uint16_t syms[LORA_SYMBOLS_MAX];
    size_t n_sym = 0;
    if (lora_encode_symbols(payload, 32, &p, syms, LORA_SYMBOLS_MAX, &n_sym) != 0) {
        TEST_FAIL("encode failed");
        return;
    }

    const size_t total = lora_modulate_sample_count(&p, fs, n_sym);
    float *re = malloc(total * sizeof(float));
    float *im = malloc(total * sizeof(float));
    float *rr = malloc(total * sizeof(float));
    float *ri = malloc(total * sizeof(float));
    size_t n_out = 0;
    bool ok = re && im && rr && ri
        && lora_modulate(syms, n_sym, &p, fs, re, im, total, &n_out) == 0
        && n_out == total;

    /* A chunk size that does not divide the frame, so the last chunk is short
     * and a chunk can cross a chirp boundary. */
    const size_t chunk = 1234;
    for (size_t off = 0; ok && off < total; ) {
        size_t k = total - off;
        if (k > chunk)
            k = chunk;
        if (lora_modulate_range(syms, n_sym, &p, fs, off, k,
                                rr + off, ri + off) != 0) {
            ok = false;
            TEST_FAIL("range failed at offset %zu", off);
            break;
        }
        off += k;
    }

    for (size_t i = 0; ok && i < total; i++) {
        if (re[i] != rr[i] || im[i] != ri[i]) {
            ok = false;
            TEST_FAIL("sample %zu differs from full modulate", i);
        }
    }

    /* An out-of-frame range must be rejected, not silently clipped. */
    if (ok && lora_modulate_range(syms, n_sym, &p, fs, total, 1, rr, ri) == 0) {
        ok = false;
        TEST_FAIL("out-of-frame range was accepted");
    }

    free(ri);
    free(rr);
    free(im);
    free(re);
    if (ok)
        TEST_PASS();
}

/* The two chirps after the preamble carry the requested sync byte. */
static void test_modulate_sync_word(void) {
    TEST_BEGIN("modulate places the sync byte's chirps (0x2B, 0x00)");
    static const uint8_t WORDS[2] = {0x2B, 0x00};
    const uint32_t fs = 1000000;
    bool ok = true;
    for (size_t w = 0; ok && w < 2; w++) {
        lora_params_t p = lora_params(7, 125000, 1);
        p.sync_word = WORDS[w];
        const uint32_t N = 1u << p.sf, os = fs / p.bw_hz, sps = N * os;
        uint16_t sym[1] = {0};
        const size_t total = lora_modulate_sample_count(&p, fs, 1);
        float *re = malloc(total * sizeof(float));
        float *im = malloc(total * sizeof(float));
        const size_t ref_total = lora_modulate_sample_count(&p, p.bw_hz, 1);
        float *refr = malloc(ref_total * sizeof(float));
        float *refi = malloc(ref_total * sizeof(float));
        size_t n = 0, ref_n = 0;
        lora_fft_plan *plan = lora_fft_plan_create(N);
        uint16_t want[2];
        lora_sync_bins(p.sync_word, p.sf, want);
        if (!re || !im || !refr || !refi || !plan
            || lora_modulate(sym, 1, &p, fs, re, im, total, &n) != 0
            || lora_modulate(sym, 1, &p, p.bw_hz, refr, refi, ref_total, &ref_n)
                   != 0) {
            ok = false;
            TEST_FAIL("setup failed");
        }
        for (size_t k = 0; ok && k < 2; k++) {
            const int bin = dechirp_bin(re, im, (8 + k) * sps, N, os, refr,
                                        refi, plan);
            if (bin != (int)want[k]) {
                ok = false;
                TEST_FAIL("0x%02X chirp %zu: bin %d != %u", WORDS[w], k, bin,
                          want[k]);
            }
        }
        if (plan)
            lora_fft_plan_destroy(plan);
        free(re);
        free(im);
        free(refr);
        free(refi);
    }
    if (ok)
        TEST_PASS();
}

/* The configured preamble length controls the frame's sample count and the
 * position of the sync chirps. */
static void test_modulate_preamble_len(void) {
    TEST_BEGIN("modulate honours a custom preamble length (16)");
    const uint32_t fs = 2500000;
    lora_params_t p = lora_params(7, 125000, 1);
    p.preamble_len = 16;
    const uint32_t N = 1u << p.sf, os = fs / p.bw_hz, sps = N * os;
    uint16_t syms[1] = {0};
    const size_t want = (16 + 2 + 2) * sps + sps / 4 - os + sps;
    const size_t total = lora_modulate_sample_count(&p, fs, 1);
    float *re = malloc(want * sizeof(float));
    float *im = malloc(want * sizeof(float));
    size_t n = 0;
    bool ok = re && im && total == want
        && lora_modulate(syms, 1, &p, fs, re, im, want, &n) == 0 && n == want;

    const size_t ref_total = lora_modulate_sample_count(&p, p.bw_hz, 1);
    float *refr = malloc(ref_total * sizeof(float));
    float *refi = malloc(ref_total * sizeof(float));
    size_t ref_n = 0;
    lora_fft_plan *plan = lora_fft_plan_create(N);
    uint16_t want_sync[2];
    lora_sync_bins(p.sync_word, p.sf, want_sync);
    ok = ok && refr && refi && plan
        && lora_modulate(syms, 1, &p, p.bw_hz, refr, refi, ref_total, &ref_n)
               == 0;
    for (size_t k = 0; ok && k < 2; k++) {
        const int bin = dechirp_bin(re, im, (16 + k) * sps, N, os, refr, refi,
                                    plan);
        if (bin != (int)want_sync[k]) {
            ok = false;
            TEST_FAIL("sync chirp %zu: bin %d != %u", k, bin, want_sync[k]);
        }
    }
    if (plan)
        lora_fft_plan_destroy(plan);
    free(re);
    free(im);
    free(refr);
    free(refi);
    if (ok)
        TEST_PASS();
    else if (total != want)
        TEST_FAIL("sample count %zu != %zu", total, want);
}

/* A symbol outside 2^sf, or more symbols than any packet carries, is
 * rejected before anything is written.  An oversized count must not wrap
 * the sample count on a 32-bit build. */
static void test_modulate_rejects_bad_symbols(void) {
    TEST_BEGIN("modulate rejects out-of-range symbols and oversized frames");
    const lora_params_t p = lora_params(7, 125000, 1);
    const uint32_t fs = 125000;
    uint16_t syms[4] = {0, 127, 5, 9};
    const size_t total = lora_modulate_sample_count(&p, fs, 4);
    float *re = calloc(total, sizeof(float));
    float *im = calloc(total, sizeof(float));
    float *re_snap = malloc(total * sizeof(float));
    float *im_snap = malloc(total * sizeof(float));
    size_t n = 0;
    bool ok = re && im && re_snap && im_snap
              && lora_modulate(syms, 4, &p, fs, re, im, total, &n) == 0
              && n == total;
    if (ok) {
        memcpy(re_snap, re, total * sizeof(float));
        memcpy(im_snap, im, total * sizeof(float));
    }
    syms[2] = 128; /* 2^7 */
    ok = ok && lora_modulate(syms, 4, &p, fs, re, im, total, &n) != 0
         && lora_modulate_range(syms, 4, &p, fs, 0, total, re, im) != 0
         && n == total
         && memcmp(re, re_snap, total * sizeof(float)) == 0
         && memcmp(im, im_snap, total * sizeof(float)) == 0;
    const size_t max = LORA_SYMBOLS_MAX;
    uint16_t *big = calloc(max + 1, sizeof(uint16_t));
    ok = ok && big
         && lora_modulate_sample_count(&p, fs, max) != 0
         && lora_modulate_sample_count(&p, fs, max + 1) == 0
         && lora_modulate_sample_count(&p, fs, (size_t)-1) == 0
         && lora_modulate(big, max + 1, &p, fs, re, im, total, &n) != 0
         && lora_modulate_range(big, max + 1, &p, fs, 0, total, re, im) != 0
         && n == total
         && memcmp(re, re_snap, total * sizeof(float)) == 0
         && memcmp(im, im_snap, total * sizeof(float)) == 0;
    free(big);
    free(re_snap);
    free(im_snap);
    free(re);
    free(im);
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("a bad symbol or count was accepted");
}

/* The direct chirp phase, as the datasheet-style formula states it.  The
 * modulator uses a faster recurrence; it must match this to float rounding. */
static double ref_phase(uint32_t N, uint32_t os, uint32_t sym, uint32_t n) {
    const double k = (double)n / (double)os;
    const double nf = (double)(N - sym) * (double)os;
    const double coef = (double)sym / (double)N - ((double)n < nf ? 0.5 : 1.5);
    return 2.0 * 3.14159265358979323846 * (k * k / (2.0 * (double)N) + coef * k);
}

static void test_modulate_matches_direct_phase(void) {
    TEST_BEGIN("modulated chirps match the direct phase formula");
    struct { uint8_t sf; uint32_t bw; uint32_t fs; } cases[] = {
        {5, 125000, 2500000}, {7, 500000, 2500000},
        {12, 125000, 125000}, {12, 125000, 2500000},
    };
    double worst = 0.0;
    bool ok = true;
    for (size_t c = 0; c < sizeof cases / sizeof cases[0] && ok; c++) {
        const lora_params_t p = lora_params(cases[c].sf, cases[c].bw, 1);
        const uint32_t N = 1u << p.sf;
        const uint32_t os = cases[c].fs / p.bw_hz;
        const uint32_t sps = N * os;
        /* Edge values: zero, one, the middle, and the last two bins. */
        const uint16_t syms[] = {0, 1, (uint16_t)(N / 2), (uint16_t)(N - 2),
                                 (uint16_t)(N - 1)};
        const size_t n_sym = sizeof syms / sizeof syms[0];
        const size_t total = lora_modulate_sample_count(&p, cases[c].fs, n_sym);
        float *re = malloc(total * sizeof(float));
        float *im = malloc(total * sizeof(float));
        size_t n_out = 0;
        if (!re || !im
            || lora_modulate(syms, n_sym, &p, cases[c].fs, re, im, total,
                             &n_out) != 0) {
            ok = false;
        } else {
            const size_t data0 = total - n_sym * (size_t)sps;
            for (size_t s = 0; s < n_sym; s++) {
                for (uint32_t n = 0; n < sps; n++) {
                    const double ph = ref_phase(N, os, syms[s], n);
                    const size_t at = data0 + s * (size_t)sps + n;
                    const double er = fabs((double)re[at] - cos(ph));
                    const double ei = fabs((double)im[at] - sin(ph));
                    if (er > worst) worst = er;
                    if (ei > worst) worst = ei;
                }
            }
            /* The first preamble up-chirp and the first SFD down-chirp. */
            const size_t sfd = (size_t)(p.preamble_len + 2) * sps;
            for (uint32_t n = 0; n < sps; n++) {
                const double ph = ref_phase(N, os, 0, n);
                double e = fabs((double)re[n] - cos(ph));
                if (e > worst) worst = e;
                e = fabs((double)im[sfd + n] + sin(ph));
                if (e > worst) worst = e;
            }
        }
        free(re);
        free(im);
    }
    if (ok && worst < 1e-5)
        TEST_PASS();
    else
        TEST_FAIL("worst sample error %.3g (ok=%d)", worst, ok ? 1 : 0);
}

int main(void) {
    test_modulate_rejects_bad_symbols();
    test_modulate_preamble_len();
    test_modulate_sync_word();
    test_symbol_counts();
    test_reference_symbols();
    test_modulate_dechirp();
    test_modulate_range_matches_full();
    test_modulate_matches_direct_phase();
    TEST_SUMMARY();
    return TEST_EXIT();
}
