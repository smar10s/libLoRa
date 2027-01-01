/* test_demod.c -- decoder: symbol-value stream -> payload.
 *
 * The decoder is the independent inverse of the gated encoder, so the primary
 * test is an encode -> decode round-trip across the full SF/BW/CR envelope and
 * the length/LDRO edges.  The capture-derived symbol gate lives in
 * test_demod_vectors.c. */

#include "liblora/demod.h"
#include "liblora/mod.h"
#include "test_util.h"
#include "toa.h"

#include <math.h>

#include <string.h>

/* Sequential payload 00 01 .. (len-1), the golden-vector pattern. */
static void fill_sequential(uint8_t *p, size_t len) {
    for (size_t i = 0; i < len; i++)
        p[i] = (uint8_t)i;
}

static int roundtrip(uint8_t sf, uint32_t bw_hz, uint8_t cr, const uint8_t *payload,
                     size_t len, uint8_t cr_override) {
    const lora_params_t p = lora_params(sf, bw_hz, cr);
    uint16_t syms[LORA_SYMBOLS_MAX];
    size_t n = 0;
    if (lora_encode_symbols(payload, len, &p, syms, LORA_SYMBOLS_MAX, &n) != 0)
        return -1;

    lora_decode_result_t r;
    if (lora_decode_symbols(syms, n, sf, cr_override, lora_ldro(&p), &r) != 0)
        return -2;
    if (r.payload_len != len || memcmp(r.payload, payload, len) != 0)
        return -3;
    if (r.cr != cr)
        return -4;
    if (!r.crc_ok)
        return -5;
    if (r.ldro != lora_ldro(&p))
        return -6; /* the result reports the payload model it decoded */
    return 0;
}

static void test_roundtrip_all_configs(void) {
    TEST_BEGIN("decode round-trip, all SF/BW/CR @ 32 B");
    static const uint32_t BWS[3] = {125000, 250000, 500000};
    uint8_t payload[32];
    fill_sequential(payload, sizeof(payload));
    bool ok = true;
    for (uint8_t sf = 5; sf <= 12; sf++) {
        for (size_t b = 0; b < 3; b++) {
            for (uint8_t cr = 1; cr <= 4; cr++) {
                const int rc = roundtrip(sf, BWS[b], cr, payload, sizeof(payload), 0);
                if (rc != 0) {
                    ok = false;
                    TEST_FAIL("sf%u bw%u cr%u: roundtrip rc=%d", sf, BWS[b], cr, rc);
                }
            }
        }
    }
    if (ok)
        TEST_PASS();
}

static void test_roundtrip_lengths(void) {
    TEST_BEGIN("decode round-trip, lengths 1/2/255 incl. LDRO");
    struct {
        uint8_t sf;
        uint32_t bw_hz;
        uint8_t cr;
        size_t len;
    } cases[] = {
        {7, 125000, 1, 1},   {7, 125000, 1, 2},   {9, 250000, 4, 1},
        {9, 250000, 4, 2},   {12, 125000, 2, 1},  {12, 125000, 2, 2},
        {7, 125000, 1, 255}, {7, 125000, 4, 255}, {11, 125000, 4, 255},
        {12, 125000, 4, 255}, {12, 250000, 4, 255},
        {5, 125000, 4, 255}, {6, 250000, 1, 255},
    };
    bool ok = true;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        uint8_t payload[LORA_PAYLOAD_MAX];
        if (cases[c].len <= 2) {
            payload[0] = 0x5A;
            if (cases[c].len == 2)
                payload[1] = 0xC3;
        } else {
            fill_sequential(payload, cases[c].len);
        }
        const int rc = roundtrip(cases[c].sf, cases[c].bw_hz, cases[c].cr, payload,
                                 cases[c].len, 0);
        if (rc != 0) {
            ok = false;
            TEST_FAIL("sf%u bw%u cr%u len%zu: roundtrip rc=%d", cases[c].sf,
                      cases[c].bw_hz, cases[c].cr, cases[c].len, rc);
        }
    }
    if (ok)
        TEST_PASS();
}

static void test_forced_cr(void) {
    TEST_BEGIN("decode with forced CR (header CR override)");
    uint8_t payload[32];
    fill_sequential(payload, sizeof(payload));
    /* CR4 stream decoded with cr forced to 4 (cr_override != 0). */
    bool ok = roundtrip(7, 125000, 4, payload, sizeof(payload), 4) == 0;
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("forced-CR roundtrip failed");
}

/* A single flipped bit in one symbol is a single flipped bit in one codeword
 * after deinterleaving.  CR3 and CR4 correct it; the header block is CR4
 * regardless of the payload CR. */
static void test_hamming_single_bit_correction(void) {
    TEST_BEGIN("single-bit symbol errors corrected (CR3/CR4)");
    uint8_t payload[32];
    fill_sequential(payload, sizeof(payload));
    const uint8_t crs[] = {3, 4};
    const size_t symbols[] = {0, 4, 8, 12};
    bool ok = true;
    for (size_t c = 0; ok && c < sizeof(crs) / sizeof(crs[0]); c++) {
        const lora_params_t p = lora_params(7, 125000, crs[c]);
        uint16_t syms[LORA_SYMBOLS_MAX];
        size_t n = 0;
        if (lora_encode_symbols(payload, sizeof(payload), &p, syms, LORA_SYMBOLS_MAX, &n)
            != 0) {
            ok = false;
            TEST_FAIL("encode failed at CR%u", crs[c]);
            break;
        }
        for (size_t si = 0; ok && si < sizeof(symbols) / sizeof(symbols[0]);
             si++) {
            for (int bit = 0; ok && bit < 7; bit++) {
                uint16_t corrupted[LORA_SYMBOLS_MAX];
                memcpy(corrupted, syms, n * sizeof(syms[0]));
                corrupted[symbols[si]] ^= (uint16_t)(1u << bit);
                lora_decode_result_t r;
                if (lora_decode_symbols(corrupted, n, 7, 0, false, &r) != 0
                    || r.payload_len != sizeof(payload)
                    || memcmp(r.payload, payload, sizeof(payload)) != 0
                    || !r.crc_ok) {
                    ok = false;
                    TEST_FAIL("CR%u symbol %zu bit %d not corrected", crs[c],
                              symbols[si], bit);
                }
            }
        }
    }
    if (ok)
        TEST_PASS();
}

/* CR4 leaves a double-bit error uncorrected.  The two flips below land in the
 * same codeword (symbol s bit j goes to codeword (s - j - 1) mod 7), so the
 * decoded nibble is wrong and the payload CRC must reject it. */
static void test_hamming_cr4_double_error_not_corrected(void) {
    TEST_BEGIN("CR4 double-bit error is not corrected (CRC rejects)");
    uint8_t payload[32];
    fill_sequential(payload, sizeof(payload));
    const lora_params_t p = lora_params(7, 125000, 4);
    uint16_t syms[LORA_SYMBOLS_MAX];
    size_t n = 0;
    bool ok = lora_encode_symbols(payload, sizeof(payload), &p, syms, LORA_SYMBOLS_MAX, &n)
        == 0;
    if (ok) {
        syms[8] ^= (uint16_t)(1u << 6);
        syms[9] ^= (uint16_t)(1u << 5);
        lora_decode_result_t r;
        ok = lora_decode_symbols(syms, n, 7, 0, false, &r) == 0
            && r.payload_len == sizeof(payload) && !r.crc_ok;
    }
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("double-bit error was accepted or not decoded");
}

static void test_total_symbol_count(void) {
    TEST_BEGIN("total_symbol_count == encoder length");
    static const struct {
        uint8_t sf;
        uint32_t bw_hz;
        uint8_t cr;
        size_t len;
    } cases[] = {
        {7, 125000, 1, 1},   {7, 125000, 1, 32},  {7, 125000, 4, 255},
        {9, 250000, 2, 32},  {11, 125000, 1, 32}, {12, 125000, 2, 32},
        {12, 250000, 4, 255},
    };
    uint8_t payload[LORA_PAYLOAD_MAX];
    fill_sequential(payload, sizeof(payload));
    bool ok = true;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const lora_params_t p = lora_params(cases[c].sf, cases[c].bw_hz, cases[c].cr);
        uint16_t syms[LORA_SYMBOLS_MAX];
        size_t n = 0;
        if (lora_encode_symbols(payload, cases[c].len, &p, syms, LORA_SYMBOLS_MAX, &n) != 0) {
            ok = false;
            TEST_FAIL("encode failed");
            continue;
        }
        const size_t got = lora_total_symbol_count(cases[c].sf, cases[c].cr,
                                                   (uint8_t)cases[c].len, true,
                                                   lora_ldro(&p));
        if (got != n) {
            ok = false;
            TEST_FAIL("sf%u cr%u len%zu: count %zu != encode %zu", cases[c].sf,
                      cases[c].cr, cases[c].len, got, n);
        }
    }
    if (ok)
        TEST_PASS();
}

static void test_invalid_and_short(void) {
    TEST_BEGIN("invalid header and short streams rejected");
    uint16_t zeros[8] = {0};
    lora_decode_result_t r;
    bool ok = true;
    /* A failed decode is LORA_NO_DECODE; a caller error is negative. */
    if (lora_decode_symbols(zeros, 8, 7, 0, false, &r) != LORA_NO_DECODE) {
        ok = false;
        TEST_FAIL("all-zero header accepted");
    }
    if (lora_decode_symbols(zeros, 7, 7, 0, false, &r) != LORA_ERR_INVAL) {
        ok = false;
        TEST_FAIL("7-symbol stream accepted");
    }
    /* A valid header with too few payload symbols must be rejected. */
    uint8_t payload[32];
    fill_sequential(payload, sizeof(payload));
    const lora_params_t p = lora_params(7, 125000, 1);
    uint16_t syms[LORA_SYMBOLS_MAX];
    size_t n = 0;
    lora_encode_symbols(payload, sizeof(payload), &p, syms, LORA_SYMBOLS_MAX, &n);
    if (lora_decode_symbols(syms, 10, 7, 0, false, &r) != LORA_NO_DECODE) {
        ok = false;
        TEST_FAIL("truncated payload accepted");
    }
    if (lora_decode_symbols(syms, n, 7, 5, false, &r) != LORA_ERR_INVAL) {
        ok = false;
        TEST_FAIL("out-of-range forced CR accepted");
    }
    if (lora_decode_symbols(zeros, 8, 5, 0, true, &r) != LORA_ERR_INVAL
        || lora_decode_symbols(zeros, 8, 6, 0, true, &r) != LORA_ERR_INVAL) {
        ok = false;
        TEST_FAIL("forced LDRO accepted at SF5/6");
    }
    lora_header_t hdr;
    if (lora_decode_header(zeros, 8, 7, &hdr) != LORA_NO_DECODE) {
        ok = false;
        TEST_FAIL("header all-zero accepted");
    }
    if (lora_decode_header(zeros, 7, 7, &hdr) != LORA_ERR_INVAL
        || lora_decode_header(NULL, 8, 7, &hdr) != LORA_ERR_INVAL
        || lora_decode_header(zeros, 8, 7, NULL) != LORA_ERR_INVAL
        || lora_decode_header(zeros, 8, 4, &hdr) != LORA_ERR_INVAL) {
        ok = false;
        TEST_FAIL("invalid header arguments");
    }
    if (lora_decode_header(syms, 8, 7, &hdr) != LORA_OK
        || hdr.payload_len != sizeof(payload)) {
        ok = false;
        TEST_FAIL("valid header rejected");
    }
    if (ok)
        TEST_PASS();
}

/* The LDRO flag is a free caller parameter (demod.h:41).  Under LDRO the
 * decoder expects the longer symbol count: SF7/CR4/255 B needs 832 symbols
 * vs 600 without.  Feeding a non-LDRO stream with ldro=true must read the
 * padded tail safely, report the LDRO model, parse the header, and fail CRC
 * rather than accepting it. */
static void test_decode_ldro_low_sf_no_overflow(void) {
    TEST_BEGIN("decode_symbols with LDRO at SF7 rejects non-LDRO stream");
    uint8_t payload[LORA_PAYLOAD_MAX];
    fill_sequential(payload, sizeof(payload));
    const lora_params_t p = lora_params(7, 125000, 4);
    uint16_t syms[LORA_SYMBOLS_MAX];
    memset(syms, 0, sizeof(syms));
    size_t n_enc = 0;
    if (lora_encode_symbols(payload, sizeof(payload), &p, syms,
                            LORA_SYMBOLS_MAX, &n_enc) != 0
        || n_enc != 600
        || lora_total_symbol_count(7, 4, LORA_PAYLOAD_MAX, true, true)
               != LORA_SYMBOLS_MAX) {
        TEST_FAIL("encode_symbols n=%zu", n_enc);
        return;
    }
    lora_decode_result_t r;
    memset(&r, 0, sizeof(r));
    const int rc = lora_decode_symbols(syms, LORA_SYMBOLS_MAX, 7, 4, true, &r);
    if (rc != LORA_OK || !r.ldro || r.payload_len != LORA_PAYLOAD_MAX
        || r.crc_ok)
        TEST_FAIL("rc=%d ldro=%d len=%zu crc=%d", rc, r.ldro, r.payload_len,
                  r.crc_ok);
    else
        TEST_PASS();
}

/* The benchmark tools' time on air, against values worked from the SX1261/2
 * datasheet formula (Rev 1.2, section 6.1.4).  Python pins the same values.
 * The decoder duty gate divides by this, so a wrong overhead moves it. */
static void test_tool_time_on_air(void) {
    TEST_BEGIN("tool time on air matches the datasheet formula");
    static const struct {
        uint8_t sf;
        uint32_t bw;
        uint8_t cr;
        size_t plen;
        double want_s;
    } cases[] = {
        {5, 125000, 1, 32, 0.02464},
        {6, 500000, 1, 32, 0.01104},
        {6, 125000, 4, 255, 0.365696},
        {7, 125000, 1, 32, 0.071936},
        {12, 500000, 1, 255, 1.927168},
        {12, 125000, 4, 255, 14.032896},
    };
    bool ok = true;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const lora_params_t p = lora_params(cases[c].sf, cases[c].bw, cases[c].cr);
        const double got = tool_time_on_air_s(&p, cases[c].plen);
        if (fabs(got - cases[c].want_s) > 1e-9) {
            ok = false;
            TEST_FAIL("sf%u bw%u cr%u %zu B: got %.9f want %.9f", cases[c].sf,
                      cases[c].bw, cases[c].cr, cases[c].plen, got,
                      cases[c].want_s);
        }
    }
    lora_params_t custom = lora_params(7, 125000, 1);
    custom.preamble_len = 16;
    const double want_custom = cases[3].want_s + 8.0 * 128.0 / 125000.0;
    const double got_custom = tool_time_on_air_s(&custom, 32);
    if (fabs(got_custom - want_custom) > 1e-9) {
        ok = false;
        TEST_FAIL("preamble 16: got %.9f want %.9f", got_custom, want_custom);
    }
    if (ok)
        TEST_PASS();
}

int main(void) {
    test_tool_time_on_air();
    test_roundtrip_all_configs();
    test_roundtrip_lengths();
    test_forced_cr();
    test_hamming_single_bit_correction();
    test_hamming_cr4_double_error_not_corrected();
    test_total_symbol_count();
    test_invalid_and_short();
    test_decode_ldro_low_sf_no_overflow();
    TEST_SUMMARY();
    return TEST_EXIT();
}
