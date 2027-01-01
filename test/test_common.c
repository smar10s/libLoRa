/* test_common.c -- primitives: whitening, CRC, header checksum, Gray, params. */

#include "liblora/common.h"
#include "test_util.h"
#include "phy_opt.h"
#include "sync_opt.h"

#include <string.h>

static void test_whitening_table(void) {
    TEST_BEGIN("whitening sequence");
    /* Spot values from the 255 B capture, plus the sum of all 255 bytes. */
    uint8_t w = LORA_WHITENING_SEED;
    uint8_t at67 = 0, at254 = 0;
    uint32_t sum = 0;
    for (int i = 0; i < 255; i++) {
        if (i == 67) at67 = w;
        if (i == 254) at254 = w;
        sum += w;
        w = lora_whitening_next(w);
    }
    bool ok = true;
    ok &= assert_uint_eq(0xFF, LORA_WHITENING_SEED, "w[0]");
    ok &= assert_uint_eq(0xB9, at67, "w[67]");
    ok &= assert_uint_eq(0x7F, at254, "w[254]");
    ok &= assert_uint_eq(32640, sum, "sum(w)");
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("whitening sequence mismatch");
}

static void test_crc16(void) {
    TEST_BEGIN("crc16");
    static const uint8_t check[] = "123456789";
    bool ok = true;
    ok &= assert_uint_eq(0x31C3, lora_crc16(check, 9), "crc16(123456789)");
    ok &= assert_uint_eq(0x0000, lora_crc16(NULL, 0), "crc16(empty)");
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("crc16 mismatch");
}

static void test_payload_crc(void) {
    TEST_BEGIN("payload_crc");
    const uint8_t one[] = {0x5A};
    const uint8_t two[] = {0x5A, 0xC3};
    uint8_t seq[32];
    for (int i = 0; i < 32; i++)
        seq[i] = (uint8_t)i;
    bool ok = true;
    ok &= assert_uint_eq(0x005A, lora_payload_crc(one, 1), "payload_crc(5a)");
    ok &= assert_uint_eq(0x5AC3, lora_payload_crc(two, 2), "payload_crc(5a c3)");
    ok &= assert_uint_eq(0x010E, lora_payload_crc(seq, 32), "payload_crc(00..1f)");
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("payload_crc mismatch");
}

static void test_header_checksum(void) {
    TEST_BEGIN("header_checksum");
    /* h = (payload_len << 4) | (cr << 1 | crc). */
    bool ok = true;
    ok &= assert_uint_eq(0x09, lora_header_checksum((7 << 4) | ((1 << 1) | 1)),
                         "chk(len7,cr1,crc)");
    ok &= assert_uint_eq(0x10, lora_header_checksum((0x1F << 4) | ((2 << 1) | 1)),
                         "chk(len31,cr2,crc)");
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("header_checksum mismatch");
}

static void test_gray(void) {
    TEST_BEGIN("gray round-trip");
    bool ok = true;
    for (uint16_t x = 0; x < 4096; x++) {
        if (lora_gray_decode(lora_gray_encode(x)) != x) {
            ok = false;
            TEST_FAIL("gray round-trip failed at %u", x);
            break;
        }
    }
    if (ok)
        TEST_PASS();
}

static void test_ldro(void) {
    TEST_BEGIN("ldro configs");
    bool ok = true;
    const lora_params_t on11_125 = lora_params(11, 125000, 1);
    const lora_params_t on12_125 = lora_params(12, 125000, 1);
    const lora_params_t on12_250 = lora_params(12, 250000, 1);
    const lora_params_t off11_250 = lora_params(11, 250000, 1);
    const lora_params_t off12_500 = lora_params(12, 500000, 1);
    ok &= assert_uint_eq(1, lora_ldro(&on11_125), "sf11/bw125");
    ok &= assert_uint_eq(1, lora_ldro(&on12_125), "sf12/bw125");
    ok &= assert_uint_eq(1, lora_ldro(&on12_250), "sf12/bw250");
    ok &= assert_uint_eq(0, lora_ldro(&off11_250), "sf11/bw250");
    ok &= assert_uint_eq(0, lora_ldro(&off12_500), "sf12/bw500");
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("ldro mismatch");
}

static void test_params_valid(void) {
    TEST_BEGIN("params_valid");
    const lora_params_t good = lora_params(7, 125000, 1);
    const lora_params_t good_sf5 = lora_params(5, 125000, 1);
    const lora_params_t bad_sf = lora_params(4, 125000, 1);
    const lora_params_t bad_bw = lora_params(7, 200000, 1);
    const lora_params_t bad_cr = lora_params(7, 125000, 5);
    lora_params_t no_crc = lora_params(7, 125000, 1);
    no_crc.has_crc = false;
    lora_params_t no_preamble = lora_params(7, 125000, 1);
    no_preamble.preamble_len = 0;
    bool ok = true;
    ok &= assert_uint_eq(1, (uint64_t)(lora_params_valid(&good) == 0), "good");
    ok &= assert_uint_eq(1, (uint64_t)(lora_params_valid(&good_sf5) == 0),
                         "good sf5");
    ok &= assert_uint_eq(1, (uint64_t)(lora_params_valid(&bad_sf) != 0), "bad sf");
    ok &= assert_uint_eq(1, (uint64_t)(lora_params_valid(&bad_bw) != 0), "bad bw");
    ok &= assert_uint_eq(1, (uint64_t)(lora_params_valid(&bad_cr) != 0), "bad cr");
    ok &= assert_uint_eq(1, (uint64_t)(lora_params_valid(&no_preamble) != 0),
                         "preamble 0");
    ok &= assert_uint_eq(1, (uint64_t)(lora_params_valid(&no_crc) == 0),
                         "crc off is a valid PHY configuration");
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("params_valid mismatch");
}

static void test_params_defaults(void) {
    TEST_BEGIN("params constructor sets the documented defaults");
    const lora_params_t p = lora_params(9, 250000, 3);
    bool ok = true;
    ok &= assert_uint_eq(9, p.sf, "sf");
    ok &= assert_uint_eq(250000, p.bw_hz, "bw");
    ok &= assert_uint_eq(3, p.cr, "cr");
    ok &= assert_uint_eq(1, p.has_crc, "has_crc");
    ok &= assert_uint_eq(0, p.allow_crc_off, "allow_crc_off");
    ok &= assert_uint_eq(0x12, p.sync_word, "sync_word");
    ok &= assert_uint_eq(8, p.preamble_len, "preamble_len at SF9");
    ok &= assert_uint_eq(12, lora_params(5, 125000, 1).preamble_len,
                         "preamble_len at SF5");
    for (int w = 0; w < 256; w++)
        ok &= assert_uint_eq(w == 0x12, lora_sync_accepts(&p, (uint8_t)w),
                             "accept set is the private byte only");
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("defaults mismatch");
}

static void test_sync_accept_set(void) {
    TEST_BEGIN("sync accept set: zeroed is empty, add and all");
    lora_params_t p;
    memset(&p, 0, sizeof(p));
    bool ok = true;
    for (int w = 0; w < 256; w++)
        ok &= assert_uint_eq(0, lora_sync_accepts(&p, (uint8_t)w), "zeroed");
    lora_sync_accept_add(&p, 0x34);
    lora_sync_accept_add(&p, 0x2B);
    for (int w = 0; w < 256; w++)
        ok &= assert_uint_eq(w == 0x34 || w == 0x2B,
                             lora_sync_accepts(&p, (uint8_t)w), "two bytes");
    lora_sync_accept_all(&p);
    for (int w = 0; w < 256; w++)
        ok &= assert_uint_eq(1, lora_sync_accepts(&p, (uint8_t)w), "all");
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("accept set mismatch");
}

static void test_sync_bins(void) {
    TEST_BEGIN("sync byte to chirp values, eight bins per nibble step");
    uint16_t b[2];
    bool ok = true;
    lora_sync_bins(0x12, 7, b);
    ok &= assert_uint_eq(8, b[0], "0x12 hi");
    ok &= assert_uint_eq(16, b[1], "0x12 lo");
    lora_sync_bins(0x2B, 7, b);
    ok &= assert_uint_eq(16, b[0], "0x2B hi");
    ok &= assert_uint_eq(88, b[1], "0x2B lo");
    lora_sync_bins(0x6F, 5, b);
    ok &= assert_uint_eq(16, b[0], "sf5 wrap hi");
    ok &= assert_uint_eq(24, b[1], "sf5 wrap lo");
    /* Nibbles 8..F count down from zero, as SX1262 captures read. */
    lora_sync_bins(0x2B, 12, b);
    ok &= assert_uint_eq(16, b[0], "sf12 0x2B hi");
    ok &= assert_uint_eq(4056, b[1], "sf12 0x2B lo");
    lora_sync_bins(0x2B, 40, b);
    ok &= assert_uint_eq(0, b[0], "bad sf hi");
    ok &= assert_uint_eq(0, b[1], "bad sf lo");
    lora_sync_bins(0x8F, 12, b);
    ok &= assert_uint_eq(4032, b[0], "sf12 0x8F hi");
    ok &= assert_uint_eq(4088, b[1], "sf12 0x8F lo");
    lora_sync_bins(0x9A, 8, b);
    ok &= assert_uint_eq(200, b[0], "sf8 0x9A hi");
    ok &= assert_uint_eq(208, b[1], "sf8 0x9A lo");
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("sync bins mismatch");
}

static void test_tool_sync_option(void) {
    TEST_BEGIN("--sync option: list, any, and bad input");
    lora_params_t p = lora_params(7, 125000, 1);
    bool ok = true;
    ok &= assert_uint_eq(0, (uint64_t)(tool_parse_sync("0x34,43", &p) != 0), "list");
    for (int w = 0; w < 256; w++)
        ok &= assert_uint_eq(w == 0x34 || w == 43, lora_sync_accepts(&p, (uint8_t)w),
                             "list replaces the default");
    ok &= assert_uint_eq(0, (uint64_t)(tool_parse_sync("any", &p) != 0), "any");
    ok &= assert_uint_eq(1, lora_sync_accepts(&p, 0xA7), "any accepts");
    static const char *BAD[] = {"", "0x100", "-1", "0x12,", "0x12;0x34", "x"};
    for (size_t i = 0; i < sizeof(BAD) / sizeof(BAD[0]); i++) {
        lora_params_t q = lora_params(7, 125000, 1);
        ok &= assert_uint_eq(1, (uint64_t)(tool_parse_sync(BAD[i], &q) != 0), BAD[i]);
        ok &= assert_uint_eq(1, lora_sync_accepts(&q, 0x12), "bad input leaves the set");
    }
    ok &= assert_uint_eq(0, (uint64_t)(tool_parse_sync_tx("0x2B", &p) != 0), "tx");
    ok &= assert_uint_eq(0x2B, p.sync_word, "tx byte");
    ok &= assert_uint_eq(1, (uint64_t)(tool_parse_sync_tx("0x12,0x34", &p) != 0), "tx list");
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("option parse mismatch");
}

static void test_tool_phy_option(void) {
    TEST_BEGIN("PHY options: sf/bw/cr/fs/freq and bad input");
    lora_params_t p = lora_params(7, 125000, 1);
    uint32_t fs = 2500000;
    uint64_t freq = 915000000;
    bool ok = true;
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--sf", "5", &p, &fs, &freq) == 1), "sf");
    ok &= assert_uint_eq(5, p.sf, "sf value");
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--bw", "250", &p, &fs, &freq) == 1), "bw");
    ok &= assert_uint_eq(250000, p.bw_hz, "bw value");
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--cr", "3", &p, &fs, &freq) == 1), "cr");
    ok &= assert_uint_eq(3, p.cr, "cr value");
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--fs", "1000000", &p, &fs, &freq) == 1), "fs");
    ok &= assert_uint_eq(1000000, fs, "fs value");
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--freq", "868000000", &p, &fs, &freq) == 1), "freq");
    ok &= assert_uint_eq(868000000, freq, "freq value");
    ok &= assert_uint_eq(0, (uint64_t)(tool_apply_phy_opt("--plen", "32", &p, &fs, &freq) != 0), "not a PHY option");
    ok &= assert_uint_eq(0, (uint64_t)(tool_apply_phy_opt("--freq", "1", &p, &fs, NULL) != 0), "unsupported freq");
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--sf", NULL, &p, &fs, &freq) < 0), "missing sf");
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--sf", "abc", &p, &fs, &freq) < 0), "bad sf");
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--sf", "-1", &p, &fs, &freq) < 0), "negative sf");
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--bw", "0", &p, &fs, &freq) < 0), "bad bw");
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--bw", "0.0005", &p, &fs, &freq) < 0), "tiny bw");
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--bw", "4294967.3", &p, &fs, &freq) < 0), "huge bw");
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--cr", "999", &p, &fs, &freq) < 0), "bad cr");
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--fs", "-1", &p, &fs, &freq) < 0), "bad fs");
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--fs", "4294967296", &p, &fs, &freq) < 0), "overflow fs");
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--freq", "abc", &p, &fs, &freq) < 0), "bad freq");
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--freq", "-1", &p, &fs, &freq) < 0), "negative freq");
    ok &= assert_uint_eq(1, (uint64_t)(tool_apply_phy_opt("--freq", "18446744073709551616", &p, &fs, &freq) < 0), "overflow freq");
    tool_phy_value_t v;
    ok &= assert_uint_eq(TOOL_PHY_BW, tool_parse_phy_opt("--bw", "250", &v), "bw id");
    ok &= assert_uint_eq(250000, v.bw_hz, "raw bw");
    ok &= assert_uint_eq(TOOL_PHY_NONE, tool_parse_phy_opt("--x", "1", &v), "unknown id");
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("PHY option parse mismatch");
}

int main(void) {
    test_tool_phy_option();
    test_tool_sync_option();
    test_params_defaults();
    test_sync_accept_set();
    test_sync_bins();
    test_whitening_table();
    test_crc16();
    test_payload_crc();
    test_header_checksum();
    test_gray();
    test_ldro();
    test_params_valid();
    TEST_SUMMARY();
    return TEST_EXIT();
}
