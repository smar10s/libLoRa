/* test_symbols.c -- encoder symbol gate against hardware captures.
 *
 * Each ``.sym`` file (test/vectors/symbols/) is the raw dechirped symbol
 * stream a real SX1262 put on the air, recovered from a golden capture by the
 * Python oracle's alignment (see python/tools/dump_capture_symbols.py).  This
 * gate compares ``lora_encode_symbols`` against it with the FEC chain out of
 * the assertion path, exactly as the Python
 * ``test_encode_symbols_match_capture`` does:
 *
 *   - estimate the global integer residual-CFO shift from the header plus the
 *     first payload block, then apply it (decisions.md D3);
 *   - compare the reduced-rate header (and LDRO payload) on its sf-2 data bits;
 *   - skip the final interleave block, whose SX1262 filler is don't-care
 *     (decisions.md D5).
 */

#include "liblora/mod.h"
#include "test_util.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef SYMBOLS_DIR
#define SYMBOLS_DIR "test/vectors/symbols"
#endif

#define EXPECTED_SYMBOLS 204

typedef struct {
    char name[160];
    int sf;
    uint32_t bw_hz;
    int cr;
    uint8_t payload[LORA_PAYLOAD_MAX];
    size_t payload_len;
    size_t n;
    uint16_t *symbols;
} symvec_t;

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
        return c - 'A' + 10;
    return -1;
}

static int load_sym(const char *path, symvec_t *v) {
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    memset(v, 0, sizeof(*v));

    char line[4096];
    int header_done = 0;
    while (!header_done && fgets(line, sizeof(line), f)) {
        if (line[0] == '#')
            continue;
        if (strncmp(line, "symbols", 7) == 0) {
            header_done = 1;
            break;
        }
        char hex[600];
        if (sscanf(line, "name %159s", v->name) == 1)
            continue;
        if (sscanf(line, "sf %d", &v->sf) == 1)
            continue;
        if (sscanf(line, "bw_hz %u", &v->bw_hz) == 1)
            continue;
        if (sscanf(line, "cr %d", &v->cr) == 1)
            continue;
        if (sscanf(line, "payload_hex %599s", hex) == 1) {
            size_t hl = strlen(hex);
            v->payload_len = hl / 2;
            if (v->payload_len > LORA_PAYLOAD_MAX) {
                fclose(f);
                return -1;
            }
            for (size_t i = 0; i < v->payload_len; i++) {
                int hi = hex_nibble(hex[2 * i]);
                int lo = hex_nibble(hex[2 * i + 1]);
                if (hi < 0 || lo < 0) {
                    fclose(f);
                    return -1;
                }
                v->payload[i] = (uint8_t)((hi << 4) | lo);
            }
            continue;
        }
        if (sscanf(line, "n_symbols %zu", &v->n) == 1)
            continue;
    }
    if (!header_done || v->n == 0) {
        fclose(f);
        return -1;
    }

    v->symbols = malloc(v->n * sizeof(uint16_t));
    if (!v->symbols) {
        fclose(f);
        return -1;
    }
    for (size_t i = 0; i < v->n; i++) {
        if (fscanf(f, "%hu", &v->symbols[i]) != 1) {
            free(v->symbols);
            v->symbols = NULL;
            fclose(f);
            return -1;
        }
    }
    fclose(f);
    return 0;
}

/* Indices where capture and expected differ by more than 1 bin, after a global
 * integer residual-CFO shift estimated from the header + first payload block. */
static size_t count_mismatches(const symvec_t *v, const uint16_t *expected,
                               size_t n_expected, uint32_t N, int ldro) {
    const size_t n = (v->n < n_expected) ? v->n : n_expected;
    const size_t probe = n < (size_t)(8 + v->cr + 4) ? n : (size_t)(8 + v->cr + 4);

    /* Mode of (capture - expected) mod N over the probe. */
    uint32_t *counts = calloc(N, sizeof(uint32_t));
    uint32_t shift = 0, best = 0;
    for (size_t i = 0; i < probe; i++) {
        const uint32_t d = (uint32_t)((v->symbols[i] + N - expected[i]) % N);
        if (++counts[d] > best) {
            best = counts[d];
            shift = d;
        }
    }
    free(counts);

    const int eff = v->sf - 2;
    const uint32_t M_red = 1u << eff;
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t a = (uint32_t)((v->symbols[i] + N - shift) % N);
        uint32_t b = expected[i];
        uint32_t M = N;
        if (v->sf > 6 && (i < 8 || ldro)) {
            M = M_red;
            a = (a / 4) % M_red;
            b = (b / 4) % M_red;
        }
        uint32_t d = (a + M - (b % M)) % M;
        if (d > M - d)
            d = M - d;
        if (d > 1)
            bad++;
    }
    return bad;
}

static int run_one(const char *path) {
    symvec_t v;
    if (load_sym(path, &v) != 0) {
        TEST_FAIL("%s: load failed", path);
        return -1;
    }

    const lora_params_t p = lora_params((uint8_t)v.sf, v.bw_hz, (uint8_t)v.cr);
    uint16_t expected[LORA_SYMBOLS_MAX];
    size_t n_expected = 0;
    if (lora_encode_symbols(v.payload, v.payload_len, &p, expected, LORA_SYMBOLS_MAX,
                            &n_expected)
        != 0) {
        TEST_FAIL("%s: encode failed", v.name);
        free(v.symbols);
        return -1;
    }

    int rc = 0;
    if (n_expected != v.n) {
        TEST_FAIL("%s: expected %zu symbols, capture has %zu", v.name, n_expected,
                  v.n);
        rc = -1;
    } else {
        const uint32_t N = 1u << v.sf;
        const bool ldro = lora_ldro(&p);
        const size_t final_start = n_expected - (size_t)(v.cr + 4);
        /* Count mismatches only outside the final block (D5). */
        symvec_t trimmed = v;
        trimmed.n = final_start;
        const size_t bad = count_mismatches(&trimmed, expected, n_expected, N,
                                            ldro ? 1 : 0);
        if (bad != 0) {
            TEST_FAIL("%s: %zu symbol mismatches outside the final block", v.name,
                      bad);
            rc = -1;
        }
    }
    free(v.symbols);
    return rc;
}

int main(void) {
    TEST_BEGIN("encoder symbols vs captures");
    DIR *d = opendir(SYMBOLS_DIR);
    if (!d) {
        TEST_FAIL("cannot open %s (run python/tools/dump_capture_symbols.py)",
                  SYMBOLS_DIR);
        TEST_SUMMARY();
        return TEST_EXIT();
    }

    int n_ok = 0, n_bad = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        const size_t len = strlen(ent->d_name);
        if (len < 4 || strcmp(ent->d_name + len - 4, ".sym") != 0)
            continue;
        char path[4096];
        const int pn = snprintf(path, sizeof path, "%s/%s", SYMBOLS_DIR,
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

    if (n_bad == 0 && n_ok == EXPECTED_SYMBOLS)
        TEST_PASS();
    else if (n_ok + n_bad != EXPECTED_SYMBOLS)
        TEST_FAIL("expected %d vectors, found %d (%d failed)",
                  EXPECTED_SYMBOLS, n_ok + n_bad, n_bad);
    else
        TEST_FAIL("%d vectors, %d failed", n_ok + n_bad, n_bad);
    TEST_SUMMARY();
    return TEST_EXIT();
}
