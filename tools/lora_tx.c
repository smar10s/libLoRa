/* lora_tx.c -- encode a payload with libLoRa and transmit it via the shesha
 * daemon, for the C encoder interop gate (Pluto TX -> RAK RX).
 *
 * The daemon interaction is the dependency-free C client in
 * ../shesha/client/c; this tool does the PHY-side work (float -> int12
 * scaling) that the Python liblora/tx.py does, then packs and streams. */

#include "liblora/liblora.h"
#include "phy_opt.h"
#include "sync_opt.h"
#include "shesha/client.h"
#include "shesha/iq.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s [--sf N] [--bw KHZ] [--cr N] [--fs HZ] [--freq HZ]\n"
            "          [--atten DB] [--payload HEX] [--repeat N]\n"
            "          [--host H] [--port P] [--sync 0xNN] [--preamble N]\n"
            "          [--dump PATH]\n",
            argv0);
}

static int parse_double(const char *s, double *out) {
    char *end = NULL;
    const double v = strtod(s, &end);
    if (end == s || *end != '\0' || !isfinite(v))
        return -1;
    *out = v;
    return 0;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int parse_hex(const char *hex, uint8_t *out, size_t cap, size_t *len) {
    const size_t hl = strlen(hex);
    if (hl == 0 || (hl & 1) != 0 || hl / 2 > cap)
        return -1;
    for (size_t i = 0; i < hl / 2; i++) {
        const int hi = hex_nibble(hex[2 * i]);
        const int lo = hex_nibble(hex[2 * i + 1]);
        if (hi < 0 || lo < 0)
            return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    *len = hl / 2;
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
    lora_params_t p = lora_params(7, 125000, 1);
    uint32_t fs = 2500000;
    uint64_t freq = 915000000;
    float atten = -20.0f;
    int repeat = 1;
    const char *host = SHESHA_DEFAULT_HOST;
    uint16_t port = SHESHA_DEFAULT_PORT;
    const char *dump_path = NULL;
    const char *hex = "000102030405060708090a0b0c0d0e0f"
                      "101112131415161718191a1b1c1d1e1f";
    bool preamble_set = false;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *val = (i + 1 < argc) ? argv[i + 1] : NULL;
        const int prc = tool_apply_phy_opt(a, val, &p, &fs, &freq);
        if (prc < 0) {
            usage(argv[0]);
            return 2;
        }
        if (prc > 0) {
            if (!strcmp(a, "--sf") && !preamble_set)
                p.preamble_len = (p.sf <= 6) ? 12u : 8u;
            i++;
            continue;
        }
        if (!strcmp(a, "--atten") && val) {
            double v;
            if (parse_double(val, &v) != 0 || fabs(v) > 89.75) {
                fprintf(stderr, "bad --atten: want -89.75..89.75\n");
                return 2;
            }
            atten = (float)v;
            i++;
        } else if (!strcmp(a, "--payload") && val) {
            hex = val;
            i++;
        } else if (!strcmp(a, "--repeat") && val) {
            long v;
            if (parse_long_range(val, 1, 100000, &v) != 0) {
                fprintf(stderr, "bad --repeat: want 1..100000\n");
                return 2;
            }
            repeat = (int)v;
            i++;
        } else if (!strcmp(a, "--host") && val) {
            if (!*val) {
                fprintf(stderr, "bad --host: empty\n");
                return 2;
            }
            host = val;
            i++;
        } else if (!strcmp(a, "--port") && val) {
            long v;
            if (parse_long_range(val, 1, 65535, &v) != 0) {
                fprintf(stderr, "bad --port: want 1..65535\n");
                return 2;
            }
            port = (uint16_t)v;
            i++;
        } else if (!strcmp(a, "--dump") && val) {
            dump_path = val;
            i++;
        } else if (!strcmp(a, "--sync") && val) {
            if (tool_parse_sync_tx(val, &p) != 0) {
                fprintf(stderr, "bad --sync: want one byte, 0x00..0xFF\n");
                return 2;
            }
            i++;
        } else if (!strcmp(a, "--preamble") && val) {
            long pre;
            if (parse_long_range(val, 1, 255, &pre) != 0) {
                fprintf(stderr, "bad --preamble: want 1..255\n");
                return 2;
            }
            p.preamble_len = (uint8_t)pre;
            preamble_set = true;
            i++;
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    uint8_t payload[LORA_PAYLOAD_MAX];
    size_t payload_len = 0;
    if (parse_hex(hex, payload, sizeof(payload), &payload_len) != 0) {
        fprintf(stderr, "bad --payload hex\n");
        return 2;
    }
    if (lora_params_valid(&p) != 0 || fs == 0 || fs % p.bw_hz != 0) {
        fprintf(stderr, "bad params: sf=%u bw=%u cr=%u fs=%u\n", p.sf, p.bw_hz,
                p.cr, fs);
        return 2;
    }
    if (freq == 0) {
        fprintf(stderr, "bad --freq: must be nonzero\n");
        return 2;
    }

    uint16_t symbols[LORA_SYMBOLS_MAX];
    size_t n_sym = 0;
    if (lora_encode_symbols(payload, payload_len, &p, symbols, LORA_SYMBOLS_MAX, &n_sym) != 0) {
        fprintf(stderr, "encode failed\n");
        return 1;
    }

    const size_t n_samp = lora_modulate_sample_count(&p, fs, n_sym);
    if (n_samp == 0) {
        fprintf(stderr, "modulate size failed\n");
        return 1;
    }
    float *re = malloc(n_samp * sizeof(float));
    float *im = malloc(n_samp * sizeof(float));
    if (!re || !im) {
        fprintf(stderr, "oom\n");
        free(re);
        free(im);
        return 1;
    }
    size_t n_out = 0;
    if (lora_modulate(symbols, n_sym, &p, fs, re, im, n_samp, &n_out) != 0) {
        fprintf(stderr, "modulate failed\n");
        free(re);
        free(im);
        return 1;
    }

    /* Full-scale to signed 12-bit (mirrors liblora/tx.py::_to_int12). */
    float peak = 1e-9f;
    for (size_t i = 0; i < n_out; i++) {
        if (fabsf(re[i]) > peak)
            peak = fabsf(re[i]);
        if (fabsf(im[i]) > peak)
            peak = fabsf(im[i]);
    }
    const float scale = 2047.0f / peak;
    int16_t *iq = malloc(n_out * 2 * sizeof(int16_t));
    if (!iq) {
        fprintf(stderr, "oom\n");
        free(re);
        free(im);
        return 1;
    }
    for (size_t i = 0; i < n_out; i++) {
        long ri = lroundf(re[i] * scale);
        long qi = lroundf(im[i] * scale);
        if (ri > 2047)
            ri = 2047;
        if (ri < -2048)
            ri = -2048;
        if (qi > 2047)
            qi = 2047;
        if (qi < -2048)
            qi = -2048;
        iq[2 * i] = (int16_t)ri;
        iq[2 * i + 1] = (int16_t)qi;
    }

    const int bits = 12;
    const size_t one_len = shesha_iq_bytes(bits, n_out);
    const size_t packed_len = one_len * (size_t)repeat;
    uint8_t *packed = malloc(packed_len);
    if (!packed) {
        fprintf(stderr, "oom\n");
        free(re);
        free(im);
        free(iq);
        return 1;
    }
    /* Tile the waveform ``repeat`` times in one stream.  The daemon's first
     * copy is often shredded by a TX startup gap, so a clean copy later in the
     * stream is what the receiver decodes (matches liblora/tx.py's copies). */
    for (int r = 0; r < repeat; r++)
        shesha_iq_pack(iq, n_out, bits, packed + (size_t)r * one_len);

    int rc = 0;
    if (dump_path) {
        FILE *f = fopen(dump_path, "wb");
        if (!f) {
            fprintf(stderr, "dump failed: %s\n", dump_path);
            rc = 1;
            goto cleanup;
        }
        if (fwrite(packed, 1, packed_len, f) != packed_len) {
            fprintf(stderr, "dump failed: %s\n", dump_path);
            fclose(f);
            rc = 1;
            goto cleanup;
        }
        fclose(f);
        printf("wrote %zu packed bytes to %s\n", packed_len, dump_path);
    }

    shesha_client_t *client = shesha_client_new();
    if (!client) {
        fprintf(stderr, "oom\n");
        rc = 1;
        goto cleanup;
    }
    if (shesha_client_connect(client, host, port, 3.0) != SHESHA_OK) {
        fprintf(stderr, "connect to shesha daemon at %s:%u failed\n", host, port);
        shesha_client_free(client);
        rc = 1;
        goto cleanup;
    }

    const uint32_t daemon_bw = (3 * p.bw_hz > 1000000u) ? 3 * p.bw_hz : 1000000u;
    const shesha_transmit_opts_t opts = {
        .bits = bits,
        .sample_rate_hz = fs,
        .bw_hz = daemon_bw,
        .freq_hz = freq,
        .atten_db = atten,
        .chunk_samples = 4096,
    };

    printf("sf%u bw%uk cr%u len=%zu symbols=%zu samples=%zu copies=%d\n", p.sf,
           p.bw_hz / 1000, p.cr, payload_len, n_sym, n_out, repeat);
    const int64_t pushed =
        shesha_client_iq_transmit(client, packed, packed_len, &opts);
    if (pushed < 0) {
        fprintf(stderr, "transmit failed: %lld\n", (long long)pushed);
        rc = 1;
    } else {
        printf("pushed %lld samples\n", (long long)pushed);
        /* The daemon emits asynchronously from a bounded ring.  Keep the
         * connection open until the stream has drained; disconnecting early
         * truncates the packet tail (worst for the shortest packets). */
        const double stream_s = (double)pushed / (double)fs;
        struct timespec ts;
        ts.tv_sec = (time_t)stream_s;
        ts.tv_nsec = (long)((stream_s - (double)ts.tv_sec + 0.5) * 1e9);
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec++;
            ts.tv_nsec -= 1000000000L;
        }
        nanosleep(&ts, NULL);
    }

    shesha_tx_stats_t st;
    if (shesha_client_tx_stats(client, &st) == SHESHA_OK) {
        printf("tx stats: emitted=%llu underruns=%u iq_starved=%u "
               "iq_push_rejects=%u\n",
               (unsigned long long)st.emitted, st.underruns, st.iq_starved,
               st.iq_push_rejects);
    }
    shesha_client_disconnect(client);
    shesha_client_free(client);

cleanup:
    free(re);
    free(im);
    free(iq);
    free(packed);
    return rc;
}
