/* lora_rx.c -- capture IQ from the Pluto via the shesha daemon and decode it
 * with libLoRa, for the C decoder interop gate (RAK TX -> Pluto RX).
 *
 * Mirrors liblora/pluto.py::capture() + liblora/acquire.demodulate() at the
 * protocol level: configure IQ mode with the RX LO offset above the carrier,
 * stream frames, digitally remove the offset to DC-centre, and run the C
 * acquisition decoder.  Prints "READY" on stdout once the first frame arrives
 * so the driver can trigger the RAK transmit, then "DECODED <hex> crc=<n>" or
 * "NODECODE".  ``--sync`` sets the accepted sync bytes.
 *
 * The daemon interaction is the dependency-free C client in
 * ../shesha/client/c. */

#include "liblora/liblora.h"
#include "phy_opt.h"
#include "sync_opt.h"
#include "tool_util.h"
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
            "          [--gain DB] [--lo-offset HZ] [--capture-bw HZ]\n"
            "          [--duration S] [--host H] [--port P] [--dump PATH]\n"
            "          [--sync 0xNN[,0xNN...]|any]\n",
            argv0);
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

static int parse_double(const char *s, double *out) {
    char *end = NULL;
    const double v = strtod(s, &end);
    if (end == s || *end != '\0' || !isfinite(v))
        return -1;
    *out = v;
    return 0;
}

static int16_t clamp_i16(float v) {
    if (!isfinite(v))
        return 0;
    if (v > 32767.0f)
        v = 32767.0f;
    if (v < -32768.0f)
        v = -32768.0f;
    return (int16_t)v;
}

static void restore_daemon(shesha_client_t *c, bool have_st,
                           const shesha_status_t *st) {
    shesha_client_subscribe(c, 0);
    if (!have_st)
        return;
    if ((uint8_t)st->daemon_mode != (uint8_t)SHESHA_MODE_IQ)
        shesha_client_set_mode(c, (shesha_mode_t)st->daemon_mode);
    /* Bandwidth before rate: in a derived-rate mode the bandwidth sets the
     * rate, and the daemon rejects a rate that does not match it. */
    if (st->bw_hz)
        shesha_client_set_bw(c, st->bw_hz);
    if (st->sample_rate_hz)
        shesha_client_set_sample_rate(c, st->sample_rate_hz);
    if (st->freq_hz)
        shesha_client_set_freq(c, st->freq_hz);
    shesha_client_set_gain(c, st->gain_db);
    shesha_client_set_agc(c, st->agc_mode);
    if (st->iq_bits == SHESHA_IQ_BITS_8 || st->iq_bits == SHESHA_IQ_BITS_12)
        shesha_client_set_iq_bits(c, st->iq_bits);
}

int main(int argc, char **argv) {
    lora_params_t p = lora_params(7, 125000, 1);
    uint32_t fs = 2500000;
    uint64_t freq = 915000000;
    float gain = 12.0f;
    long lo_offset = -1;
    long capture_bw = -1;
    double duration = -1.0;
    bool lo_offset_set = false;
    bool capture_bw_set = false;
    bool duration_set = false;
    const char *host = SHESHA_DEFAULT_HOST;
    uint16_t port = SHESHA_DEFAULT_PORT;
    const char *dump_path = NULL;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *val = (i + 1 < argc) ? argv[i + 1] : NULL;
        const int prc = tool_apply_phy_opt(a, val, &p, &fs, &freq);
        if (prc < 0) {
            usage(argv[0]);
            return 2;
        }
        if (prc > 0) {
            i++;
            continue;
        }
        if (!strcmp(a, "--gain") && val) {
            double v;
            if (parse_double(val, &v) != 0 || !isfinite((float)v)) {
                fprintf(stderr, "bad --gain: want a finite number\n");
                return 2;
            }
            gain = (float)v;
            i++;
        } else if (!strcmp(a, "--lo-offset") && val) {
            if (parse_long_range(val, 0, 2147483647L, &lo_offset) != 0) {
                fprintf(stderr, "bad --lo-offset: want 0..2147483647\n");
                return 2;
            }
            lo_offset_set = true;
            i++;
        } else if (!strcmp(a, "--capture-bw") && val) {
            if (parse_long_range(val, 0, 2147483647L, &capture_bw) != 0) {
                fprintf(stderr, "bad --capture-bw: want 0..2147483647\n");
                return 2;
            }
            capture_bw_set = true;
            i++;
        } else if (!strcmp(a, "--duration") && val) {
            if (parse_double(val, &duration) != 0 || !(duration > 0.0)) {
                fprintf(stderr, "bad --duration: want a positive number\n");
                return 2;
            }
            duration_set = true;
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
            if (tool_parse_sync(val, &p) != 0) {
                fprintf(stderr, "bad --sync: want bytes like 0x12,0x34 or any\n");
                return 2;
            }
            i++;
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (lora_params_valid(&p) != 0 || fs == 0 || fs % p.bw_hz != 0) {
        fprintf(stderr, "bad params: sf=%u bw=%u cr=%u fs=%u\n", p.sf, p.bw_hz, p.cr,
                fs);
        return 2;
    }
    if (freq == 0) {
        fprintf(stderr, "bad --freq: must be nonzero\n");
        return 2;
    }
    if (!lo_offset_set)
        lo_offset = (long)(p.bw_hz * 6 / 10);
    if (lo_offset < 200000)
        lo_offset = 200000;
    if (!capture_bw_set)
        capture_bw = (long)(2 * p.bw_hz);
    if (capture_bw < 200000)
        capture_bw = 200000;
    if (!duration_set)
        duration = 3.0;
    const double total_samples = duration * (double)fs;
    if (!(total_samples >= 1.0)
        || total_samples > (double)((SIZE_MAX - (1u << 20)) / 3u)) {
        fprintf(stderr, "bad --duration: too long at fs %u\n", fs);
        return 2;
    }

    const int bits = 12;
    /* 12-bit wire is 3 bytes/sample; leave a megabyte of slack. */
    const size_t cap =
        shesha_iq_bytes(bits, (size_t)total_samples) + (1u << 20);
    uint8_t *packed = malloc(cap);
    if (!packed) {
        fprintf(stderr, "oom\n");
        return 1;
    }

    if ((uint64_t)lo_offset > UINT64_MAX - freq) {
        fprintf(stderr, "bad --lo-offset: frequency overflow\n");
        free(packed);
        return 2;
    }
    shesha_client_t *c = shesha_client_new();
    if (!c) {
        fprintf(stderr, "oom\n");
        free(packed);
        return 1;
    }
    if (shesha_client_connect(c, host, port, 3.0) != SHESHA_OK) {
        fprintf(stderr, "connect to shesha daemon at %s:%u failed\n", host, port);
        shesha_client_free(c);
        free(packed);
        return 1;
    }

    shesha_status_t prev;
    memset(&prev, 0, sizeof prev);
    const bool have_st = shesha_client_status(c, &prev) == SHESHA_OK;

    int rc = 0;
    size_t total = 0;
    bool need_restore = true;
    if (shesha_client_set_mode(c, SHESHA_MODE_IQ) != SHESHA_OK
        || shesha_client_set_bw(c, (uint32_t)capture_bw) != SHESHA_OK
        || shesha_client_set_sample_rate(c, fs) != SHESHA_OK
        || shesha_client_set_iq_bits(c, bits) != SHESHA_OK
        || shesha_client_set_freq(c, freq + (uint64_t)lo_offset) != SHESHA_OK
        || shesha_client_set_agc(c, 0) != SHESHA_OK
        || shesha_client_set_gain(c, gain) != SHESHA_OK) {
        fprintf(stderr, "capture configure failed\n");
        goto cleanup;
    }
    /* A set_freq write re-converges the AD9361 baseband DC tracker.  Starting
     * IQ mode before it settles records a strong decaying transient that
     * false-locks the detector before the frame arrives.  Wait for the tracker
     * to settle before subscribing, as clock_survey.py and the Python capture
     * do (docs/validation.md#hardware-rig). */
    struct timespec settle = { .tv_sec = 0, .tv_nsec = 150000000L };
    while (nanosleep(&settle, &settle) != 0 && errno == EINTR)
        ;
    if (shesha_client_subscribe(c, SHESHA_SUBSCRIBE_IQ) != SHESHA_OK) {
        fprintf(stderr, "capture subscribe failed\n");
        goto cleanup;
    }

    const double t0 = tool_now_s();
    bool ready_sent = false;
    while (tool_now_s() - t0 < duration) {
        shesha_iq_frame_t f;
        const int got = shesha_client_iq_rx_next(c, &f, 1000);
        if (got < 0)
            break;
        if (got == 0)
            continue;
        if (!ready_sent) {
            printf("READY\n");
            fflush(stdout);
            ready_sent = true;
        }
        const size_t bytes = shesha_iq_bytes(bits, f.n_samples);
        if (total + bytes <= cap) {
            memcpy(packed + total, f.samples, bytes);
            total += bytes;
        }
        shesha_iq_frame_free(&f);
    }

    /* Restore daemon state (iq_rx leaves the subscription active otherwise). */
    restore_daemon(c, have_st, &prev);
    need_restore = false;

    const size_t n = total / shesha_iq_bytes(bits, 1);
    fprintf(stderr, "CAP n=%zu gaps=%llu dropped=%llu\n", n,
            (unsigned long long)shesha_client_gaps(c),
            (unsigned long long)shesha_client_dropped(c));
    if (n == 0) {
        printf("NODECODE rc=%d\n", rc);
        goto cleanup;
    }

    int16_t *raw = malloc(2 * n * sizeof(int16_t));
    float *re = malloc(n * sizeof(float));
    float *im = malloc(n * sizeof(float));
    if (!raw || !re || !im) {
        free(raw);
        free(re);
        free(im);
        fprintf(stderr, "oom\n");
        rc = 0;
        goto cleanup;
    }
    shesha_iq_unpack(packed, n, bits, raw);
    /* Remove the RX LO offset to DC-centre, mirroring pluto.capture(). */
    for (size_t i = 0; i < n; i++) {
        const double ph = 2.0 * M_PI * (double)lo_offset * (double)i / (double)fs;
        const float cph = (float)cos(ph), sph = (float)sin(ph);
        const float xr = (float)raw[2 * i] / 2048.0f;
        const float xi = (float)raw[2 * i + 1] / 2048.0f;
        re[i] = xr * cph - xi * sph;
        im[i] = xr * sph + xi * cph;
    }
    free(raw);

    if (dump_path) {
        FILE *f = fopen(dump_path, "wb");
        if (!f) {
            fprintf(stderr, "cannot open --dump %s\n", dump_path);
        } else {
            for (size_t i = 0; i < n; i++) {
                const int16_t o[2] = {clamp_i16(re[i] * 32768.0f),
                                      clamp_i16(im[i] * 32768.0f)};
                if (fwrite(o, sizeof(int16_t), 2, f) != 2) {
                    fprintf(stderr, "dump write failed: %s\n", dump_path);
                    break;
                }
            }
            fclose(f);
        }
    }

    lora_decode_result_t r;
    rc = lora_decode_iq(re, im, n, &p, fs, (uint32_t)freq, &r, 1);
    free(re);
    free(im);
    if (rc == 1) {
        char hex[2 * LORA_PAYLOAD_MAX + 1];
        for (size_t i = 0; i < r.payload_len; i++)
            snprintf(hex + 2 * i, 3, "%02X", r.payload[i]);
        hex[2 * r.payload_len] = '\0';
        printf("DECODED %s crc=%d sync=0x%02X\n", hex, r.crc_ok ? 1 : 0,
               r.sync_word);
    } else {
        printf("NODECODE rc=%d\n", rc);
    }

cleanup:
    if (need_restore)
        restore_daemon(c, have_st, &prev);
    shesha_client_disconnect(c);
    shesha_client_free(c);
    free(packed);
    return rc == 1 ? 0 : 1;
}
