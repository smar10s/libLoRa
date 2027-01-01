/* lora_radio_probe.c -- Pluto TX/RX probe for liblora_radio.
 *
 * Uses only the public liblora_radio API and the Pluto backend, for the
 * hardware gates and the soak.  ``tx`` transmits one frame and waits for the
 * completion.  ``rx`` opens one channel, prints READY once the detector has
 * calibrated, then waits for one decoded packet.  ``--keep-going`` keeps
 * receiving until the duration ends.  Every receive run ends with a SUMMARY
 * line that counts decodes and detections. */

#include "liblora_radio/radio.h"

#include "liblora/demod.h"
#include "phy_opt.h"
#include "sync_opt.h"
#include "tool_util.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s rx|tx|txrx [--sf N] [--bw KHZ] [--cr N] [--fs HZ]\n"
            "          [--freq HZ] [--gain DB] [--lo-offset HZ]\n"
            "          [--capture-bw HZ] [--stream-rate HZ] [--payload HEX]\n"
            "          [--duration S] [--sync 0xNN] [--preamble N]\n"
            "          [--tx-power-dbm DB] [--settle-ms N] [--keep-going]\n"
            "          [--detector-only] [--inline-decode] [--decode-cpu N]\n"
            "          [--status-interval S]\n",
            argv0);
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int parse_hex(const char *hex, uint8_t *out, size_t cap, size_t *len) {
    const size_t hl = strlen(hex);
    if (hl == 0 || (hl & 1u) != 0 || hl / 2 > cap)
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

static int parse_double(const char *s, double *out) {
    char *end = NULL;
    const double v = strtod(s, &end);
    if (end == s || *end != '\0' || !isfinite(v))
        return -1;
    *out = v;
    return 0;
}

static double calibration_timeout_s(const lora_params_t *p) {
    const double cal_s = 80.0 * (double)(1u << p->sf) / (double)p->bw_hz;
    return cal_s * 2.0 + 1.0;
}

static void print_status(const lora_radio_rx_t *rx, double t_s,
                         unsigned decoded) {
    lora_radio_rx_status_t st;
    if (lora_radio_get_rx_status(rx, &st) != 0)
        return;
    printf("STATUS t_s=%.2f backlog=%llu overruns=%llu dropped=%llu "
           "decoded=%u detections=%llu calibrated=%d queued=%zu\n",
           t_s, (unsigned long long)st.backlog_samples,
           (unsigned long long)st.overruns,
           (unsigned long long)st.dropped_windows, decoded,
           (unsigned long long)st.detections,
           st.calibrated ? 1 : 0, st.queued);
    fflush(stdout);
}

static void print_event(const lora_radio_rx_event_t *ev) {
    char hex[2 * LORA_PAYLOAD_MAX + 1];
    for (size_t i = 0; i < ev->payload_len; i++)
        snprintf(hex + 2 * i, 3, "%02X", ev->payload[i]);
    hex[2 * ev->payload_len] = '\0';
    printf("DECODED %s crc=%d sync=0x%02X pre=%d cfo=%.1f snr=%.1f rssi=%.1f "
           "sample=%llu time_ns=%llu\n",
           hex, ev->crc_ok ? 1 : 0, ev->sync_word, ev->preamble_len,
           (double)ev->freq_offset_hz, (double)ev->snr_db,
           (double)ev->rssi_db, (unsigned long long)ev->sample,
           (unsigned long long)ev->time_ns);
    fflush(stdout);
}

static bool wait_calibrated(lora_radio_device_t *dev, lora_radio_rx_t *rx,
                            double deadline) {
    while (tool_now_s() < deadline) {
        lora_radio_rx_status_t st;
        if (lora_radio_get_rx_status(rx, &st) == 0 && st.calibrated) {
            return true;
        }
        lora_radio_rx_event_t ev;
        if (lora_radio_rx_wait(dev, 50, &ev) < 0)
            return false;
    }
    return false;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        usage(argv[0]);
        return 2;
    }
    const char *mode = argv[1];
    if (strcmp(mode, "rx") != 0 && strcmp(mode, "tx") != 0
        && strcmp(mode, "txrx") != 0) {
        usage(argv[0]);
        return 2;
    }

    lora_params_t p = lora_params(7, 125000, 1);
    uint32_t fs = 2500000;
    uint64_t freq = 915000000;
    float gain = 12.0f;
    long lo_offset = -1;
    long capture_bw = -1;
    uint32_t stream_rate = 0;
    double duration = 3.0;
    unsigned settle_ms = 0;
    float tx_power_dbm = -10.0f;
    const char *hex =
        "000102030405060708090A0B0C0D0E0F"
        "101112131415161718191A1B1C1D1E1F";
    bool lo_offset_set = false;
    bool capture_bw_set = false;
    bool preamble_set = false;
    bool keep_going = false;
    bool detector_only = false;
    bool decode_inline = false;
    bool pin_decode_cpu = false;
    int decode_cpu = 0;
    double status_interval = 0.0;

    for (int i = 2; i < argc; i++) {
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
        } else if (!strcmp(a, "--stream-rate") && val) {
            long v;
            if (parse_long_range(val, 1, 2147483647L, &v) != 0) {
                fprintf(stderr, "bad --stream-rate: want 1..2147483647\n");
                return 2;
            }
            stream_rate = (uint32_t)v;
            i++;
        } else if (!strcmp(a, "--payload") && val) {
            hex = val;
            i++;
        } else if (!strcmp(a, "--duration") && val) {
            const bool tx = !strcmp(mode, "tx");
            if (parse_double(val, &duration) != 0
                || (tx ? !(duration >= 0.0) : !(duration > 0.0))) {
                fprintf(stderr, "bad --duration: want a %s number\n",
                        tx ? "non-negative" : "positive");
                return 2;
            }
            i++;
        } else if (!strcmp(a, "--tx-power-dbm") && val) {
            double v;
            if (parse_double(val, &v) != 0 || !isfinite((float)v)) {
                fprintf(stderr, "bad --tx-power-dbm: want a finite number\n");
                return 2;
            }
            tx_power_dbm = (float)v;
            i++;
        } else if (!strcmp(a, "--settle-ms") && val) {
            long v;
            if (parse_long_range(val, 0, 3600000, &v) != 0) {
                fprintf(stderr, "bad --settle-ms: want 0..3600000\n");
                return 2;
            }
            settle_ms = (unsigned)v;
            i++;
        } else if (!strcmp(a, "--sync") && val) {
            if (!strcmp(mode, "tx")) {
                if (tool_parse_sync_tx(val, &p) != 0) {
                    fprintf(stderr, "bad --sync: want one byte\n");
                    return 2;
                }
            } else if (!strcmp(mode, "txrx")) {
                if (tool_parse_sync_tx(val, &p) != 0
                    || tool_parse_sync(val, &p) != 0) {
                    fprintf(stderr, "bad --sync: txrx wants one byte\n");
                    return 2;
                }
            } else {
                if (tool_parse_sync(val, &p) != 0) {
                    fprintf(stderr, "bad --sync: want bytes or any\n");
                    return 2;
                }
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
        } else if (!strcmp(a, "--keep-going")) {
            keep_going = true;
        } else if (!strcmp(a, "--detector-only")) {
            detector_only = true;
        } else if (!strcmp(a, "--inline-decode")) {
            decode_inline = true;
        } else if (!strcmp(a, "--decode-cpu") && val) {
            long v;
            if (parse_long_range(val, 0, 1024, &v) != 0) {
                fprintf(stderr, "bad --decode-cpu: want 0..1024\n");
                return 2;
            }
            decode_cpu = (int)v;
            pin_decode_cpu = true;
            i++;
        } else if (!strcmp(a, "--status-interval") && val) {
            if (parse_double(val, &status_interval) != 0
                || !(status_interval >= 0.0)) {
                fprintf(stderr, "bad --status-interval: want 0 or more\n");
                return 2;
            }
            i++;
        } else {
            usage(argv[0]);
            return 2;
        }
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
    if (!lo_offset_set)
        lo_offset = (long)(p.bw_hz * 6 / 10);
    if (lo_offset < 200000)
        lo_offset = 200000;
    if (!capture_bw_set) {
        const long cover = (long)p.bw_hz + 2 * (long)lo_offset;
        capture_bw = (3 * (long)p.bw_hz > cover) ? 3 * (long)p.bw_hz : cover;
    }
    if (capture_bw < 200000)
        capture_bw = 200000;
    if (stream_rate == 0)
        stream_rate = fs;
    if (stream_rate % p.bw_hz != 0) {
        fprintf(stderr, "stream rate %u is not a multiple of bw %u\n",
                stream_rate, p.bw_hz);
        return 2;
    }
    if ((uint64_t)lo_offset > UINT64_MAX - freq) {
        fprintf(stderr, "bad --lo-offset: frequency overflow\n");
        return 2;
    }

    lora_radio_device_config_t dcfg = {
        .sample_rate_hz = fs,
        .lo_hz = freq + (uint64_t)lo_offset,
        .analog_bw_hz = (uint32_t)capture_bw,
        .rx_gain_db = gain,
        .tx_power_dbm = tx_power_dbm,
    };
    const lora_radio_pluto_options_t opts = {
        .settle_ms = settle_ms,
        .skip_decode = detector_only,
        .decode_inline = decode_inline,
        .pin_decode_cpu = pin_decode_cpu,
        .decode_cpu = decode_cpu,
    };
    lora_radio_device_t *dev = lora_radio_pluto_open(&dcfg, &opts);
    if (!dev) {
        fprintf(stderr, "pluto open failed\n");
        return 1;
    }

    int rc = 1;
    if (!strcmp(mode, "tx")) {
        uint8_t payload[LORA_PAYLOAD_MAX];
        size_t payload_len = 0;
        if (parse_hex(hex, payload, sizeof(payload), &payload_len) != 0) {
            fprintf(stderr, "bad --payload hex\n");
            goto done;
        }
        lora_radio_tx_request_t req;
        memset(&req, 0, sizeof req);
        req.lane = 0;
        req.center_offset_hz = -lo_offset;
        req.phy = p;
        req.gain_db = 0.0f;
        req.payload = payload;
        req.payload_len = payload_len;
        const int src = lora_radio_tx_frame(dev, &req);
        printf("TXDONE status=%d\n", src);
        fflush(stdout);
        rc = src == 0 ? 0 : 1;
    } else {
        lora_radio_channel_config_t ccfg;
        memset(&ccfg, 0, sizeof ccfg);
        ccfg.phy = p;
        ccfg.center_offset_hz = -lo_offset;
        ccfg.stream_rate_hz = stream_rate;
        ccfg.calibration_slots = 0;
        lora_radio_rx_t *rx = NULL;
        const int orc = lora_radio_rx_open(dev, &ccfg, &rx);
        if (orc != 0) {
            fprintf(stderr, "rx_open failed: %d\n", orc);
            goto done;
        }
        if (!strcmp(mode, "txrx")) {
            if (!wait_calibrated(dev, rx,
                                 tool_now_s() + calibration_timeout_s(&p))) {
                fprintf(stderr, "rx did not calibrate before tx\n");
                lora_radio_rx_close(rx);
                goto done;
            }
            uint8_t payload[LORA_PAYLOAD_MAX];
            size_t payload_len = 0;
            if (parse_hex(hex, payload, sizeof(payload), &payload_len) != 0) {
                fprintf(stderr, "bad --payload hex\n");
                lora_radio_rx_close(rx);
                goto done;
            }
            lora_radio_tx_request_t req;
            memset(&req, 0, sizeof req);
            req.lane = 0;
            req.center_offset_hz = -lo_offset;
            req.phy = p;
            req.gain_db = 0.0f;
            req.payload = payload;
            req.payload_len = payload_len;
            const int src = lora_radio_tx_frame(dev, &req);
            printf("TXDONE status=%d\n", src);
            fflush(stdout);
            if (src != 0) {
                lora_radio_rx_close(rx);
                goto done;
            }
        }
        bool ready = false;
        bool have_ev = false;
        unsigned decoded = 0;
        lora_radio_rx_event_t ev;
        const double t0 = tool_now_s();
        double next_status = (status_interval > 0.0) ? t0 + status_interval : 0;
        const double deadline = t0 + duration;
        while (tool_now_s() < deadline) {
            if (!ready) {
                lora_radio_rx_status_t st;
                if (lora_radio_get_rx_status(rx, &st) == 0 && st.calibrated) {
                    printf("READY\n");
                    fflush(stdout);
                    ready = true;
                }
            }
            if (status_interval > 0.0 && tool_now_s() >= next_status) {
                print_status(rx, tool_now_s() - t0, decoded);
                while (next_status <= tool_now_s())
                    next_status += status_interval;
            }
            const double rem = deadline - tool_now_s();
            const int to = rem <= 0.0 ? 0
                : (rem < 0.1 ? 1 : (int)(rem * 1000.0 > 100.0 ? 100.0
                                                              : rem * 1000.0));
            const int got = lora_radio_rx_wait(dev, to, &ev);
            if (got < 0) {
                fprintf(stderr, "rx_wait failed: %d\n", got);
                break;
            }
            if (got == 1) {
                have_ev = true;
                if (!ready) {
                    printf("READY\n");
                    fflush(stdout);
                    ready = true;
                }
                print_event(&ev);
                decoded++;
                if (!keep_going)
                    break;
            }
            if (!ready) {
                lora_radio_rx_status_t st;
                if (lora_radio_get_rx_status(rx, &st) == 0 && st.calibrated) {
                    printf("READY\n");
                    fflush(stdout);
                    ready = true;
                }
            }
        }
        if (status_interval > 0.0)
            print_status(rx, tool_now_s() - t0, decoded);
        lora_radio_rx_status_t st;
        unsigned long long det = 0;
        if (lora_radio_get_rx_status(rx, &st) == 0)
            det = st.detections;
        if (!keep_going && !have_ev) {
            printf("NODECODE\n");
            fflush(stdout);
        }
        /* The detection count separates a detector miss from a decode miss. */
        printf("SUMMARY decoded=%u detections=%llu\n", decoded, det);
        fflush(stdout);
        if (keep_going)
            rc = (decoded > 0 || (detector_only && det > 0)) ? 0 : 1;
        else
            rc = have_ev ? 0 : 1;
        lora_radio_rx_close(rx);
    }

done:
    lora_radio_close(dev);
    return rc;
}
