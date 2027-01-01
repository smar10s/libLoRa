/* radio_rx.c -- print every LoRa packet heard on one channel.
 *
 * Shows the streaming receive loop on the Pluto/styx backend.  It opens one
 * channel, waits for the detector to calibrate, and then prints each decoded
 * packet until Ctrl-C.  Build with scripts/build_arm.sh and run on the Pluto.
 *
 *   radio_rx [SF BW_KHZ CR [FREQ_HZ [SYNC]]]
 *
 * The defaults are SF7, 125 kHz, CR 4/5 at 915 MHz.  SYNC is one sync byte,
 * such as 0x2B for Meshtastic, or "any" to hear every network on the channel.
 * Without it the receiver accepts only the private byte 0x12. */

#include "liblora_radio/radio.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SAMPLE_RATE_HZ 2500000u

static volatile sig_atomic_t stop;

static void on_signal(int sig) {
    (void)sig;
    stop = 1;
}

/* The lowest rate the device rate divides into that is a whole multiple of
 * the bandwidth and at least four samples per chip.  A lower stream rate
 * costs less CPU per sample. */
static uint32_t pick_stream_rate(uint32_t fs, uint32_t bw) {
    for (uint32_t div = fs / bw; div > 1; div--) {
        const uint32_t rate = fs / div;
        if (fs % div == 0 && rate % bw == 0 && rate >= 4 * bw)
            return rate;
    }
    return fs;
}

int main(int argc, char **argv) {
    unsigned sf = 7, bw_khz = 125, cr = 1;
    unsigned long long rf_hz = 915000000ull;
    const char *sync = NULL;
    if (argc != 1 && argc < 4) {
        fprintf(stderr, "usage: %s [SF BW_KHZ CR [FREQ_HZ [SYNC|any]]]\n",
                argv[0]);
        return 2;
    }
    if (argc >= 4) {
        sf = (unsigned)atoi(argv[1]);
        bw_khz = (unsigned)atoi(argv[2]);
        cr = (unsigned)atoi(argv[3]);
    }
    if (argc >= 5)
        rf_hz = strtoull(argv[4], NULL, 10);
    if (argc >= 6)
        sync = argv[5];

    lora_params_t phy = lora_params((uint8_t)sf, bw_khz * 1000u, (uint8_t)cr);
    if (lora_params_valid(&phy) != 0 || SAMPLE_RATE_HZ % phy.bw_hz != 0) {
        fprintf(stderr, "radio_rx: unsupported SF/BW/CR %u/%u/%u\n", sf,
                bw_khz, cr);
        return 2;
    }
    if (sync && !strcmp(sync, "any")) {
        lora_sync_accept_all(&phy);
    } else if (sync) {
        const long w = strtol(sync, NULL, 0);
        if (w < 0 || w > 0xFF) {
            fprintf(stderr, "radio_rx: bad sync byte %s\n", sync);
            return 2;
        }
        memset(phy.sync_accept, 0, sizeof phy.sync_accept);
        lora_sync_accept_add(&phy, (uint8_t)w);
    }

    /* Tune the LO off the channel, so the receiver's DC offset falls
     * outside the LoRa band.  The analog filter must pass both. */
    const uint32_t bw = phy.bw_hz;
    const uint32_t lo_offset = bw * 6 / 10 > 200000 ? bw * 6 / 10 : 200000;
    const uint32_t cover = bw + 2 * lo_offset;
    const lora_radio_device_config_t dcfg = {
        .sample_rate_hz = SAMPLE_RATE_HZ,
        .lo_hz = rf_hz + lo_offset,
        .analog_bw_hz = 3 * bw > cover ? 3 * bw : cover,
        .rx_gain_db = 12.0f,
        .tx_power_dbm = -10.0f,
    };
    lora_radio_device_t *dev = lora_radio_pluto_open(&dcfg, NULL);
    if (!dev) {
        fprintf(stderr, "radio_rx: could not open the Pluto backend\n");
        return 1;
    }

    lora_radio_channel_config_t ccfg;
    memset(&ccfg, 0, sizeof ccfg);
    ccfg.phy = phy;
    /* The absolute centre is lo_hz + center_offset_hz, i.e. rf_hz. */
    ccfg.center_offset_hz = -(int64_t)lo_offset;
    ccfg.stream_rate_hz = pick_stream_rate(SAMPLE_RATE_HZ, bw);
    ccfg.calibration_slots = 0;

    lora_radio_rx_t *rx = NULL;
    const int orc = lora_radio_rx_open(dev, &ccfg, &rx);
    if (orc != 0) {
        fprintf(stderr, "radio_rx: rx_open failed: %d\n", orc);
        lora_radio_close(dev);
        return 1;
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    printf("radio_rx: SF%u BW%u CR4/%u at %llu Hz, calibrating\n", sf, bw_khz,
           cr + 4, rf_hz);
    fflush(stdout);

    int rc = 0;
    bool announced = false;
    unsigned long packets = 0;
    while (!stop) {
        if (!announced) {
            lora_radio_rx_status_t st;
            if (lora_radio_get_rx_status(rx, &st) == 0 && st.calibrated) {
                printf("radio_rx: listening\n");
                fflush(stdout);
                announced = true;
            }
        }
        /* A short timeout keeps Ctrl-C responsive. */
        lora_radio_rx_event_t ev;
        const int got = lora_radio_rx_wait(dev, 200, &ev);
        if (got < 0 && stop)
            break; /* the wait was interrupted by the signal */
        if (got < 0) {
            fprintf(stderr, "radio_rx: rx_wait failed: %d\n", got);
            rc = 1;
            break;
        }
        if (got == 0)
            continue;

        char hex[2 * LORA_PAYLOAD_MAX + 1];
        for (size_t i = 0; i < ev.payload_len; i++)
            snprintf(hex + 2 * i, 3, "%02X", ev.payload[i]);
        hex[2 * ev.payload_len] = '\0';
        printf("%s sync=0x%02X crc=%s snr=%.1f dB cfo=%.0f Hz len=%zu\n", hex,
               ev.sync_word, ev.has_crc ? (ev.crc_ok ? "ok" : "bad") : "none",
               (double)ev.snr_db, (double)ev.freq_offset_hz, ev.payload_len);
        fflush(stdout);
        packets++;
    }

    printf("radio_rx: %lu packets\n", packets);
    lora_radio_rx_close(rx);
    lora_radio_close(dev);
    return rc;
}
