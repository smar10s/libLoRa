/* radio_tx.c -- send one LoRa frame through the Pluto/styx backend.
 *
 * Shows the blocking transmit helper: open a device, describe the frame as a
 * scheduled item with a lane and a channel offset, then wait for its
 * completion.  Build with scripts/build_arm.sh and run on the Pluto. */

#include "liblora_radio/radio.h"

#include <stdio.h>
#include <string.h>

#define SAMPLE_RATE_HZ 2500000u
#define RF_HZ 915000000ull
#define LO_OFFSET_HZ 200000

int main(void) {
    const lora_radio_device_config_t dcfg = {
        .sample_rate_hz = SAMPLE_RATE_HZ,
        .lo_hz = RF_HZ + (uint64_t)LO_OFFSET_HZ,
        .analog_bw_hz = 1500000,
        .rx_gain_db = 12.0f,
        .tx_power_dbm = -10.0f,
    };
    lora_radio_device_t *dev = lora_radio_pluto_open(&dcfg, NULL);
    if (!dev) {
        fprintf(stderr, "radio_tx: could not open the Pluto backend\n");
        return 1;
    }

    static const uint8_t payload[32] = {
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F,
        0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
        0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F,
    };
    lora_radio_tx_request_t req;
    memset(&req, 0, sizeof req);
    req.lane = 0;
    /* The absolute centre is lo_hz + center_offset_hz, i.e. RF_HZ. */
    req.center_offset_hz = -LO_OFFSET_HZ;
    req.phy = lora_params(7, 125000, 1);
    req.gain_db = 0.0f;
    req.payload = payload;
    req.payload_len = sizeof payload;

    const int rc = lora_radio_tx_frame(dev, &req);
    lora_radio_close(dev);
    if (rc != 0) {
        fprintf(stderr, "radio_tx: transmit failed: %d\n", rc);
        return 1;
    }
    printf("radio_tx: sent %zu bytes at %llu Hz\n", sizeof payload,
           (unsigned long long)RF_HZ);
    return 0;
}
