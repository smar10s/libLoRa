/* test_radio.c -- liblora_radio device/channel/lane contract via loopback.
 *
 * Exercises the portable radio API with the host-testable loopback backend:
 * device capabilities, independent channel stream rates, LO-relative offsets,
 * scheduled per-lane TX, RX metadata, half-duplex capability, and runtime
 * reconfiguration. */

#include "liblora_radio/radio.h"

#include "liblora/demod.h"
#include "liblora/mod.h"
#include "test_util.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define DEV_FS 2500000u
#define LO_HZ 915000000ull

static void fill_payload(uint8_t *payload, size_t len, uint8_t seed) {
    for (size_t i = 0; i < len; i++)
        payload[i] = (uint8_t)(seed + 7u * (uint8_t)i);
}

static lora_radio_device_config_t dev_cfg_default(void) {
    lora_radio_device_config_t cfg = {
        .sample_rate_hz = DEV_FS,
        .lo_hz = LO_HZ,
        .analog_bw_hz = 1500000,
        .rx_gain_db = 30.0f,
        .tx_power_dbm = 10.0f,
    };
    return cfg;
}

static lora_radio_channel_config_t chan_cfg(uint8_t sf, uint32_t bw_hz,
                                            uint8_t cr, uint32_t stream_rate) {
    lora_radio_channel_config_t cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.phy = lora_params(sf, bw_hz, cr);
    cfg.center_offset_hz = 0;
    cfg.stream_rate_hz = stream_rate;
    cfg.calibration_slots = 0;
    return cfg;
}

/* Device samples spanning ``slots`` symbol durations at this SF/BW. */
static uint64_t slots_to_dev_samples(uint32_t sf, uint32_t bw_hz,
                                     uint64_t slots) {
    return slots * ((uint64_t)(1u << sf) * DEV_FS / bw_hz);
}

static uint64_t trailing_dev_samples(const lora_params_t *phy) {
    const bool ldro = lora_ldro(phy);
    const size_t max_syms = lora_total_symbol_count(phy->sf, phy->cr,
                                                    LORA_PAYLOAD_MAX, true,
                                                    ldro) + 16;
    return slots_to_dev_samples(phy->sf, phy->bw_hz, max_syms + 88);
}

static int warmup(lora_radio_device_t *dev, const lora_params_t *phy) {
    const uint64_t samples = slots_to_dev_samples(phy->sf, phy->bw_hz, 100);
    return lora_radio_loopback_advance(dev, samples);
}

static uint64_t frame_dev_samples(const lora_radio_tx_request_t *req) {
    uint16_t syms[LORA_SYMBOLS_MAX];
    size_t n_sym = 0;
    if (lora_encode_symbols(req->payload, req->payload_len, &req->phy, syms,
                            LORA_SYMBOLS_MAX, &n_sym) != 0)
        return 0;
    return lora_modulate_sample_count(&req->phy, DEV_FS, n_sym);
}

static void test_loopback_roundtrip(void) {
    TEST_BEGIN("loopback round-trip with submit, poll, and blocking helper");
    const lora_radio_device_config_t dcfg = dev_cfg_default();
    lora_radio_device_t *dev = lora_radio_loopback_open(&dcfg, NULL);
    if (!dev) {
        TEST_FAIL("open failed");
        return;
    }

    lora_radio_capabilities_t caps;
    lora_radio_device_config_t got;
    if (lora_radio_get_capabilities(dev, &caps) != 0
        || caps.max_rx_channels != 1 || caps.max_tx_lanes != 1
        || !caps.concurrent_rx_tx) {
        TEST_FAIL("capabilities");
        lora_radio_close(dev);
        return;
    }
    if (lora_radio_get_config(dev, &got) != 0
        || got.sample_rate_hz != DEV_FS || got.lo_hz != LO_HZ
        || got.analog_bw_hz != dcfg.analog_bw_hz
        || got.rx_gain_db != dcfg.rx_gain_db
        || got.tx_power_dbm != dcfg.tx_power_dbm) {
        TEST_FAIL("config readback");
        lora_radio_close(dev);
        return;
    }

    const lora_radio_channel_config_t ccfg = chan_cfg(7, 125000, 1, 500000);
    lora_radio_rx_t *rx = NULL;
    if (lora_radio_rx_open(dev, &ccfg, &rx) != 0 || !rx) {
        TEST_FAIL("rx_open");
        lora_radio_close(dev);
        return;
    }
    if (warmup(dev, &ccfg.phy) != 0) {
        TEST_FAIL("warmup");
        lora_radio_close(dev);
        return;
    }

    uint8_t payload[32];
    fill_payload(payload, sizeof payload, 0x11);
    int marker = 0;
    lora_radio_tx_request_t req;
    memset(&req, 0, sizeof req);
    req.lane = 0;
    req.phy = lora_params(7, 125000, 1);
    req.start_sample = 0;
    req.payload = payload;
    req.payload_len = sizeof payload;
    req.user = &marker;

    const uint64_t dur = frame_dev_samples(&req);
    if (dur == 0) {
        TEST_FAIL("frame sizing");
        lora_radio_close(dev);
        return;
    }

    uint32_t id = 0;
    if (lora_radio_tx_submit(dev, &req, &id) != 0 || id == 0) {
        TEST_FAIL("tx_submit");
        lora_radio_close(dev);
        return;
    }
    if (lora_radio_loopback_advance(dev, dur + 16) != 0) {
        TEST_FAIL("advance tx");
        lora_radio_close(dev);
        return;
    }
    lora_radio_tx_completion_t comp;
    if (lora_radio_poll_tx(dev, &comp) != 1 || comp.id != id
        || comp.lane != 0 || comp.user != &marker || comp.status != 0
        || comp.end_sample - comp.start_sample != dur) {
        TEST_FAIL("tx completion");
        lora_radio_close(dev);
        return;
    }

    if (lora_radio_loopback_advance(dev, trailing_dev_samples(&ccfg.phy)) != 0) {
        TEST_FAIL("trailing advance");
        lora_radio_close(dev);
        return;
    }
    lora_radio_rx_event_t ev;
    if (lora_radio_poll_rx(dev, &ev) != 1) {
        TEST_FAIL("no rx event");
        lora_radio_close(dev);
        return;
    }
    if (ev.channel != rx || ev.payload_len != sizeof payload
        || memcmp(ev.payload, payload, sizeof payload) != 0 || ev.cr != 1
        || !ev.has_crc || !ev.crc_ok || ev.sync_word != LORA_SYNC_WORD
        || ev.preamble_len != 8 || ev.sample == 0 || ev.time_ns == 0
        || fabsf(ev.freq_offset_hz) > 100.0f
        || !isfinite(ev.snr_db) || !isfinite(ev.rssi_db)) {
        TEST_FAIL("rx event fields len=%zu crc=%d pre=%d cfo=%.1f",
                  ev.payload_len, (int)ev.crc_ok, ev.preamble_len,
                  (double)ev.freq_offset_hz);
        lora_radio_close(dev);
        return;
    }
    if (lora_radio_poll_rx(dev, &ev) != 0) {
        TEST_FAIL("extra rx event");
        lora_radio_close(dev);
        return;
    }
    if (lora_radio_poll_tx(dev, &comp) != 0) {
        TEST_FAIL("extra tx completion");
        lora_radio_close(dev);
        return;
    }

    uint8_t payload2[16];
    fill_payload(payload2, sizeof payload2, 0x77);
    req.lane = 0;
    req.start_sample = 0;
    req.payload = payload2;
    req.payload_len = sizeof payload2;
    req.user = NULL;
    if (lora_radio_tx_frame(dev, &req) != 0) {
        TEST_FAIL("tx_frame failed");
        lora_radio_close(dev);
        return;
    }
    if (lora_radio_loopback_advance(dev, trailing_dev_samples(&ccfg.phy)) != 0
        || lora_radio_poll_rx(dev, &ev) != 1
        || ev.payload_len != sizeof payload2
        || memcmp(ev.payload, payload2, sizeof payload2) != 0) {
        TEST_FAIL("tx_frame round-trip");
        lora_radio_close(dev);
        return;
    }
    if (lora_radio_poll_tx(dev, &comp) != 0) {
        TEST_FAIL("tx_frame left a completion");
        lora_radio_close(dev);
        return;
    }

    lora_radio_rx_close(rx);
    lora_radio_close(dev);
    TEST_PASS();
}

static void test_loopback_offsets_and_rate(void) {
    TEST_BEGIN("loopback honors LO-relative offset and independent stream fs");
    const lora_radio_device_config_t dcfg = dev_cfg_default();
    lora_radio_device_t *dev = lora_radio_loopback_open(&dcfg, NULL);
    if (!dev) {
        TEST_FAIL("open");
        return;
    }
    lora_radio_channel_config_t ccfg = chan_cfg(7, 125000, 1, 250000);
    ccfg.center_offset_hz = -50000;
    lora_radio_rx_t *rx = NULL;
    if (lora_radio_rx_open(dev, &ccfg, &rx) != 0) {
        TEST_FAIL("rx_open");
        lora_radio_close(dev);
        return;
    }
    if (warmup(dev, &ccfg.phy) != 0) {
        TEST_FAIL("warmup");
        lora_radio_close(dev);
        return;
    }
    uint8_t payload[24];
    fill_payload(payload, sizeof payload, 0x33);
    lora_radio_tx_request_t req;
    memset(&req, 0, sizeof req);
    req.lane = 0;
    req.center_offset_hz = -47000;
    req.phy = lora_params(7, 125000, 1);
    req.payload = payload;
    req.payload_len = sizeof payload;
    if (lora_radio_tx_frame(dev, &req) != 0) {
        TEST_FAIL("tx_frame");
        lora_radio_close(dev);
        return;
    }
    if (lora_radio_loopback_advance(dev, trailing_dev_samples(&ccfg.phy)) != 0) {
        TEST_FAIL("trailing");
        lora_radio_close(dev);
        return;
    }
    lora_radio_rx_event_t ev;
    if (lora_radio_poll_rx(dev, &ev) != 1
        || ev.payload_len != sizeof payload
        || memcmp(ev.payload, payload, sizeof payload) != 0) {
        TEST_FAIL("decode at offset");
        lora_radio_close(dev);
        return;
    }
    if (ev.freq_offset_hz < 2600.0f || ev.freq_offset_hz > 3400.0f) {
        TEST_FAIL("freq offset %.1f (want ~+3000 Hz)",
                  (double)ev.freq_offset_hz);
        lora_radio_close(dev);
        return;
    }
    lora_radio_rx_close(rx);
    lora_radio_close(dev);
    TEST_PASS();
}

static void test_loopback_multi_channel(void) {
    TEST_BEGIN("loopback decodes into independent channels at two rates");
    lora_radio_loopback_options_t opts = {
        .max_rx_channels = 2,
        .max_tx_lanes = 1,
        .concurrent_rx_tx = true,
    };
    const lora_radio_device_config_t dcfg = dev_cfg_default();
    lora_radio_device_t *dev = lora_radio_loopback_open(&dcfg, &opts);
    if (!dev) {
        TEST_FAIL("open");
        return;
    }
    lora_radio_capabilities_t caps;
    if (lora_radio_get_capabilities(dev, &caps) != 0
        || caps.max_rx_channels != 2) {
        TEST_FAIL("capabilities");
        lora_radio_close(dev);
        return;
    }
    lora_radio_channel_config_t cfg_a = chan_cfg(7, 125000, 1, 500000);
    lora_radio_channel_config_t cfg_b = chan_cfg(7, 125000, 1, 1000000);
    lora_radio_rx_t *rx_a = NULL, *rx_b = NULL, *rx_c = NULL;
    if (lora_radio_rx_open(dev, &cfg_a, &rx_a) != 0
        || lora_radio_rx_open(dev, &cfg_b, &rx_b) != 0) {
        TEST_FAIL("rx_open");
        lora_radio_close(dev);
        return;
    }
    if (lora_radio_rx_open(dev, &cfg_a, &rx_c) != LORA_RADIO_ERR_CAPABILITY) {
        TEST_FAIL("third channel was not refused");
        lora_radio_close(dev);
        return;
    }
    if (warmup(dev, &cfg_a.phy) != 0) {
        TEST_FAIL("warmup");
        lora_radio_close(dev);
        return;
    }
    uint8_t payload[20];
    fill_payload(payload, sizeof payload, 0x55);
    lora_radio_tx_request_t req;
    memset(&req, 0, sizeof req);
    req.lane = 0;
    req.phy = lora_params(7, 125000, 1);
    req.payload = payload;
    req.payload_len = sizeof payload;
    if (lora_radio_tx_frame(dev, &req) != 0
        || lora_radio_loopback_advance(dev, trailing_dev_samples(&cfg_a.phy))
               != 0) {
        TEST_FAIL("tx/trailing");
        lora_radio_close(dev);
        return;
    }
    int seen_a = 0, seen_b = 0;
    lora_radio_rx_event_t ev;
    for (int i = 0; i < 8; i++) {
        const int rc = lora_radio_poll_rx(dev, &ev);
        if (rc == 0)
            break;
        if (rc < 0) {
            TEST_FAIL("poll_rx");
            lora_radio_close(dev);
            return;
        }
        if (ev.payload_len != sizeof payload
            || memcmp(ev.payload, payload, sizeof payload) != 0) {
            TEST_FAIL("bad payload on channel");
            lora_radio_close(dev);
            return;
        }
        if (ev.channel == rx_a)
            seen_a++;
        else if (ev.channel == rx_b)
            seen_b++;
    }
    if (seen_a != 1 || seen_b != 1) {
        TEST_FAIL("channel events a=%d b=%d", seen_a, seen_b);
        lora_radio_close(dev);
        return;
    }
    lora_radio_rx_close(rx_a);
    lora_radio_rx_close(rx_b);
    lora_radio_close(dev);
    TEST_PASS();
}

static void test_loopback_half_duplex(void) {
    TEST_BEGIN("half-duplex loopback reports capability and drops own TX");
    lora_radio_loopback_options_t opts = {
        .max_rx_channels = 1,
        .max_tx_lanes = 1,
        .concurrent_rx_tx = false,
    };
    const lora_radio_device_config_t dcfg = dev_cfg_default();
    lora_radio_device_t *dev = lora_radio_loopback_open(&dcfg, &opts);
    if (!dev) {
        TEST_FAIL("open");
        return;
    }
    lora_radio_capabilities_t caps;
    if (lora_radio_get_capabilities(dev, &caps) != 0
        || caps.concurrent_rx_tx) {
        TEST_FAIL("capability not false");
        lora_radio_close(dev);
        return;
    }
    lora_radio_channel_config_t ccfg = chan_cfg(7, 125000, 1, 500000);
    lora_radio_rx_t *rx = NULL;
    if (lora_radio_rx_open(dev, &ccfg, &rx) != 0
        || warmup(dev, &ccfg.phy) != 0) {
        TEST_FAIL("setup");
        lora_radio_close(dev);
        return;
    }
    uint8_t payload[16];
    fill_payload(payload, sizeof payload, 0x19);
    lora_radio_tx_request_t req;
    memset(&req, 0, sizeof req);
    req.phy = lora_params(7, 125000, 1);
    req.payload = payload;
    req.payload_len = sizeof payload;
    if (lora_radio_tx_frame(dev, &req) != 0
        || lora_radio_loopback_advance(dev, trailing_dev_samples(&ccfg.phy))
               != 0) {
        TEST_FAIL("tx/trailing");
        lora_radio_close(dev);
        return;
    }
    lora_radio_rx_event_t ev;
    if (lora_radio_poll_rx(dev, &ev) != 0) {
        TEST_FAIL("half-duplex device received its own TX");
        lora_radio_close(dev);
        return;
    }
    lora_radio_rx_close(rx);
    lora_radio_close(dev);
    TEST_PASS();
}

static void test_loopback_tx_scheduling(void) {
    TEST_BEGIN("per-lane TX descriptors serialize and report actual windows");
    const lora_radio_device_config_t dcfg = dev_cfg_default();
    lora_radio_device_t *dev = lora_radio_loopback_open(&dcfg, NULL);
    if (!dev) {
        TEST_FAIL("open");
        return;
    }
    uint8_t payload1[16], payload2[16];
    fill_payload(payload1, sizeof payload1, 0x01);
    fill_payload(payload2, sizeof payload2, 0x81);
    lora_radio_tx_request_t req1, req2;
    memset(&req1, 0, sizeof req1);
    memset(&req2, 0, sizeof req2);
    req1.lane = 0;
    req1.phy = lora_params(7, 125000, 1);
    req1.start_sample = 1000;
    req1.payload = payload1;
    req1.payload_len = sizeof payload1;
    req1.user = (void *)0x11;
    req2 = req1;
    req2.start_sample = 1500;
    req2.payload = payload2;
    req2.payload_len = sizeof payload2;
    req2.user = (void *)0x22;
    const uint64_t dur = frame_dev_samples(&req1);
    uint32_t id1 = 0, id2 = 0;
    if (dur == 0 || lora_radio_tx_submit(dev, &req1, &id1) != 0
        || lora_radio_tx_submit(dev, &req2, &id2) != 0) {
        TEST_FAIL("submit");
        lora_radio_close(dev);
        return;
    }
    lora_radio_tx_request_t bad = req1;
    bad.lane = 1;
    uint32_t bad_id = 0;
    if (lora_radio_tx_submit(dev, &bad, &bad_id)
        != LORA_RADIO_ERR_CAPABILITY) {
        TEST_FAIL("invalid lane accepted");
        lora_radio_close(dev);
        return;
    }
    if (lora_radio_loopback_advance(dev, 1000 + 2 * dur + 64) != 0) {
        TEST_FAIL("advance");
        lora_radio_close(dev);
        return;
    }
    lora_radio_tx_completion_t c1, c2;
    if (lora_radio_poll_tx(dev, &c1) != 1 || lora_radio_poll_tx(dev, &c2) != 1) {
        TEST_FAIL("missing completions");
        lora_radio_close(dev);
        return;
    }
    if (c1.id != id1 || c1.user != (void *)0x11 || c1.status != 0
        || c1.start_sample != 1000 || c1.end_sample != 1000 + dur
        || c2.id != id2 || c2.user != (void *)0x22 || c2.status != 0
        || c2.start_sample != 1000 + dur
        || c2.end_sample != 1000 + 2 * dur) {
        TEST_FAIL("window 1 [%llu,%llu) 2 [%llu,%llu) dur=%llu",
                  (unsigned long long)c1.start_sample,
                  (unsigned long long)c1.end_sample,
                  (unsigned long long)c2.start_sample,
                  (unsigned long long)c2.end_sample,
                  (unsigned long long)dur);
        lora_radio_close(dev);
        return;
    }
    lora_radio_close(dev);
    TEST_PASS();
}

static void test_loopback_zero_options_use_defaults(void) {
    TEST_BEGIN("zero loopback options select full-duplex defaults");
    const lora_radio_device_config_t dcfg = dev_cfg_default();
    const lora_radio_loopback_options_t zero = {0};
    lora_radio_device_t *dev = lora_radio_loopback_open(&dcfg, &zero);
    if (!dev) {
        TEST_FAIL("open failed");
        return;
    }
    lora_radio_capabilities_t caps;
    if (lora_radio_get_capabilities(dev, &caps) != 0
        || caps.max_rx_channels != 1 || caps.max_tx_lanes != 1
        || !caps.concurrent_rx_tx) {
        TEST_FAIL("zero options did not select defaults");
        lora_radio_close(dev);
        return;
    }
    lora_radio_close(dev);
    TEST_PASS();
}

static void test_loopback_partial_capacity_keeps_full_duplex(void) {
    TEST_BEGIN("one zero capacity field leaves loopback full-duplex");
    const lora_radio_device_config_t dcfg = dev_cfg_default();
    const lora_radio_loopback_options_t opts = {
        .max_rx_channels = 2,
        .concurrent_rx_tx = false,
    };
    lora_radio_device_t *dev = lora_radio_loopback_open(&dcfg, &opts);
    if (!dev) {
        TEST_FAIL("open failed");
        return;
    }
    lora_radio_capabilities_t caps;
    if (lora_radio_get_capabilities(dev, &caps) != 0
        || caps.max_rx_channels != 2 || caps.max_tx_lanes != 1
        || !caps.concurrent_rx_tx) {
        TEST_FAIL("partial options changed duplex mode");
        lora_radio_close(dev);
        return;
    }
    lora_radio_close(dev);
    TEST_PASS();
}

static void test_radio_validation_and_reconfigure(void) {
    TEST_BEGIN("validation, capability limits, and runtime reconfigure");
    lora_radio_device_config_t bad_cfg = dev_cfg_default();
    bad_cfg.sample_rate_hz = 0;
    if (lora_radio_loopback_open(&bad_cfg, NULL) != NULL) {
        TEST_FAIL("zero sample rate accepted");
        return;
    }
    bad_cfg = dev_cfg_default();
    bad_cfg.analog_bw_hz = 0;
    if (lora_radio_loopback_open(&bad_cfg, NULL) != NULL) {
        TEST_FAIL("zero analog bw accepted");
        return;
    }
    if (lora_radio_loopback_open(NULL, NULL) != NULL) {
        TEST_FAIL("null config accepted");
        return;
    }

    const lora_radio_device_config_t dcfg = dev_cfg_default();
    lora_radio_device_t *dev = lora_radio_loopback_open(&dcfg, NULL);
    if (!dev) {
        TEST_FAIL("open");
        return;
    }
    lora_radio_channel_config_t ccfg = chan_cfg(7, 125000, 1, 500000);
    lora_radio_rx_t *rx = NULL;
    if (lora_radio_rx_open(dev, NULL, &rx) != LORA_RADIO_ERR_INVAL) {
        TEST_FAIL("null channel config");
        lora_radio_close(dev);
        return;
    }
    lora_radio_channel_config_t bad = ccfg;
    bad.stream_rate_hz = 130000;
    if (lora_radio_rx_open(dev, &bad, &rx) != LORA_RADIO_ERR_INVAL) {
        TEST_FAIL("non-multiple stream rate");
        lora_radio_close(dev);
        return;
    }
    bad = ccfg;
    memset(bad.phy.sync_accept, 0, sizeof bad.phy.sync_accept);
    if (lora_radio_rx_open(dev, &bad, &rx) != LORA_RADIO_ERR_INVAL) {
        TEST_FAIL("empty sync set");
        lora_radio_close(dev);
        return;
    }
    bad = ccfg;
    bad.phy.bw_hz = 300000;
    if (lora_radio_rx_open(dev, &bad, &rx) != LORA_RADIO_ERR_INVAL) {
        TEST_FAIL("invalid bandwidth");
        lora_radio_close(dev);
        return;
    }

    if (lora_radio_rx_open(dev, &ccfg, &rx) != 0) {
        TEST_FAIL("rx_open");
        lora_radio_close(dev);
        return;
    }
    lora_radio_rx_t *second = NULL;
    if (lora_radio_rx_open(dev, &ccfg, &second)
        != LORA_RADIO_ERR_CAPABILITY) {
        TEST_FAIL("second channel accepted");
        lora_radio_close(dev);
        return;
    }

    uint8_t payload[16];
    fill_payload(payload, sizeof payload, 0x42);
    lora_radio_tx_request_t req;
    memset(&req, 0, sizeof req);
    req.phy = lora_params(7, 125000, 1);
    req.payload = NULL;
    req.payload_len = sizeof payload;
    uint32_t id = 0;
    if (lora_radio_tx_submit(dev, &req, &id) != LORA_RADIO_ERR_INVAL) {
        TEST_FAIL("null payload accepted");
        lora_radio_close(dev);
        return;
    }
    req.payload = payload;
    req.payload_len = 0;
    if (lora_radio_tx_submit(dev, &req, &id) != LORA_RADIO_ERR_INVAL) {
        TEST_FAIL("empty payload accepted");
        lora_radio_close(dev);
        return;
    }
    req.payload_len = 256;
    if (lora_radio_tx_submit(dev, &req, &id) != LORA_RADIO_ERR_INVAL) {
        TEST_FAIL("oversize payload accepted");
        lora_radio_close(dev);
        return;
    }

    lora_radio_device_config_t new_cfg = dcfg;
    new_cfg.rx_gain_db = 42.0f;
    new_cfg.tx_power_dbm = 14.0f;
    new_cfg.lo_hz = LO_HZ + 1000000;
    if (lora_radio_reconfigure(dev, &new_cfg) != 0) {
        TEST_FAIL("gain/LO reconfigure");
        lora_radio_close(dev);
        return;
    }
    lora_radio_device_config_t got;
    if (lora_radio_get_config(dev, &got) != 0 || got.lo_hz != new_cfg.lo_hz
        || got.rx_gain_db != 42.0f || got.tx_power_dbm != 14.0f) {
        TEST_FAIL("reconfigure readback");
        lora_radio_close(dev);
        return;
    }
    lora_radio_device_config_t rate_cfg = new_cfg;
    rate_cfg.sample_rate_hz = 1000000;
    if (lora_radio_reconfigure(dev, &rate_cfg) != LORA_RADIO_ERR_STATE) {
        TEST_FAIL("rate change while channel open");
        lora_radio_close(dev);
        return;
    }

    lora_radio_channel_config_t new_chan = chan_cfg(8, 250000, 2, 500000);
    new_chan.center_offset_hz = 125000;
    if (lora_radio_rx_reconfigure(rx, &new_chan) != 0
        || warmup(dev, &new_chan.phy) != 0) {
        TEST_FAIL("channel reconfigure");
        lora_radio_close(dev);
        return;
    }
    uint8_t payload2[20];
    fill_payload(payload2, sizeof payload2, 0x66);
    lora_radio_tx_request_t req2;
    memset(&req2, 0, sizeof req2);
    req2.phy = new_chan.phy;
    req2.center_offset_hz = new_chan.center_offset_hz;
    req2.payload = payload2;
    req2.payload_len = sizeof payload2;
    if (lora_radio_tx_frame(dev, &req2) != 0
        || lora_radio_loopback_advance(dev,
                                       trailing_dev_samples(&new_chan.phy))
               != 0) {
        TEST_FAIL("tx after reconfigure");
        lora_radio_close(dev);
        return;
    }
    lora_radio_rx_event_t ev;
    if (lora_radio_poll_rx(dev, &ev) != 1
        || ev.payload_len != sizeof payload2
        || memcmp(ev.payload, payload2, sizeof payload2) != 0
        || ev.cr != 2) {
        TEST_FAIL("decode after reconfigure");
        lora_radio_close(dev);
        return;
    }
    lora_radio_rx_close(rx);
    lora_radio_close(dev);
    TEST_PASS();
}


static void test_radio_rx_wait_and_status(void) {
    TEST_BEGIN("rx_wait drains events and channel status reports detector state");
    const lora_radio_device_config_t dcfg = dev_cfg_default();
    lora_radio_device_t *dev = lora_radio_loopback_open(&dcfg, NULL);
    if (!dev) {
        TEST_FAIL("open");
        return;
    }
    lora_radio_channel_config_t ccfg = chan_cfg(7, 125000, 1, 500000);
    lora_radio_rx_t *rx = NULL;
    if (lora_radio_rx_open(dev, &ccfg, &rx) != 0) {
        TEST_FAIL("rx_open");
        lora_radio_close(dev);
        return;
    }
    lora_radio_rx_status_t st;
    if (lora_radio_get_rx_status(rx, &st) != 0 || st.calibrated
        || st.busy || st.queued != 0 || st.backlog_samples != 0
        || st.overruns != 0) {
        TEST_FAIL("initial status calibrated=%d busy=%d queued=%zu",
                  (int)st.calibrated, (int)st.busy, st.queued);
        lora_radio_close(dev);
        return;
    }
    if (warmup(dev, &ccfg.phy) != 0
        || lora_radio_get_rx_status(rx, &st) != 0 || !st.calibrated
        || st.busy || st.queued != 0 || st.backlog_samples != 0
        || st.overruns != 0) {
        TEST_FAIL("status after warmup");
        lora_radio_close(dev);
        return;
    }
    lora_radio_rx_event_t ev;
    if (lora_radio_rx_wait(dev, 0, &ev) != 0) {
        TEST_FAIL("rx_wait returned an event before TX");
        lora_radio_close(dev);
        return;
    }
    uint8_t payload[16];
    fill_payload(payload, sizeof payload, 0x2A);
    lora_radio_tx_request_t req;
    memset(&req, 0, sizeof req);
    req.phy = ccfg.phy;
    req.payload = payload;
    req.payload_len = sizeof payload;
    if (lora_radio_tx_frame(dev, &req) != 0
        || lora_radio_loopback_advance(dev, trailing_dev_samples(&ccfg.phy))
               != 0
        || lora_radio_rx_wait(dev, 0, &ev) != 1
        || ev.payload_len != sizeof payload
        || memcmp(ev.payload, payload, sizeof payload) != 0) {
        TEST_FAIL("rx_wait event");
        lora_radio_close(dev);
        return;
    }
    lora_radio_rx_close(rx);
    lora_radio_close(dev);
    TEST_PASS();
}


static void test_loopback_threaded_roundtrip(void) {
    TEST_BEGIN("threaded loopback decodes on a worker and drops events on close");
    const lora_radio_loopback_options_t opts = {
        .max_rx_channels = 1,
        .max_tx_lanes = 1,
        .concurrent_rx_tx = true,
        .threaded = true,
    };
    const lora_radio_device_config_t dcfg = dev_cfg_default();
    lora_radio_device_t *dev = lora_radio_loopback_open(&dcfg, &opts);
    if (!dev) {
        TEST_FAIL("open failed");
        return;
    }
    const lora_radio_channel_config_t ccfg = chan_cfg(7, 125000, 1, 500000);
    lora_radio_rx_t *rx = NULL;
    if (lora_radio_rx_open(dev, &ccfg, &rx) != 0 || !rx) {
        TEST_FAIL("rx_open");
        lora_radio_close(dev);
        return;
    }
    if (warmup(dev, &ccfg.phy) != 0) {
        TEST_FAIL("warmup");
        lora_radio_close(dev);
        return;
    }
    uint8_t payload[24];
    fill_payload(payload, sizeof payload, 0x5E);
    lora_radio_tx_request_t req;
    memset(&req, 0, sizeof req);
    req.phy = ccfg.phy;
    req.payload = payload;
    req.payload_len = sizeof payload;
    if (lora_radio_tx_frame(dev, &req) != 0
        || lora_radio_loopback_advance(dev, trailing_dev_samples(&ccfg.phy))
               != 0) {
        TEST_FAIL("tx/advance");
        lora_radio_close(dev);
        return;
    }
    lora_radio_rx_event_t ev;
    if (lora_radio_rx_wait(dev, 2000, &ev) != 1
        || ev.payload_len != sizeof payload
        || memcmp(ev.payload, payload, sizeof payload) != 0) {
        TEST_FAIL("threaded decode");
        lora_radio_close(dev);
        return;
    }
    const lora_radio_channel_config_t ccfg2 = chan_cfg(8, 125000, 1, 250000);
    if (lora_radio_rx_reconfigure(rx, &ccfg2) != 0
        || warmup(dev, &ccfg2.phy) != 0) {
        TEST_FAIL("threaded reconfigure");
        lora_radio_close(dev);
        return;
    }
    uint8_t payload2[16];
    fill_payload(payload2, sizeof payload2, 0x9A);
    req.phy = ccfg2.phy;
    req.payload = payload2;
    req.payload_len = sizeof payload2;
    if (lora_radio_tx_frame(dev, &req) != 0
        || lora_radio_loopback_advance(dev, trailing_dev_samples(&ccfg2.phy))
               != 0) {
        TEST_FAIL("second tx/advance");
        lora_radio_close(dev);
        return;
    }
    if (lora_radio_rx_wait(dev, 2000, &ev) != 1
        || ev.payload_len != sizeof payload2
        || memcmp(ev.payload, payload2, sizeof payload2) != 0) {
        TEST_FAIL("decode after threaded reconfigure");
        lora_radio_close(dev);
        return;
    }
    req.payload = payload;
    req.payload_len = sizeof payload;
    if (lora_radio_tx_frame(dev, &req) != 0
        || lora_radio_loopback_advance(dev, trailing_dev_samples(&ccfg2.phy))
               != 0) {
        TEST_FAIL("third tx/advance");
        lora_radio_close(dev);
        return;
    }
    lora_radio_rx_close(rx);
    if (lora_radio_poll_rx(dev, &ev) != 0) {
        TEST_FAIL("closed channel left an event");
        lora_radio_close(dev);
        return;
    }
    lora_radio_close(dev);
    TEST_PASS();
}

static void test_reconfigure_rejects_queued_tx(void) {
    TEST_BEGIN("reconfigure is refused while a TX item is queued");
    const lora_radio_device_config_t dcfg = dev_cfg_default();
    lora_radio_device_t *dev = lora_radio_loopback_open(&dcfg, NULL);
    if (!dev) {
        TEST_FAIL("open");
        return;
    }
    uint8_t payload[16];
    fill_payload(payload, sizeof payload, 0x3C);
    lora_radio_tx_request_t req;
    memset(&req, 0, sizeof req);
    req.phy = lora_params(7, 125000, 1);
    req.payload = payload;
    req.payload_len = sizeof payload;
    uint32_t id = 0;
    if (lora_radio_tx_submit(dev, &req, &id) != 0) {
        TEST_FAIL("tx_submit");
        lora_radio_close(dev);
        return;
    }
    lora_radio_device_config_t new_cfg = dcfg;
    new_cfg.rx_gain_db = 31.0f;
    if (lora_radio_reconfigure(dev, &new_cfg) != LORA_RADIO_ERR_STATE) {
        TEST_FAIL("reconfigure accepted with queued TX");
        lora_radio_close(dev);
        return;
    }
    lora_radio_device_config_t got;
    if (lora_radio_get_config(dev, &got) != 0
        || got.rx_gain_db != dcfg.rx_gain_db) {
        TEST_FAIL("config changed after rejected reconfigure");
        lora_radio_close(dev);
        return;
    }
    const uint64_t dur = frame_dev_samples(&req);
    lora_radio_tx_completion_t comp;
    if (dur == 0
        || lora_radio_loopback_advance(dev, dur + 16) != 0
        || lora_radio_poll_tx(dev, &comp) != 1 || comp.id != id)
        {
        TEST_FAIL("complete queued TX");
        lora_radio_close(dev);
        return;
    }
    if (lora_radio_reconfigure(dev, &new_cfg) != 0) {
        TEST_FAIL("reconfigure after TX completion");
        lora_radio_close(dev);
        return;
    }
    lora_radio_close(dev);
    TEST_PASS();
}

static void test_radio_pluto_open_errors(void) {
    TEST_BEGIN("Pluto backend rejects bad config and is unavailable off-target");
    const lora_radio_device_config_t dcfg = dev_cfg_default();
    if (lora_radio_pluto_open(NULL, NULL) != NULL) {
        TEST_FAIL("null config accepted");
        return;
    }
    lora_radio_device_config_t bad = dcfg;
    bad.sample_rate_hz = 0;
    if (lora_radio_pluto_open(&bad, NULL) != NULL) {
        TEST_FAIL("zero device rate accepted");
        return;
    }
    lora_radio_pluto_options_t opts = {
        .settle_ms = 1,
    };
    if (lora_radio_pluto_open(&dcfg, &opts) != NULL) {
        TEST_FAIL("Pluto backend opened on a host build");
        return;
    }
    TEST_PASS();
}

int main(void) {
    test_loopback_roundtrip();
    test_loopback_offsets_and_rate();
    test_loopback_multi_channel();
    test_loopback_half_duplex();
    test_loopback_tx_scheduling();
    test_loopback_zero_options_use_defaults();
    test_loopback_partial_capacity_keeps_full_duplex();
    test_radio_validation_and_reconfigure();
    test_radio_rx_wait_and_status();
    test_loopback_threaded_roundtrip();
    test_reconfigure_rejects_queued_tx();
    test_radio_pluto_open_errors();
    TEST_SUMMARY();
    return TEST_EXIT();
}
