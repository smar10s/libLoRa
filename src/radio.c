/* radio.c -- portable radio API: argument checks and backend dispatch.
 *
 * The public handles are thin shells over a backend vtable.  All channel and
 * lane state lives in the backend; this layer only guards common arguments. */

#include "radio_internal.h"

#include <math.h>
#include <stdlib.h>

int lora_radio_device_config_valid(const lora_radio_device_config_t *cfg) {
    if (!cfg)
        return 0;
    if (cfg->sample_rate_hz == 0 || cfg->analog_bw_hz == 0)
        return 0;
    if (!isfinite(cfg->rx_gain_db) || !isfinite(cfg->tx_power_dbm))
        return 0;
    return 1;
}

int lora_radio_abs_freq(uint64_t lo_hz, int64_t offset_hz, uint64_t *out) {
    if (!out)
        return -1;
    uint64_t freq;
    if (offset_hz < 0) {
        const uint64_t mag = (uint64_t)(-(offset_hz + 1)) + 1u;
        if (mag >= lo_hz)
            return -1;
        freq = lo_hz - mag;
    } else {
        const uint64_t mag = (uint64_t)offset_hz;
        if (mag > UINT64_MAX - lo_hz)
            return -1;
        freq = lo_hz + mag;
    }
    if (freq == 0)
        return -1;
    *out = freq;
    return 0;
}

int lora_radio_channel_config_valid(const lora_radio_channel_config_t *cfg) {
    if (!cfg)
        return 0;
    if (lora_params_valid(&cfg->phy) != 0)
        return 0;
    if (cfg->stream_rate_hz == 0
        || cfg->stream_rate_hz % cfg->phy.bw_hz != 0)
        return 0;
    bool has_sync = false;
    for (size_t i = 0; i < sizeof(cfg->phy.sync_accept); i++)
        if (cfg->phy.sync_accept[i])
            has_sync = true;
    return has_sync ? 1 : 0;
}

void lora_radio_close(lora_radio_device_t *dev) {
    if (!dev)
        return;
    if (dev->ops && dev->ops->device_free)
        dev->ops->device_free(dev);
    else
        free(dev);
}

int lora_radio_get_config(const lora_radio_device_t *dev,
                          lora_radio_device_config_t *out) {
    if (!dev || !out || !dev->ops || !dev->ops->get_config)
        return LORA_RADIO_ERR_INVAL;
    return dev->ops->get_config(dev, out);
}

int lora_radio_get_capabilities(const lora_radio_device_t *dev,
                                lora_radio_capabilities_t *out) {
    if (!dev || !out || !dev->ops || !dev->ops->get_capabilities)
        return LORA_RADIO_ERR_INVAL;
    return dev->ops->get_capabilities(dev, out);
}

int lora_radio_reconfigure(lora_radio_device_t *dev,
                           const lora_radio_device_config_t *cfg) {
    if (!dev || !cfg || !dev->ops || !dev->ops->reconfigure)
        return LORA_RADIO_ERR_INVAL;
    return dev->ops->reconfigure(dev, cfg);
}

int lora_radio_rx_open(lora_radio_device_t *dev,
                       const lora_radio_channel_config_t *cfg,
                       lora_radio_rx_t **out) {
    if (!dev || !cfg || !out || !dev->ops || !dev->ops->rx_open)
        return LORA_RADIO_ERR_INVAL;
    *out = NULL;
    return dev->ops->rx_open(dev, cfg, out);
}

void lora_radio_rx_close(lora_radio_rx_t *rx) {
    if (!rx || !rx->device || !rx->device->ops || !rx->device->ops->rx_close)
        return;
    rx->device->ops->rx_close(rx);
}

int lora_radio_rx_reconfigure(lora_radio_rx_t *rx,
                              const lora_radio_channel_config_t *cfg) {
    if (!rx || !cfg || !rx->device || !rx->device->ops
        || !rx->device->ops->rx_reconfigure)
        return LORA_RADIO_ERR_INVAL;
    return rx->device->ops->rx_reconfigure(rx, cfg);
}

int lora_radio_poll_rx(lora_radio_device_t *dev, lora_radio_rx_event_t *out) {
    if (!dev || !out || !dev->ops || !dev->ops->poll_rx)
        return LORA_RADIO_ERR_INVAL;
    return dev->ops->poll_rx(dev, out);
}

int lora_radio_rx_wait(lora_radio_device_t *dev, int timeout_ms,
                       lora_radio_rx_event_t *out) {
    if (!dev || !out || !dev->ops)
        return LORA_RADIO_ERR_INVAL;
    if (!dev->ops->rx_wait)
        return LORA_RADIO_ERR_CAPABILITY;
    return dev->ops->rx_wait(dev, timeout_ms, out);
}

int lora_radio_get_rx_status(const lora_radio_rx_t *rx,
                             lora_radio_rx_status_t *out) {
    if (!rx || !out || !rx->device || !rx->device->ops
        || !rx->device->ops->get_rx_status)
        return LORA_RADIO_ERR_INVAL;
    return rx->device->ops->get_rx_status(rx, out);
}

int lora_radio_tx_submit(lora_radio_device_t *dev,
                         const lora_radio_tx_request_t *req, uint32_t *id) {
    if (!dev || !req || !id || !dev->ops || !dev->ops->tx_submit)
        return LORA_RADIO_ERR_INVAL;
    return dev->ops->tx_submit(dev, req, id);
}

int lora_radio_poll_tx(lora_radio_device_t *dev,
                       lora_radio_tx_completion_t *out) {
    if (!dev || !out || !dev->ops || !dev->ops->poll_tx)
        return LORA_RADIO_ERR_INVAL;
    return dev->ops->poll_tx(dev, out);
}

int lora_radio_tx_frame(lora_radio_device_t *dev,
                        const lora_radio_tx_request_t *req) {
    if (!dev || !req || !dev->ops)
        return LORA_RADIO_ERR_INVAL;
    if (!dev->ops->tx_frame)
        return LORA_RADIO_ERR_CAPABILITY;
    return dev->ops->tx_frame(dev, req);
}

int lora_radio_loopback_advance(lora_radio_device_t *dev,
                                uint64_t device_samples) {
    if (!dev || !dev->ops)
        return LORA_RADIO_ERR_INVAL;
    if (!dev->ops->loopback_advance)
        return LORA_RADIO_ERR_CAPABILITY;
    return dev->ops->loopback_advance(dev, device_samples);
}
