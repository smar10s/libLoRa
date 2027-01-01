/* radio_pluto.c -- direct single-channel Pluto/styx backend device glue.
 *
 * Runs on the Pluto ARM.  The HAL-free channel engine is in
 * radio_pluto_channel.c; the Styx HAL and DDR DMA layer is in
 * radio_pluto_hw.c.  This file owns the device state, backend vtable, pump,
 * and TX scheduling.
 */

#include "radio_pluto_internal.h"

#include "liblora/acquire.h"
#include "liblora/mod.h"

#ifndef LIBLORA_RADIO_WITH_STYX

lora_radio_device_t *lora_radio_pluto_open(
    const lora_radio_device_config_t *cfg,
    const lora_radio_pluto_options_t *options) {
    (void)cfg;
    (void)options;
    return NULL;
}

#else

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint64_t pl_now_samples(const pl_device_t *d) {
    const uint64_t now = lora__radio_mono_ns();
    if (now <= d->clock_base_ns || d->clock_rate == 0)
        return d->clock_base_samples;
    const uint64_t dt = now - d->clock_base_ns;
    return d->clock_base_samples + (dt / 1000000000ull) * d->clock_rate
           + ((dt % 1000000000ull) * d->clock_rate) / 1000000000ull;
}

int lora__pl_restart_rx(lora_radio_device_t *dev) {
    pl_device_t *d = dev->state;
    lora__pl_stop_rx(d);
    if (!d->rx)
        return LORA_RADIO_OK;
    /* Popped detections keep their windows in the stopped detector ring.
     * Finish them before the detector is replaced, so TX or a reconfigure
     * does not discard a decode in progress. */
    const int drc = lora__pl_worker_drain(dev, d->rx, d->rx->state);
    if (drc != LORA_RADIO_OK)
        return drc;
    lora__radio_sleep_ms(d->settle_ms);
    const int rc = lora__pl_channel_reset_dsp(d->rx->state);
    if (rc != LORA_RADIO_OK)
        return rc;
    return lora__pl_start_rx(d);
}

/* ── RX pump ───────────────────────────────────────────────────────── */

typedef struct {
    lora_radio_device_t *dev;
    pl_device_t *d;
    lora_radio_rx_t *rx;
    pl_channel_t *ch;
} pl_pump_ctx_t;

static uint64_t pl_pump_written_total(void *ctx) {
    (void)ctx;
    return lora__pl_rx_written_total();
}

static int pl_pump_read(void *ctx, uint32_t rd, size_t n) {
    pl_pump_ctx_t *pc = ctx;
    return lora__pl_hw_read(rd, n, pc->d->dev_re, pc->d->dev_im);
}

static int pl_pump_process(void *ctx, size_t n, bool *queued) {
    pl_pump_ctx_t *pc = ctx;
    pl_device_t *d = pc->d;
    const size_t before = d->rxq.len;
    const int rc = lora__pl_process_chunk(pc->dev, pc->rx, pc->ch, d->dev_re,
                                    d->dev_im, n);
    if (rc != LORA_RADIO_OK)
        return rc;
    *queued = d->rxq.len > before;
    return LORA_RADIO_OK;
}

/* Read and decode whatever the DDR ring has available, bounded so a slow
 * receiver cannot starve queued events or timeouts.  Returns 1 when at
 * least one event was queued, 0 when nothing was ready, or negative. */
static int pl_pump_once(lora_radio_device_t *dev) {
    pl_device_t *d = dev->state;
    if (!d->rx || !d->rx_streaming)
        return 0;
    pl_pump_ctx_t pc = {dev, d, d->rx, d->rx->state};
    const lora_radio_pump_ops_t ops = {pl_pump_written_total, pl_pump_read,
                                       pl_pump_process, &pc};
    return lora_radio_pump_drain(&d->rx_pump, lora__pl_rx_ring_samples(),
                                 PL_CHUNK, LORA_RADIO_PUMP_MAX_CHUNKS, &ops);
}

static int pl_service_due_tx(lora_radio_device_t *dev);

static int pl_pump_rx(lora_radio_device_t *dev, int timeout_ms,
                      lora_radio_rx_event_t *out, bool allow_tx) {
    pl_device_t *d = dev->state;
    if (d->rx) {
        const int src = lora__pl_worker_service(dev, d->rx, d->rx->state);
        if (src < 0)
            return src;
    }
    if (d->rxq.len > 0)
        return lora__radio_rxq_pop(&d->rxq, out);
    if (!d->rx || !d->rx_streaming)
        return 0;

    const lora_radio_pump_ops_t bops = {pl_pump_written_total, NULL, NULL,
                                        NULL};
    const uint64_t start = lora__radio_mono_ns();
    const uint64_t deadline = (timeout_ms < 0)
        ? UINT64_MAX
        : start + (uint64_t)timeout_ms * 1000000ull;
    for (;;) {
        if (allow_tx) {
            const int trc = pl_service_due_tx(dev);
            if (trc < 0)
                return trc;
        }
        const int prc = pl_pump_once(dev);
        if (prc < 0)
            return prc;
        if (d->rx) {
            const int src = lora__pl_worker_service(dev, d->rx, d->rx->state);
            if (src < 0)
                return src;
        }
        if (d->rxq.len > 0)
            return lora__radio_rxq_pop(&d->rxq, out);
        if (timeout_ms == 0)
            return 0;
        if (timeout_ms > 0 && lora__radio_mono_ns() >= deadline)
            return 0;
        if (lora_radio_pump_backlog(&d->rx_pump, &bops) < PL_CHUNK)
            usleep(100);
    }
}

/* ── TX scheduling ──────────────────────────────────────────────────── */

static int pl_service_due_tx(lora_radio_device_t *dev) {
    pl_device_t *d = dev->state;
    const uint64_t now = pl_now_samples(d);
    size_t pick = d->n_tx;
    uint64_t pick_start = UINT64_MAX;
    for (size_t i = 0; i < d->n_tx; i++) {
        if (d->tx[i].start_dev <= now && d->tx[i].start_dev < pick_start) {
            pick = i;
            pick_start = d->tx[i].start_dev;
        }
    }
    if (pick == d->n_tx)
        return 0;
    pl_tx_item_t it = d->tx[pick];
    memmove(&d->tx[pick], &d->tx[pick + 1],
            (d->n_tx - pick - 1) * sizeof(*d->tx));
    d->n_tx--;
    const int status = lora__pl_execute_tx(dev, &it);
    lora_radio_tx_completion_t c;
    memset(&c, 0, sizeof c);
    c.id = it.id;
    c.lane = it.lane;
    c.user = it.user;
    c.status = status;
    c.start_sample = it.start_dev;
    c.end_sample = it.end_dev;
    const int qrc = lora__radio_txq_push(&d->txq, &c);
    if (qrc != LORA_RADIO_OK)
        return qrc;
    return 1;
}

/* ── Backend operations ─────────────────────────────────────────────── */

static void pl_rx_close(lora_radio_rx_t *rx) {
    lora_radio_device_t *dev = rx->device;
    pl_device_t *d = dev->state;
    lora__pl_stop_rx(d);
    lora__pl_worker_stop(rx->state);
    if (d->rx == rx)
        d->rx = NULL;
    lora__radio_rxq_drop_channel(&d->rxq, rx);
    lora__pl_channel_release(rx->state);
    free(rx->state);
    free(rx);
}

static void pl_device_free(lora_radio_device_t *dev) {
    pl_device_t *d = dev->state;
    if (d->rx)
        pl_rx_close(d->rx);
    lora__pl_hw_dma_stop();
    if (d->hal_up)
        lora__pl_hw_cleanup();
    free(d->tx);
    free(d->rxq.v);
    free(d->txq.v);
    free(d->dev_re);
    free(d->dev_im);
    free(d->chunk_re);
    free(d->chunk_im);
    free(d);
    free(dev);
}

static int pl_get_config(const lora_radio_device_t *dev,
                         lora_radio_device_config_t *out) {
    const pl_device_t *d = dev->state;
    *out = d->cfg;
    return LORA_RADIO_OK;
}

static int pl_get_capabilities(const lora_radio_device_t *dev,
                               lora_radio_capabilities_t *out) {
    const pl_device_t *d = dev->state;
    *out = d->caps;
    return LORA_RADIO_OK;
}

static int pl_reconfigure(lora_radio_device_t *dev,
                          const lora_radio_device_config_t *cfg) {
    pl_device_t *d = dev->state;
    if (!lora_radio_device_config_valid(cfg))
        return LORA_RADIO_ERR_INVAL;
    if (d->n_tx > 0)
        return LORA_RADIO_ERR_STATE;
    if (cfg->sample_rate_hz != d->cfg.sample_rate_hz && d->rx)
        return LORA_RADIO_ERR_STATE;
    uint64_t rf_hz = 0;
    if (d->rx) {
        const pl_channel_t *ch = d->rx->state;
        if (lora_radio_abs_freq(cfg->lo_hz, ch->cfg.center_offset_hz,
                                &rf_hz) != 0)
            return LORA_RADIO_ERR_INVAL;
    }
    const uint64_t old_samples = pl_now_samples(d);
    const uint64_t now_ns = lora__radio_mono_ns();
    lora__pl_stop_rx(d);
    const lora_radio_device_config_t old = d->cfg;
    if (lora__pl_apply_device(d, cfg) != LORA_RADIO_OK) {
        (void)lora__pl_apply_device(d, &old);
        if (d->rx)
            (void)lora__pl_restart_rx(dev);
        return LORA_RADIO_ERR_STATE;
    }
    d->cfg = *cfg;
    if (cfg->sample_rate_hz != old.sample_rate_hz) {
        d->clock_base_ns = now_ns;
        d->clock_base_samples = old_samples;
        d->clock_rate = cfg->sample_rate_hz;
    }
    if (d->rx) {
        pl_channel_t *ch = d->rx->state;
        ch->rf_hz = rf_hz;
        return lora__pl_restart_rx(dev);
    }
    return LORA_RADIO_OK;
}

static int pl_rx_open(lora_radio_device_t *dev,
                      const lora_radio_channel_config_t *cfg,
                      lora_radio_rx_t **out) {
    pl_device_t *d = dev->state;
    if (!lora_radio_channel_config_valid(cfg))
        return LORA_RADIO_ERR_INVAL;
    uint64_t rf_hz;
    if (lora_radio_abs_freq(d->cfg.lo_hz, cfg->center_offset_hz, &rf_hz) != 0)
        return LORA_RADIO_ERR_INVAL;
    if (d->rx)
        return LORA_RADIO_ERR_CAPABILITY;
    if (d->caps.max_rx_channels == 0)
        return LORA_RADIO_ERR_CAPABILITY;

    lora_radio_rx_t *rx = calloc(1, sizeof(*rx));
    pl_channel_t *ch = calloc(1, sizeof(*ch));
    if (!rx || !ch) {
        free(rx);
        free(ch);
        return LORA_RADIO_ERR_NOMEM;
    }
    const int crc = lora__pl_channel_init(ch, cfg, rf_hz, d->cfg.sample_rate_hz);
    if (crc != LORA_RADIO_OK) {
        free(ch);
        free(rx);
        return crc;
    }
    rx->device = dev;
    rx->state = ch;
    d->rx = rx;
    d->rx_streaming = false;

    int rc = lora__pl_apply_device(d, &d->cfg);
    if (rc == LORA_RADIO_OK)
        rc = lora__pl_start_rx(d);
    if (rc != LORA_RADIO_OK) {
        lora__pl_stop_rx(d);
        d->rx = NULL;
        lora__pl_channel_release(ch);
        free(ch);
        free(rx);
        return rc;
    }
    if (!d->skip_decode)
        rc = lora__pl_worker_start(ch, d->decode_inline, d->pin_decode_cpu,
                                   d->decode_cpu);
    if (rc != LORA_RADIO_OK) {
        lora__pl_stop_rx(d);
        d->rx = NULL;
        lora__pl_channel_release(ch);
        free(ch);
        free(rx);
        return rc;
    }
    *out = rx;
    return LORA_RADIO_OK;
}

static int pl_rx_reconfigure(lora_radio_rx_t *rx,
                             const lora_radio_channel_config_t *cfg) {
    lora_radio_device_t *dev = rx->device;
    pl_device_t *d = dev->state;
    if (!lora_radio_channel_config_valid(cfg))
        return LORA_RADIO_ERR_INVAL;
    uint64_t rf_hz;
    if (lora_radio_abs_freq(d->cfg.lo_hz, cfg->center_offset_hz, &rf_hz) != 0)
        return LORA_RADIO_ERR_INVAL;
    if (d->cfg.sample_rate_hz % cfg->stream_rate_hz != 0)
        return LORA_RADIO_ERR_CAPABILITY;
    lora__pl_stop_rx(d);
    pl_channel_t *ch = rx->state;
    lora__pl_worker_stop(ch);
    lora__pl_channel_release(ch);
    const int crc = lora__pl_channel_init(ch, cfg, rf_hz, d->cfg.sample_rate_hz);
    if (crc != LORA_RADIO_OK)
        return crc;
    if (!d->skip_decode) {
        const int wrc = lora__pl_worker_start(ch, d->decode_inline,
                                              d->pin_decode_cpu,
                                              d->decode_cpu);
        if (wrc != LORA_RADIO_OK) {
            lora__pl_channel_release(ch);
            return wrc;
        }
    }
    lora__radio_rxq_drop_channel(&d->rxq, rx);
    return lora__pl_start_rx(d);
}

static int pl_poll_rx(lora_radio_device_t *dev, lora_radio_rx_event_t *out) {
    return pl_pump_rx(dev, 0, out, false);
}

static int pl_rx_wait(lora_radio_device_t *dev, int timeout_ms,
                      lora_radio_rx_event_t *out) {
    return pl_pump_rx(dev, timeout_ms, out, true);
}

static int pl_get_rx_status(const lora_radio_rx_t *rx,
                            lora_radio_rx_status_t *out) {
    const pl_channel_t *ch = rx->state;
    const lora_radio_device_t *dev = rx->device;
    pl_device_t *d = dev->state;
    out->calibrated = lora_stream_detect_calibrated(ch->sd);
    out->queued = lora_stream_detect_queued(ch->sd)
                  + lora__worker_queued(&ch->worker);
    out->busy = out->queued > 0;
    out->detections = ch->detections;
    out->dropped_windows = lora__worker_dropped(&ch->worker) + ch->dropped;
    out->backlog_samples = 0;
    if (d->rx_streaming) {
        const lora_radio_pump_ops_t ops = {pl_pump_written_total, NULL, NULL,
                                           NULL};
        out->backlog_samples = lora_radio_pump_backlog(&d->rx_pump, &ops);
    }
    out->overruns = d->rx_pump.overruns;
    return LORA_RADIO_OK;
}

static int pl_tx_submit(lora_radio_device_t *dev,
                        const lora_radio_tx_request_t *req, uint32_t *id) {
    pl_device_t *d = dev->state;
    uint64_t tx_rf = 0;
    const int vrc = lora__radio_tx_validate(&d->caps, &d->cfg, req, &tx_rf);
    if (vrc != LORA_RADIO_OK)
        return vrc;

    pl_tx_item_t it;
    memset(&it, 0, sizeof it);
    it.lane = req->lane;
    it.user = req->user;
    it.freq_hz = tx_rf;
    it.gain_db = req->gain_db;
    it.phy = req->phy;
    if (lora_encode_symbols(req->payload, req->payload_len, &it.phy,
                            it.symbols, LORA_SYMBOLS_MAX, &it.n_symbols)
        != 0)
        return LORA_RADIO_ERR_INVAL;
    const size_t dur = lora_modulate_sample_count(&it.phy,
                                                  d->cfg.sample_rate_hz,
                                                  it.n_symbols);
    if (dur == 0)
        return LORA_RADIO_ERR_INVAL;

    const uint64_t now = pl_now_samples(d);
    const int src = lora__radio_tx_plan(&d->next_tx_id, now,
                                        d->lane_free, req, dur, &it.id,
                                        &it.start_dev, &it.end_dev);
    if (src != LORA_RADIO_OK)
        return src;

    if (lora__radio_queue_grow((void **)&d->tx, &d->tx_cap, d->n_tx + 1,
                      sizeof(*d->tx)) != 0)
        return LORA_RADIO_ERR_NOMEM;
    d->tx[d->n_tx++] = it;
    d->lane_free = it.end_dev;
    *id = it.id;
    return LORA_RADIO_OK;
}

static int pl_poll_tx(lora_radio_device_t *dev,
                      lora_radio_tx_completion_t *out) {
    pl_device_t *d = dev->state;
    if (d->txq.len > 0)
        return lora__radio_txq_pop(&d->txq, out);
    const int src = pl_service_due_tx(dev);
    if (src < 0)
        return src;
    if (d->txq.len > 0)
        return lora__radio_txq_pop(&d->txq, out);
    return 0;
}

static int pl_tx_frame(lora_radio_device_t *dev,
                       const lora_radio_tx_request_t *req) {
    pl_device_t *d = dev->state;
    uint32_t id = 0;
    const int rc = pl_tx_submit(dev, req, &id);
    if (rc != LORA_RADIO_OK)
        return rc;
    for (;;) {
        lora_radio_tx_completion_t c;
        if (lora__radio_txq_take(&d->txq, id, &c))
            return c.status;
        bool have = false;
        uint64_t start = 0;
        for (size_t i = 0; i < d->n_tx; i++) {
            if (d->tx[i].id == id) {
                have = true;
                start = d->tx[i].start_dev;
                break;
            }
        }
        if (!have)
            return LORA_RADIO_ERR_STATE;
        const uint64_t now = pl_now_samples(d);
        if (now < start) {
            const uint64_t wait_ns = lora__radio_samples_to_ns(start - now,
                                                      d->cfg.sample_rate_hz);
            lora__radio_sleep_ns(wait_ns > 20000000ull ? 20000000ull : wait_ns);
            continue;
        }
        const int src = pl_service_due_tx(dev);
        if (src < 0)
            return src;
    }
}

static const lora_radio_backend_ops_t pl_ops = {
    .device_free = pl_device_free,
    .get_config = pl_get_config,
    .get_capabilities = pl_get_capabilities,
    .reconfigure = pl_reconfigure,
    .rx_open = pl_rx_open,
    .rx_close = pl_rx_close,
    .rx_reconfigure = pl_rx_reconfigure,
    .poll_rx = pl_poll_rx,
    .rx_wait = pl_rx_wait,
    .get_rx_status = pl_get_rx_status,
    .tx_submit = pl_tx_submit,
    .poll_tx = pl_poll_tx,
    .tx_frame = pl_tx_frame,
    .loopback_advance = NULL,
};

lora_radio_device_t *lora_radio_pluto_open(
    const lora_radio_device_config_t *cfg,
    const lora_radio_pluto_options_t *options) {
    if (!lora_radio_device_config_valid(cfg))
        return NULL;
    const unsigned settle_ms = (options && options->settle_ms)
        ? options->settle_ms : 200u;

    lora_radio_device_t *dev = calloc(1, sizeof(*dev));
    pl_device_t *d = calloc(1, sizeof(*d));
    if (!dev || !d) {
        free(dev);
        free(d);
        return NULL;
    }
    d->settle_ms = settle_ms;
    d->skip_decode = options && options->skip_decode;
    d->decode_inline = options && options->decode_inline;
    d->pin_decode_cpu = options && options->pin_decode_cpu;
    d->decode_cpu = options ? options->decode_cpu : 0;
    d->next_tx_id = 1;
    d->caps.max_rx_channels = 1;
    d->caps.max_tx_lanes = 1;
    d->caps.concurrent_rx_tx = false;
    d->dev_re = malloc(PL_CHUNK * sizeof(float));
    d->dev_im = malloc(PL_CHUNK * sizeof(float));
    d->chunk_re = malloc(PL_TX_CHUNK * sizeof(float));
    d->chunk_im = malloc(PL_TX_CHUNK * sizeof(float));
    if (!d->dev_re || !d->dev_im || !d->chunk_re || !d->chunk_im) {
        free(d->dev_re);
        free(d->dev_im);
        free(d->chunk_re);
        free(d->chunk_im);
        free(d);
        free(dev);
        return NULL;
    }
    if (lora__pl_hw_init() != LORA_RADIO_OK) {
        free(d->dev_re);
        free(d->dev_im);
        free(d->chunk_re);
        free(d->chunk_im);
        free(d);
        free(dev);
        return NULL;
    }
    d->hal_up = true;
    d->cfg = *cfg;
    if (lora__pl_apply_device(d, cfg) != LORA_RADIO_OK) {
        lora__pl_hw_cleanup();
        free(d->dev_re);
        free(d->dev_im);
        free(d->chunk_re);
        free(d->chunk_im);
        free(d);
        free(dev);
        return NULL;
    }
    d->clock_base_ns = lora__radio_mono_ns();
    d->clock_base_samples = 0;
    d->clock_rate = d->cfg.sample_rate_hz;
    dev->ops = &pl_ops;
    dev->state = d;
    return dev;
}

#endif /* LIBLORA_RADIO_WITH_STYX */
