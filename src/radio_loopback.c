/* radio_loopback.c -- host-testable radio backend.
 *
 * A virtual device clock advances in device samples.  Scheduled TX frames are
 * synthesized at each RX channel's stream rate, mixed by the difference between
 * the transmit and channel centres, and pushed through the streaming detector
 * and decoder.  The backend models the product contract without hardware. */

#include "radio_internal.h"
#include "radio_worker.h"

#include "liblora/acquire.h"
#include "liblora/mod.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

enum {
    LB_FEED_MAX = 4096,
};

typedef struct {
    uint32_t id;
    uint32_t lane;
    void *user;
    int64_t center_offset_hz;
    float gain_db;
    lora_params_t phy;
    uint16_t symbols[LORA_SYMBOLS_MAX];
    size_t n_symbols;
    uint64_t start_dev;
    uint64_t end_dev;
} lb_tx_item_t;

typedef struct lb_channel {
    lora_radio_channel_config_t cfg;
    uint64_t rf_hz;
    uint64_t dev_origin;
    uint64_t emitted;
    uint64_t acc;
    uint32_t fs_ch;
    uint32_t fs_dec;
    uint32_t decim;
    lora_stream_detect_t *sd;
    uint64_t t_origin_ns;
    size_t feed_cap;
    float *feed_re;
    float *feed_im;
    float *tx_re;
    float *tx_im;
    lora_radio_packet_gate_t gate;
    lora__worker_t worker;
} lb_channel_t;

typedef struct {
    lora_radio_device_config_t cfg;
    lora_radio_capabilities_t caps;
    uint64_t now_dev;
    uint64_t *lane_free;
    uint32_t next_tx_id;
    lora_radio_rx_t **channels;
    size_t n_channels;
    size_t channels_cap;
    lb_tx_item_t *tx;
    size_t n_tx;
    size_t tx_cap;
    bool threaded;
    lora_radio_rxq_t rxq;
    lora_radio_txq_t txq;
} lb_device_t;

static int lb_prepare(void *ctx, const lora_detection_t *det,
                      lora__worker_job_t *job) {
    lb_channel_t *ch = ctx;
    lora_window_view_t view;
    if (lora_stream_detect_window_view(ch->sd, det, &view) != 0)
        return -1;
    job->view = view;
    job->phy = ch->cfg.phy;
    job->fs_dec = ch->fs_dec;
    job->rf_hz = ch->rf_hz;
    return 0;
}

static void lb_channel_release(lb_channel_t *ch) {
    if (!ch)
        return;
    lora__worker_release(&ch->worker);
    lora_stream_detect_free(ch->sd);
    free(ch->feed_re);
    free(ch->feed_im);
    free(ch->tx_re);
    free(ch->tx_im);
    memset(ch, 0, sizeof(*ch));
}

static int lb_channel_init(lb_channel_t *ch,
                           const lora_radio_channel_config_t *cfg,
                           uint64_t rf_hz, uint32_t dev_fs, uint64_t origin) {
    memset(ch, 0, sizeof(*ch));
    ch->cfg = *cfg;
    ch->rf_hz = rf_hz;
    ch->dev_origin = origin;
    ch->fs_ch = cfg->stream_rate_hz;
    ch->t_origin_ns = (uint64_t)llround((long double)origin * 1e9L
                                        / (long double)dev_fs);
    lora__worker_init(&ch->worker, lb_prepare, ch);

    ch->sd = lora_stream_detect_new(&cfg->phy, cfg->stream_rate_hz,
                                    cfg->calibration_slots);
    if (!ch->sd) {
        lb_channel_release(ch);
        return LORA_RADIO_ERR_NOMEM;
    }
    ch->fs_dec = lora_stream_detect_fs(ch->sd);
    if (ch->fs_dec == 0 || ch->fs_ch % ch->fs_dec != 0) {
        lb_channel_release(ch);
        return LORA_RADIO_ERR_INVAL;
    }
    ch->decim = ch->fs_ch / ch->fs_dec;
    const size_t win_cap = lora_stream_detect_max_window(ch->sd);
    const int wrc = lora__worker_resize(&ch->worker, win_cap);
    if (wrc != LORA_RADIO_OK) {
        lb_channel_release(ch);
        return wrc;
    }

    const size_t ratio = (ch->fs_ch + dev_fs - 1) / dev_fs;
    ch->feed_cap = LB_FEED_MAX;
    if (ratio + 2 > ch->feed_cap)
        ch->feed_cap = ratio + 2;
    ch->feed_re = malloc(ch->feed_cap * sizeof(float));
    ch->feed_im = malloc(ch->feed_cap * sizeof(float));
    ch->tx_re = malloc(ch->feed_cap * sizeof(float));
    ch->tx_im = malloc(ch->feed_cap * sizeof(float));
    if (!ch->feed_re || !ch->feed_im || !ch->tx_re || !ch->tx_im) {
        lb_channel_release(ch);
        return LORA_RADIO_ERR_NOMEM;
    }
    return LORA_RADIO_OK;
}

/* Mix one active TX item into a channel's feed buffer. */
static int lb_mix_tx(lb_channel_t *ch, const lb_tx_item_t *item,
                     uint32_t dev_fs, uint64_t c0, size_t n_ch) {
    const int64_t rel_dev = (int64_t)item->start_dev - (int64_t)ch->dev_origin;
    const int64_t start_ch = (int64_t)llround(
        (long double)rel_dev * (long double)ch->fs_ch
        / (long double)dev_fs);
    const size_t frame_ch = lora_modulate_sample_count(
        &item->phy, ch->fs_ch, item->n_symbols);
    if (frame_ch == 0)
        return LORA_RADIO_OK;

    const int64_t c0s = (int64_t)c0;
    const int64_t c1 = c0s + (int64_t)n_ch;
    const int64_t f1 = start_ch + (int64_t)frame_ch;
    const int64_t ov0 = c0s > start_ch ? c0s : start_ch;
    const int64_t ov1 = c1 < f1 ? c1 : f1;
    if (ov0 >= ov1)
        return LORA_RADIO_OK;

    const size_t offset = (size_t)(ov0 - start_ch);
    const size_t count = (size_t)(ov1 - ov0);
    if (count > ch->feed_cap)
        return LORA_RADIO_ERR_INVAL;
    if (lora_modulate_range(item->symbols, item->n_symbols, &item->phy,
                            ch->fs_ch, offset, count, ch->tx_re, ch->tx_im)
        != 0)
        return LORA_RADIO_ERR_INVAL;

    const double delta = (double)item->center_offset_hz
                         - (double)ch->cfg.center_offset_hz;
    const double amp = pow(10.0, (double)item->gain_db / 20.0);
    const size_t base = (size_t)(ov0 - c0s);
    if (delta == 0.0) {
        for (size_t j = 0; j < count; j++) {
            ch->feed_re[base + j] += (float)(amp * ch->tx_re[j]);
            ch->feed_im[base + j] += (float)(amp * ch->tx_im[j]);
        }
        return LORA_RADIO_OK;
    }
    for (size_t j = 0; j < count; j++) {
        const double ph = 2.0 * M_PI * delta
                          * (double)(offset + j) / (double)ch->fs_ch;
        const double c = cos(ph) * amp;
        const double s = sin(ph) * amp;
        const double xr = ch->tx_re[j];
        const double xi = ch->tx_im[j];
        ch->feed_re[base + j] += (float)(xr * c - xi * s);
        ch->feed_im[base + j] += (float)(xr * s + xi * c);
    }
    return LORA_RADIO_OK;
}

static void lb_time_base_now(const lb_channel_t *ch, lora__time_base_t *tb) {
    tb->t_origin_ns = ch->t_origin_ns;
    tb->fs_ch = ch->fs_ch;
    tb->fs_dec = ch->fs_dec;
    tb->det_decim = ch->decim;
}

static int lb_emit_result(lb_device_t *d, lora_radio_rx_t *rx, lb_channel_t *ch,
                          const lora_decode_result_t *res,
                          uint64_t abs_window_start,
                          const lora__time_base_t *tb) {
    const uint64_t abs_dec_end = abs_window_start + (uint64_t)res->end;
    const uint64_t sps = (uint64_t)(1u << ch->cfg.phy.sf)
                       * (tb->fs_dec / ch->cfg.phy.bw_hz);
    if (!lora__radio_packet_accept(&ch->gate, abs_dec_end, sps))
        return LORA_RADIO_OK;
    lora_radio_rx_event_t ev;
    memset(&ev, 0, sizeof ev);
    ev.channel = rx;
    memcpy(ev.payload, res->payload, res->payload_len);
    ev.payload_len = res->payload_len;
    ev.cr = res->cr;
    ev.has_crc = res->has_crc;
    ev.crc_ok = res->crc_ok;
    ev.sync_word = res->sync_word;
    ev.preamble_len = res->preamble_len;
    ev.sample = abs_dec_end * tb->det_decim;
    ev.time_ns = tb->t_origin_ns + lora__radio_samples_to_ns(ev.sample, tb->fs_ch);
    ev.freq_offset_hz = res->freq_offset_hz;
    ev.snr_db = res->snr_db;
    ev.rssi_db = res->rssi_db;
    return lora__radio_rxq_push(&d->rxq, &ev);
}

static int lb_service_worker(lb_device_t *d, lora_radio_rx_t *rx,
                             lb_channel_t *ch) {
    if (!ch->worker.started)
        return LORA_RADIO_OK;
    lora__worker_result_t wr;
    const int got = lora__worker_collect(&ch->worker, &wr);
    if (got < 0)
        return got;
    if (got == 1 && wr.rc == 0) {
        const int erc = lb_emit_result(d, rx, ch, &wr.res,
                                       wr.det.window_start, &wr.tb);
        if (erc != LORA_RADIO_OK)
            return erc;
    }
    return lora__worker_kick(&ch->worker);
}

static int lb_service_all(lb_device_t *d) {
    for (size_t i = 0; i < d->n_channels; i++) {
        lora_radio_rx_t *rx = d->channels[i];
        const int rc = lb_service_worker(d, rx, rx->state);
        if (rc != LORA_RADIO_OK)
            return rc;
    }
    return LORA_RADIO_OK;
}

static int lb_drain_channel(lb_device_t *d, lora_radio_rx_t *rx,
                            lb_channel_t *ch) {
    if (!ch->worker.started)
        return LORA_RADIO_OK;
    for (;;) {
        const int rc = lb_service_worker(d, rx, ch);
        if (rc != LORA_RADIO_OK)
            return rc;
        if (lora__worker_idle(&ch->worker))
            return LORA_RADIO_OK;
        lora__radio_sleep_ns(100000);
    }
}

static int lb_channel_push(lb_device_t *d, lora_radio_rx_t *rx,
                           lb_channel_t *ch, size_t n_ch) {
    if (ch->worker.started) {
        const int src = lb_service_worker(d, rx, ch);
        if (src != LORA_RADIO_OK)
            return src;
        lora__worker_wait_margin(&ch->worker, ch->sd, n_ch);
    }
    const int prc = lora_stream_detect_push(ch->sd, ch->feed_re, ch->feed_im,
                                            n_ch);
    ch->emitted += n_ch;
    if (prc != 0)
        return LORA_RADIO_ERR_STATE;

    lora_detection_t det;
    int pop;
    while ((pop = lora_stream_detect_pop(ch->sd, &det)) == 1) {
        if (det.coarse < det.window_start)
            continue;
        if (ch->worker.started) {
            lora__time_base_t tb;
            lb_time_base_now(ch, &tb);
            const int erc = lora__worker_enqueue(&ch->worker, &det, &tb);
            if (erc != LORA_RADIO_OK)
                return erc;
            continue;
        }
        const int nw = lora_stream_detect_window(ch->sd, &det,
                                                 ch->worker.win_re,
                                                 ch->worker.win_im);
        if (nw <= 0)
            continue;
        lora_detection_t d_local = det;
        d_local.window_start = 0;
        d_local.window_end = (size_t)nw;
        d_local.coarse = det.coarse - det.window_start;

        lora_decode_result_t res;
        if (lora__worker_decode(&ch->worker.ops, ch->worker.win_re,
                                ch->worker.win_im, (size_t)nw, &d_local,
                                &ch->cfg.phy, ch->fs_dec, ch->rf_hz, &res)
            != 0)
            continue;
        lora__time_base_t tb;
        lb_time_base_now(ch, &tb);
        const int erc = lb_emit_result(d, rx, ch, &res, det.window_start, &tb);
        if (erc != LORA_RADIO_OK)
            return erc;
    }
    if (pop < 0)
        return LORA_RADIO_ERR_STATE;
    return LORA_RADIO_OK;
}

static int lb_emit_due(lb_device_t *d, uint64_t now) {
    for (size_t i = 0; i < d->n_tx;) {
        if (d->tx[i].end_dev <= now) {
            lora_radio_tx_completion_t c;
            memset(&c, 0, sizeof c);
            c.id = d->tx[i].id;
            c.lane = d->tx[i].lane;
            c.user = d->tx[i].user;
            c.status = LORA_RADIO_OK;
            c.start_sample = d->tx[i].start_dev;
            c.end_sample = d->tx[i].end_dev;
            const int rc = lora__radio_txq_push(&d->txq, &c);
            if (rc != LORA_RADIO_OK)
                return rc;
            memmove(&d->tx[i], &d->tx[i + 1],
                    (d->n_tx - i - 1) * sizeof(*d->tx));
            d->n_tx--;
        } else {
            i++;
        }
    }
    return LORA_RADIO_OK;
}

static int lb_advance(lora_radio_device_t *dev, uint64_t n) {
    lb_device_t *d = dev->state;
    if (d->now_dev > UINT64_MAX - n)
        return LORA_RADIO_ERR_INVAL;
    const uint64_t target = d->now_dev + n;

    for (;;) {
        int rc = lb_emit_due(d, d->now_dev);
        if (rc != LORA_RADIO_OK)
            return rc;
        if (d->now_dev >= target)
            break;

        uint64_t next = target;
        for (size_t i = 0; i < d->n_tx; i++) {
            const lb_tx_item_t *it = &d->tx[i];
            if (it->start_dev > d->now_dev && it->start_dev < next)
                next = it->start_dev;
            if (it->start_dev <= d->now_dev && it->end_dev < next)
                next = it->end_dev;
        }
        uint64_t step = next - d->now_dev;

        if (d->n_channels > 0) {
            for (size_t i = 0; i < d->n_channels; i++) {
                const lb_channel_t *ch = d->channels[i]->state;
                const uint64_t avail =
                    (uint64_t)ch->feed_cap * d->cfg.sample_rate_hz - ch->acc;
                uint64_t s = avail / ch->fs_ch;
                if (s == 0)
                    s = 1;
                if (s < step)
                    step = s;
            }
        }
        if (step == 0)
            step = 1;

        bool tx_active = false;
        for (size_t i = 0; i < d->n_tx; i++) {
            if (d->tx[i].start_dev <= d->now_dev
                && d->tx[i].end_dev > d->now_dev) {
                tx_active = true;
                break;
            }
        }
        const bool hear_tx = d->caps.concurrent_rx_tx || !tx_active;

        for (size_t i = 0; i < d->n_channels; i++) {
            lora_radio_rx_t *rx = d->channels[i];
            lb_channel_t *ch = rx->state;
            const uint64_t acc =
                ch->acc + step * (uint64_t)ch->fs_ch;
            const size_t n_ch = (size_t)(acc / d->cfg.sample_rate_hz);
            ch->acc = acc % d->cfg.sample_rate_hz;
            if (n_ch == 0)
                continue;
            if (n_ch > ch->feed_cap)
                return LORA_RADIO_ERR_STATE;
            memset(ch->feed_re, 0, n_ch * sizeof(float));
            memset(ch->feed_im, 0, n_ch * sizeof(float));
            if (hear_tx) {
                for (size_t j = 0; j < d->n_tx; j++) {
                    const lb_tx_item_t *it = &d->tx[j];
                    if (it->start_dev <= d->now_dev
                        && it->end_dev > d->now_dev) {
                        rc = lb_mix_tx(ch, it, d->cfg.sample_rate_hz,
                                       ch->emitted, n_ch);
                        if (rc != LORA_RADIO_OK)
                            return rc;
                    }
                }
            }
            rc = lb_channel_push(d, rx, ch, n_ch);
            if (rc != LORA_RADIO_OK)
                return rc;
        }
        d->now_dev += step;
    }
    return LORA_RADIO_OK;
}

/* ── Backend operations ─────────────────────────────────────────────── */

static void lb_device_free(lora_radio_device_t *dev) {
    lb_device_t *d = dev->state;
    while (d->n_channels > 0)
        lora_radio_rx_close(d->channels[0]);
    free(d->channels);
    free(d->lane_free);
    free(d->tx);
    free(d->rxq.v);
    free(d->txq.v);
    free(d);
    free(dev);
}

static int lb_get_config(const lora_radio_device_t *dev,
                         lora_radio_device_config_t *out) {
    const lb_device_t *d = dev->state;
    *out = d->cfg;
    return LORA_RADIO_OK;
}

static int lb_get_capabilities(const lora_radio_device_t *dev,
                               lora_radio_capabilities_t *out) {
    const lb_device_t *d = dev->state;
    *out = d->caps;
    return LORA_RADIO_OK;
}

static int lb_reconfigure(lora_radio_device_t *dev,
                          const lora_radio_device_config_t *cfg) {
    lb_device_t *d = dev->state;
    if (!lora_radio_device_config_valid(cfg))
        return LORA_RADIO_ERR_INVAL;
    if (d->n_tx > 0)
        return LORA_RADIO_ERR_STATE;
    if (cfg->sample_rate_hz != d->cfg.sample_rate_hz && d->n_channels > 0)
        return LORA_RADIO_ERR_STATE;

    uint64_t *rf = NULL;
    if (d->n_channels > 0) {
        rf = malloc(d->n_channels * sizeof(*rf));
        if (!rf)
            return LORA_RADIO_ERR_NOMEM;
        for (size_t i = 0; i < d->n_channels; i++) {
            const lb_channel_t *ch = d->channels[i]->state;
            if (lora_radio_abs_freq(cfg->lo_hz, ch->cfg.center_offset_hz,
                                    &rf[i]) != 0) {
                free(rf);
                return LORA_RADIO_ERR_INVAL;
            }
        }
    }
    d->cfg = *cfg;
    for (size_t i = 0; i < d->n_channels; i++) {
        lb_channel_t *ch = d->channels[i]->state;
        ch->rf_hz = rf[i];
    }
    free(rf);
    return LORA_RADIO_OK;
}

static int lb_rx_open(lora_radio_device_t *dev,
                      const lora_radio_channel_config_t *cfg,
                      lora_radio_rx_t **out) {
    lb_device_t *d = dev->state;
    if (!lora_radio_channel_config_valid(cfg))
        return LORA_RADIO_ERR_INVAL;
    uint64_t rf_hz;
    if (lora_radio_abs_freq(d->cfg.lo_hz, cfg->center_offset_hz, &rf_hz) != 0)
        return LORA_RADIO_ERR_INVAL;
    if (d->n_channels >= d->caps.max_rx_channels)
        return LORA_RADIO_ERR_CAPABILITY;

    lora_radio_rx_t *rx = calloc(1, sizeof(*rx));
    lb_channel_t *ch = calloc(1, sizeof(*ch));
    if (!rx || !ch) {
        free(rx);
        free(ch);
        return LORA_RADIO_ERR_NOMEM;
    }
    const int rc = lb_channel_init(ch, cfg, rf_hz, d->cfg.sample_rate_hz,
                                   d->now_dev);
    if (rc != LORA_RADIO_OK) {
        free(ch);
        free(rx);
        return rc;
    }
    rx->device = dev;
    rx->state = ch;
    if (d->threaded && lora__worker_start(&ch->worker, false, -1)
        != LORA_RADIO_OK) {
        lb_channel_release(ch);
        free(ch);
        free(rx);
        return LORA_RADIO_ERR_STATE;
    }
    if (lora__radio_queue_grow((void **)&d->channels, &d->channels_cap,
                      d->n_channels + 1, sizeof(*d->channels)) != 0) {
        lb_channel_release(ch);
        free(ch);
        free(rx);
        return LORA_RADIO_ERR_NOMEM;
    }
    d->channels[d->n_channels++] = rx;
    *out = rx;
    return LORA_RADIO_OK;
}

static void lb_rx_close(lora_radio_rx_t *rx) {
    lora_radio_device_t *dev = rx->device;
    lb_device_t *d = dev->state;
    lb_channel_t *ch = rx->state;
    (void)lb_drain_channel(d, rx, ch);
    for (size_t i = 0; i < d->n_channels; i++) {
        if (d->channels[i] == rx) {
            memmove(&d->channels[i], &d->channels[i + 1],
                    (d->n_channels - i - 1) * sizeof(*d->channels));
            d->n_channels--;
            break;
        }
    }
    lora__radio_rxq_drop_channel(&d->rxq, rx);
    lb_channel_release(ch);
    free(ch);
    free(rx);
}

static int lb_rx_reconfigure(lora_radio_rx_t *rx,
                             const lora_radio_channel_config_t *cfg) {
    lora_radio_device_t *dev = rx->device;
    lb_device_t *d = dev->state;
    if (!lora_radio_channel_config_valid(cfg))
        return LORA_RADIO_ERR_INVAL;
    uint64_t rf_hz;
    if (lora_radio_abs_freq(d->cfg.lo_hz, cfg->center_offset_hz, &rf_hz) != 0)
        return LORA_RADIO_ERR_INVAL;

    lb_channel_t *next = calloc(1, sizeof(*next));
    if (!next)
        return LORA_RADIO_ERR_NOMEM;
    const int rc = lb_channel_init(next, cfg, rf_hz, d->cfg.sample_rate_hz,
                                   d->now_dev);
    if (rc != LORA_RADIO_OK) {
        free(next);
        return rc;
    }
    if (d->threaded && lora__worker_start(&next->worker, false, -1)
        != LORA_RADIO_OK) {
        lb_channel_release(next);
        free(next);
        return LORA_RADIO_ERR_STATE;
    }
    lb_channel_t *ch = rx->state;
    const int drc = lb_drain_channel(d, rx, ch);
    if (drc != LORA_RADIO_OK) {
        lb_channel_release(next);
        free(next);
        return drc;
    }
    lb_channel_release(ch);
    free(ch);
    rx->state = next;
    lora__radio_rxq_drop_channel(&d->rxq, rx);
    return LORA_RADIO_OK;
}

static int lb_poll_rx(lora_radio_device_t *dev, lora_radio_rx_event_t *out) {
    lb_device_t *d = dev->state;
    const int src = lb_service_all(d);
    if (src != LORA_RADIO_OK)
        return src;
    return lora__radio_rxq_pop(&d->rxq, out);
}

static int lb_rx_wait(lora_radio_device_t *dev, int timeout_ms,
                      lora_radio_rx_event_t *out) {
    lb_device_t *d = dev->state;
    if (!d->threaded) {
        const int src = lb_service_all(d);
        if (src != LORA_RADIO_OK)
            return src;
        return lora__radio_rxq_pop(&d->rxq, out);
    }
    const uint64_t start = lora__radio_mono_ns();
    const uint64_t deadline = (timeout_ms < 0)
        ? UINT64_MAX
        : start + (uint64_t)timeout_ms * 1000000ull;
    for (;;) {
        const int src = lb_service_all(d);
        if (src != LORA_RADIO_OK)
            return src;
        const int rc = lora__radio_rxq_pop(&d->rxq, out);
        if (rc != 0)
            return rc;
        if (timeout_ms == 0)
            return 0;
        if (timeout_ms > 0 && lora__radio_mono_ns() >= deadline)
            return 0;
        lora__radio_sleep_ns(100000);
    }
}

static int lb_get_rx_status(const lora_radio_rx_t *rx,
                            lora_radio_rx_status_t *out) {
    const lb_channel_t *ch = rx->state;
    out->calibrated = lora_stream_detect_calibrated(ch->sd);
    out->queued = lora_stream_detect_queued(ch->sd)
                  + lora__worker_queued(&ch->worker);
    out->busy = out->queued > 0;
    out->detections = 0;
    out->dropped_windows = 0;
    out->backlog_samples = 0;
    out->overruns = 0;
    return LORA_RADIO_OK;
}

static int lb_tx_submit(lora_radio_device_t *dev,
                        const lora_radio_tx_request_t *req, uint32_t *id) {
    lb_device_t *d = dev->state;
    const int vrc = lora__radio_tx_validate(&d->caps, &d->cfg, req, NULL);
    if (vrc != LORA_RADIO_OK)
        return vrc;

    lb_tx_item_t it;
    memset(&it, 0, sizeof it);
    it.lane = req->lane;
    it.user = req->user;
    it.center_offset_hz = req->center_offset_hz;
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
    const int src = lora__radio_tx_plan(&d->next_tx_id, d->now_dev,
                                        d->lane_free[it.lane], req, dur,
                                        &it.id, &it.start_dev, &it.end_dev);
    if (src != LORA_RADIO_OK)
        return src;

    if (lora__radio_queue_grow((void **)&d->tx, &d->tx_cap, d->n_tx + 1,
                      sizeof(*d->tx)) != 0)
        return LORA_RADIO_ERR_NOMEM;
    d->tx[d->n_tx++] = it;
    d->lane_free[it.lane] = it.end_dev;
    *id = it.id;
    return LORA_RADIO_OK;
}

static int lb_poll_tx(lora_radio_device_t *dev,
                      lora_radio_tx_completion_t *out) {
    lb_device_t *d = dev->state;
    return lora__radio_txq_pop(&d->txq, out);
}

static int lb_tx_frame(lora_radio_device_t *dev,
                       const lora_radio_tx_request_t *req) {
    lb_device_t *d = dev->state;
    uint32_t id = 0;
    const int rc = lb_tx_submit(dev, req, &id);
    if (rc != LORA_RADIO_OK)
        return rc;
    uint64_t target = 0;
    bool found = false;
    for (size_t i = 0; i < d->n_tx; i++) {
        if (d->tx[i].id == id) {
            target = d->tx[i].end_dev;
            found = true;
            break;
        }
    }
    if (!found)
        return LORA_RADIO_ERR_STATE;
    if (d->now_dev < target) {
        const int arc = lb_advance(dev, target - d->now_dev);
        if (arc != LORA_RADIO_OK)
            return arc;
    }
    lora_radio_tx_completion_t c;
    if (!lora__radio_txq_take(&d->txq, id, &c))
        return LORA_RADIO_ERR_STATE;
    return c.status;
}

static const lora_radio_backend_ops_t lb_ops = {
    .device_free = lb_device_free,
    .get_config = lb_get_config,
    .get_capabilities = lb_get_capabilities,
    .reconfigure = lb_reconfigure,
    .rx_open = lb_rx_open,
    .rx_close = lb_rx_close,
    .rx_reconfigure = lb_rx_reconfigure,
    .poll_rx = lb_poll_rx,
    .rx_wait = lb_rx_wait,
    .get_rx_status = lb_get_rx_status,
    .tx_submit = lb_tx_submit,
    .poll_tx = lb_poll_tx,
    .tx_frame = lb_tx_frame,
    .loopback_advance = lb_advance,
};

lora_radio_device_t *lora_radio_loopback_open(
    const lora_radio_device_config_t *cfg,
    const lora_radio_loopback_options_t *options) {
    if (!lora_radio_device_config_valid(cfg))
        return NULL;
    const uint32_t max_rx = (options && options->max_rx_channels)
        ? options->max_rx_channels : 1u;
    const uint32_t max_lanes = (options && options->max_tx_lanes)
        ? options->max_tx_lanes : 1u;
    /* false is the zero value of concurrent_rx_tx, so honour it only when
     * both capacities are explicit. */
    const bool concurrent = !(options && options->max_rx_channels
                              && options->max_tx_lanes
                              && !options->concurrent_rx_tx);
    const bool threaded = options && options->threaded;

    lora_radio_device_t *dev = calloc(1, sizeof(*dev));
    lb_device_t *d = calloc(1, sizeof(*d));
    if (!dev || !d) {
        free(dev);
        free(d);
        return NULL;
    }
    d->cfg = *cfg;
    d->caps.max_rx_channels = max_rx;
    d->caps.max_tx_lanes = max_lanes;
    d->caps.concurrent_rx_tx = concurrent;
    d->threaded = threaded;
    d->next_tx_id = 1;
    d->lane_free = calloc(max_lanes, sizeof(*d->lane_free));
    if (!d->lane_free) {
        free(dev);
        free(d);
        return NULL;
    }
    dev->ops = &lb_ops;
    dev->state = d;
    return dev;
}
