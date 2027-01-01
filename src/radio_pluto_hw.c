/* radio_pluto_hw.c -- Styx HAL and DDR DMA layer for the Pluto backend. */

#include "radio_pluto_internal.h"

#ifdef LIBLORA_RADIO_WITH_STYX

#include "hal.h"
#include "dma_rx.h"
#include "dma_tx.h"

#include "liblora/mod.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <unistd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int lora__pl_hw_init(void) {
    return hal_init() == 0 ? LORA_RADIO_OK : LORA_RADIO_ERR_STATE;
}

void lora__pl_hw_cleanup(void) { hal_cleanup(); }

void lora__pl_hw_dma_stop(void) {
    dma_rx_stop();
    dma_tx_stop();
}

uint32_t lora__pl_rx_ring_samples(void) {
    return (uint32_t)DMA_RX_BUF_SAMPLES;
}

int lora__pl_hw_read(uint32_t rd, size_t n, float *re, float *im) {
    if (dma_rx_read(rd, n, re, im) <= 0)
        return LORA_RADIO_ERR_STATE;
    return LORA_RADIO_OK;
}

static int pl_sync_sample_rate(pl_device_t *d, uint32_t rate) {
    if (hal_ad9361_set_sample_rate(rate) != 0)
        return LORA_RADIO_ERR_STATE;
    lora__radio_sleep_ms(d->settle_ms);
    return LORA_RADIO_OK;
}

static float pl_atten_db(const lora_radio_device_config_t *cfg,
                         float gain_db) {
    double atten = (double)PL_TX_MAX_DBM
                   - ((double)cfg->tx_power_dbm + (double)gain_db);
    if (atten < 0.0)
        atten = 0.0;
    if (atten > (double)PL_TX_ATTEN_MAX_DB)
        atten = (double)PL_TX_ATTEN_MAX_DB;
    return (float)atten;
}

int lora__pl_apply_device(pl_device_t *d,
                           const lora_radio_device_config_t *cfg) {
    if (!d->hal_up)
        return LORA_RADIO_ERR_STATE;
    if (pl_sync_sample_rate(d, cfg->sample_rate_hz) != LORA_RADIO_OK)
        return LORA_RADIO_ERR_STATE;
    if (hal_ad9361_set_rx_lo(cfg->lo_hz) != 0
        || hal_ad9361_set_rx_bandwidth(cfg->analog_bw_hz) != 0
        || hal_ad9361_set_tx_lo(cfg->lo_hz) != 0
        || hal_ad9361_set_tx_bandwidth(cfg->analog_bw_hz) != 0
        || hal_ad9361_set_rx_gain_mode("manual") != 0
        || hal_ad9361_set_rx_gain(cfg->rx_gain_db) != 0
        || hal_ad9361_set_tx_attenuation(pl_atten_db(cfg, 0.0f)) != 0)
        return LORA_RADIO_ERR_STATE;
    lora__radio_sleep_ms(d->settle_ms);
    return LORA_RADIO_OK;
}

static uint32_t pl_rx_count_lo(void *ctx) {
    (void)ctx;
    return hal_reg_read(REG_IQ_DMA_RX_SAMPLE_COUNT);
}

/* The fabric's wrap count is the counter's 16-bit high word. */
static uint32_t pl_rx_count_hi(void *ctx) {
    (void)ctx;
    return hal_reg_read(REG_IQ_DMA_RX_WRAP_COUNT) & 0xffffu;
}

uint64_t lora__pl_rx_written_total(void) {
    const uint32_t wr = dma_rx_wr_ptr();
    __sync_synchronize();
    const uint64_t abs =
        lora_radio_read_split_counter(pl_rx_count_lo, pl_rx_count_hi, NULL);
    const uint64_t ring = (uint64_t)DMA_RX_BUF_SAMPLES;
    const uint64_t rem = abs % ring;
    const uint64_t behind = (rem + ring - (uint64_t)wr) % ring;
    return abs - behind;
}

int lora__pl_start_rx(pl_device_t *d) {
    if (!d->rx || d->rx_streaming)
        return LORA_RADIO_OK;
    if (dma_rx_start() != 0)
        return LORA_RADIO_ERR_STATE;
    d->rx_streaming = true;
    d->rx_pump.rd_total = lora__pl_rx_written_total();
    d->rx_pump.overruns = 0;
    pl_channel_t *ch = d->rx->state;
    ch->t_origin_ns = lora__radio_mono_ns();
    return LORA_RADIO_OK;
}

void lora__pl_stop_rx(pl_device_t *d) {
    if (!d->rx_streaming)
        return;
    dma_rx_stop();
    d->rx_streaming = false;
}

/* ── TX execution ───────────────────────────────────────────────────── */

static int pl_feed_range(pl_device_t *d, const pl_tx_item_t *it,
                         uint64_t off, size_t n) {
    if (lora_modulate_range(it->symbols, it->n_symbols, &it->phy,
                            d->cfg.sample_rate_hz, (size_t)off, n,
                            d->chunk_re, d->chunk_im) != 0)
        return LORA_RADIO_ERR_STATE;
    if (dma_tx_stream_feed_fixed(d->chunk_re, d->chunk_im, n, 2047.0f) != 0)
        return LORA_RADIO_ERR_STATE;
    return LORA_RADIO_OK;
}

static int pl_stream_tx(lora_radio_device_t *dev, const pl_tx_item_t *it) {
    pl_device_t *d = dev->state;
    const uint64_t dur = it->end_dev - it->start_dev;
    const uint32_t rate = d->cfg.sample_rate_hz;
    if (dma_tx_stream_arm() != 0)
        return LORA_RADIO_ERR_STATE;

    uint64_t prefill = dur;
    if (prefill > PL_TX_PREFILL_MAX)
        prefill = PL_TX_PREFILL_MAX;
    uint64_t fed = 0;
    while (fed < prefill) {
        const size_t n = (prefill - fed < PL_TX_CHUNK)
            ? (size_t)(prefill - fed) : PL_TX_CHUNK;
        const int rc = pl_feed_range(d, it, fed, n);
        if (rc != LORA_RADIO_OK) {
            dma_tx_stop();
            return rc;
        }
        fed += n;
    }
    if (dma_tx_stream_trigger() != 0) {
        dma_tx_stop();
        return LORA_RADIO_ERR_STATE;
    }
    while (fed < dur) {
        /* A feed that falls this far behind the DAC has already corrupted
         * the frame on air, so report it.  The depth read lags the DAC, so
         * the guard is well above zero. */
        if (dma_tx_stream_depth() < PL_TX_UNDERRUN_GUARD) {
            dma_tx_stream_stop();
            return LORA_RADIO_ERR_STATE;
        }
        const int32_t avail = dma_tx_stream_available();
        if (avail < PL_TX_CHUNK) {
            usleep(200);
            continue;
        }
        const size_t n = (dur - fed < PL_TX_CHUNK)
            ? (size_t)(dur - fed) : PL_TX_CHUNK;
        const int rc = pl_feed_range(d, it, fed, n);
        if (rc != LORA_RADIO_OK) {
            dma_tx_stream_stop();
            return rc;
        }
        fed += n;
    }
    dma_tx_stream_drain(rate);
    dma_tx_stream_stop();
    return LORA_RADIO_OK;
}

int lora__pl_execute_tx(lora_radio_device_t *dev, const pl_tx_item_t *it) {
    pl_device_t *d = dev->state;
    int status = LORA_RADIO_OK;

    lora__pl_stop_rx(d);
    if (hal_ad9361_set_tx_lo(it->freq_hz) != 0
        || hal_ad9361_set_tx_bandwidth(d->cfg.analog_bw_hz) != 0
        || hal_ad9361_set_tx_attenuation(pl_atten_db(&d->cfg, it->gain_db))
               != 0) {
        status = LORA_RADIO_ERR_STATE;
        goto restore;
    }
    lora__radio_sleep_ms(d->settle_ms);

    status = pl_stream_tx(dev, it);

restore:
    (void)hal_ad9361_set_tx_lo(d->cfg.lo_hz);
    if (d->rx) {
        const int rrc = lora__pl_restart_rx(dev);
        if (rrc != LORA_RADIO_OK && status == LORA_RADIO_OK)
            status = rrc;
    }
    return status;
}

#endif /* LIBLORA_RADIO_WITH_STYX */
