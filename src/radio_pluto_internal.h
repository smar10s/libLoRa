#ifndef LIBLORA_RADIO_PLUTO_INTERNAL_H
#define LIBLORA_RADIO_PLUTO_INTERNAL_H

/* Library-internal types for the Pluto backend split: the HAL-free channel
 * engine, the Styx/DMA hardware layer, and the device glue. */

#include "radio_internal.h"
#include "radio_pump.h"
#include "radio_worker.h"

#include "liblora/acquire.h"

#include <pthread.h>

enum {
    PL_FIR_TAPS = 31,
    PL_CHUNK = 4096,
    PL_TX_CHUNK = 4096,
    PL_TX_PREFILL_MAX = 4u * 1024u * 1024u,
    PL_TX_UNDERRUN_GUARD = 65536,
    PL_ROT_TABLE_MAX = 1u << 16,
};

/* Nominal full-gain reference for the dBm-to-attenuation mapping.  The AD9361
 * gain step is an attenuation relative to its maximum; this constant is a
 * documented, uncalibrated reference, not a measured output power. */
#define PL_TX_MAX_DBM 10.0f
#define PL_TX_ATTEN_MAX_DB 89.75f

typedef struct {
    uint32_t id;
    uint32_t lane;
    void *user;
    uint64_t freq_hz;
    float gain_db;
    lora_params_t phy;
    uint16_t symbols[LORA_SYMBOLS_MAX];
    size_t n_symbols;
    uint64_t start_dev;
    uint64_t end_dev;
} pl_tx_item_t;

/* Timing inputs captured when a detection is queued.  A result keeps the
 * time base it was received under, even if TX restarts RX before it lands. */
typedef lora__time_base_t pl_time_base_t;

typedef struct {
    lora_radio_channel_config_t cfg;
    uint64_t rf_hz;
    uint32_t fs_ch;
    uint32_t decim;
    uint32_t fs_dec;
    uint32_t det_decim;
    lora_stream_detect_t *sd;

    float fir[PL_FIR_TAPS];
    float ring_re[PL_FIR_TAPS];
    float ring_im[PL_FIR_TAPS];
    size_t ring_pos;
    uint64_t in_count;

    bool rot_table;
    float *rot_cos;
    float *rot_sin;
    size_t rot_period;
    size_t rot_pos;
    double rot_step;
    float rot_cur_re, rot_cur_im;
    float rot_step_re, rot_step_im;

    uint64_t t_origin_ns;

    lora_radio_packet_gate_t gate;

    uint64_t detections;
    uint64_t dropped;

    /* Decode worker (shared with the loopback backend).  The channel owns one
     * detector ring; the worker copies each in-place window into its own
     * buffer, guarded by the ring margin and the window buffer wait. */
    lora__worker_t worker;

    float *ch_re;
    float *ch_im;
} pl_channel_t;

typedef struct {
    lora_radio_device_config_t cfg;
    lora_radio_capabilities_t caps;
    unsigned settle_ms;
    bool skip_decode;
    bool decode_inline;
    bool pin_decode_cpu;
    int decode_cpu;
    bool hal_up;
    bool rx_streaming;
    lora_radio_rx_t *rx;
    lora_radio_pump_t rx_pump;

    uint64_t clock_base_ns;
    uint64_t clock_base_samples;
    uint32_t clock_rate;

    pl_tx_item_t *tx;
    size_t n_tx;
    size_t tx_cap;
    uint32_t next_tx_id;
    uint64_t lane_free;
    lora_radio_rxq_t rxq;
    lora_radio_txq_t txq;

    float *dev_re;
    float *dev_im;
    float *chunk_re;
    float *chunk_im;
} pl_device_t;

/* Channel engine (radio_pluto_channel.c). */
int lora__pl_channel_init(pl_channel_t *ch,
                          const lora_radio_channel_config_t *cfg,
                          uint64_t rf_hz, uint32_t dev_fs);
void lora__pl_channel_release(pl_channel_t *ch);
/* Internal test hook: convert one full-rate chunk into channel-rate samples. */
size_t lora__pl_convert(pl_channel_t *ch, const float *in_re,
                        const float *in_im, size_t ns,
                        const float **out_re, const float **out_im);
int lora__pl_channel_reset_dsp(pl_channel_t *ch);
int lora__pl_worker_start(pl_channel_t *ch, bool decode_inline, bool pin_cpu,
                          int decode_cpu);
void lora__pl_worker_stop(pl_channel_t *ch);
int lora__pl_worker_service(lora_radio_device_t *dev, lora_radio_rx_t *rx,
                               pl_channel_t *ch);
int lora__pl_worker_drain(lora_radio_device_t *dev, lora_radio_rx_t *rx,
                          pl_channel_t *ch);
int lora__pl_process_chunk(lora_radio_device_t *dev, lora_radio_rx_t *rx,
                           pl_channel_t *ch, const float *in_re,
                           const float *in_im, size_t ns);

/* Hardware layer (radio_pluto_hw.c). */
int lora__pl_hw_init(void);
void lora__pl_hw_cleanup(void);
void lora__pl_hw_dma_stop(void);
int lora__pl_apply_device(pl_device_t *d,
                          const lora_radio_device_config_t *cfg);
int lora__pl_start_rx(pl_device_t *d);
void lora__pl_stop_rx(pl_device_t *d);
uint64_t lora__pl_rx_written_total(void);
uint32_t lora__pl_rx_ring_samples(void);
int lora__pl_hw_read(uint32_t rd, size_t n, float *re, float *im);
int lora__pl_execute_tx(lora_radio_device_t *dev, const pl_tx_item_t *it);

/* Device glue (radio_pluto.c). */
int lora__pl_restart_rx(lora_radio_device_t *dev);

#endif /* LIBLORA_RADIO_PLUTO_INTERNAL_H */
