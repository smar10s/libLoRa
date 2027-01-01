#ifndef LIBLORA_RADIO_INTERNAL_H
#define LIBLORA_RADIO_INTERNAL_H

#include "liblora_radio/radio.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct lora_radio_backend_ops {
    void (*device_free)(lora_radio_device_t *);
    int (*get_config)(const lora_radio_device_t *, lora_radio_device_config_t *);
    int (*get_capabilities)(const lora_radio_device_t *,
                            lora_radio_capabilities_t *);
    int (*reconfigure)(lora_radio_device_t *, const lora_radio_device_config_t *);
    int (*rx_open)(lora_radio_device_t *, const lora_radio_channel_config_t *,
                   lora_radio_rx_t **);
    void (*rx_close)(lora_radio_rx_t *);
    int (*rx_reconfigure)(lora_radio_rx_t *,
                          const lora_radio_channel_config_t *);
    int (*poll_rx)(lora_radio_device_t *, lora_radio_rx_event_t *);
    int (*rx_wait)(lora_radio_device_t *, int, lora_radio_rx_event_t *);
    int (*get_rx_status)(const lora_radio_rx_t *, lora_radio_rx_status_t *);
    int (*tx_submit)(lora_radio_device_t *, const lora_radio_tx_request_t *,
                     uint32_t *);
    int (*poll_tx)(lora_radio_device_t *, lora_radio_tx_completion_t *);
    int (*tx_frame)(lora_radio_device_t *,
                    const lora_radio_tx_request_t *);
    int (*loopback_advance)(lora_radio_device_t *, uint64_t);
} lora_radio_backend_ops_t;

struct lora_radio_device {
    const lora_radio_backend_ops_t *ops;
    void *state;
};

struct lora_radio_rx {
    lora_radio_device_t *device;
    void *state;
};


/* Shared backend helpers: event/completion queues, the same-packet rule,
 * and TX request checks. */
typedef struct {
    lora_radio_rx_event_t *v;
    size_t cap;
    size_t head;
    size_t len;
} lora_radio_rxq_t;
typedef struct {
    lora_radio_tx_completion_t *v;
    size_t cap;
    size_t head;
    size_t len;
} lora_radio_txq_t;
/* The last decode's end, in decimated samples.  A decode that ends within a
 * symbol of it is the same packet, found twice. */
typedef struct {
    uint64_t last_end;
    bool have_end;
} lora_radio_packet_gate_t;
int lora__radio_queue_grow(void **v, size_t *cap, size_t need, size_t elem);
int lora__radio_rxq_push(lora_radio_rxq_t *q,
                         const lora_radio_rx_event_t *ev);
int lora__radio_rxq_pop(lora_radio_rxq_t *q, lora_radio_rx_event_t *out);
void lora__radio_rxq_drop_channel(lora_radio_rxq_t *q, lora_radio_rx_t *rx);
int lora__radio_txq_push(lora_radio_txq_t *q,
                         const lora_radio_tx_completion_t *c);
int lora__radio_txq_pop(lora_radio_txq_t *q,
                        lora_radio_tx_completion_t *out);
int lora__radio_txq_take(lora_radio_txq_t *q, uint32_t id,
                         lora_radio_tx_completion_t *out);
bool lora__radio_packet_accept(lora_radio_packet_gate_t *g, uint64_t end,
                               uint64_t sps);
int lora__radio_tx_validate(const lora_radio_capabilities_t *caps,
                            const lora_radio_device_config_t *cfg,
                            const lora_radio_tx_request_t *req,
                            uint64_t *tx_rf_hz);
int lora__radio_tx_plan(uint32_t *next_id, uint64_t now, uint64_t lane_free,
                        const lora_radio_tx_request_t *req, uint64_t dur,
                        uint32_t *id, uint64_t *start, uint64_t *end);
uint64_t lora__radio_mono_ns(void);
void lora__radio_sleep_ns(uint64_t ns);
void lora__radio_sleep_ms(unsigned ms);
uint64_t lora__radio_samples_to_ns(uint64_t samples, uint32_t fs);
int lora_radio_device_config_valid(const lora_radio_device_config_t *cfg);
int lora_radio_abs_freq(uint64_t lo_hz, int64_t offset_hz, uint64_t *out);
int lora_radio_channel_config_valid(const lora_radio_channel_config_t *cfg);

#endif
