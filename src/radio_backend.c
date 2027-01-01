/* radio_backend.c -- shared radio backend helpers: event and completion
 * queues, the same-packet rule, TX checks, and time conversion. */

#include "radio_internal.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int lora__radio_queue_grow(void **v, size_t *cap, size_t need, size_t elem) {
    if (need <= *cap)
        return 0;
    size_t next = *cap ? *cap * 2 : 8;
    while (next < need)
        next *= 2;
    void *p = realloc(*v, next * elem);
    if (!p)
        return -1;
    *v = p;
    *cap = next;
    return 0;
}

int lora__radio_rxq_push(lora_radio_rxq_t *q,
                         const lora_radio_rx_event_t *ev) {
    if (q->head > 0 && q->head + q->len >= q->cap) {
        memmove(q->v, q->v + q->head, q->len * sizeof(*q->v));
        q->head = 0;
    }
    if (lora__radio_queue_grow((void **)&q->v, &q->cap, q->head + q->len + 1,
                               sizeof(*q->v)) != 0)
        return LORA_RADIO_ERR_NOMEM;
    q->v[q->head + q->len++] = *ev;
    return LORA_RADIO_OK;
}

int lora__radio_rxq_pop(lora_radio_rxq_t *q, lora_radio_rx_event_t *out) {
    if (q->len == 0)
        return 0;
    *out = q->v[q->head++];
    q->len--;
    if (q->len == 0)
        q->head = 0;
    return 1;
}

void lora__radio_rxq_drop_channel(lora_radio_rxq_t *q, lora_radio_rx_t *rx) {
    size_t w = q->head;
    for (size_t i = q->head; i < q->head + q->len; i++) {
        if (q->v[i].channel != rx)
            q->v[w++] = q->v[i];
    }
    q->len = w - q->head;
    if (q->len == 0)
        q->head = 0;
}

int lora__radio_txq_push(lora_radio_txq_t *q,
                         const lora_radio_tx_completion_t *c) {
    if (q->head > 0 && q->head + q->len >= q->cap) {
        memmove(q->v, q->v + q->head, q->len * sizeof(*q->v));
        q->head = 0;
    }
    if (lora__radio_queue_grow((void **)&q->v, &q->cap, q->head + q->len + 1,
                               sizeof(*q->v)) != 0)
        return LORA_RADIO_ERR_NOMEM;
    q->v[q->head + q->len++] = *c;
    return LORA_RADIO_OK;
}

int lora__radio_txq_pop(lora_radio_txq_t *q,
                        lora_radio_tx_completion_t *out) {
    if (q->len == 0)
        return 0;
    *out = q->v[q->head++];
    q->len--;
    if (q->len == 0)
        q->head = 0;
    return 1;
}

int lora__radio_txq_take(lora_radio_txq_t *q, uint32_t id,
                         lora_radio_tx_completion_t *out) {
    for (size_t i = q->head; i < q->head + q->len; i++) {
        if (q->v[i].id == id) {
            *out = q->v[i];
            memmove(&q->v[i], &q->v[i + 1],
                    (q->head + q->len - i - 1) * sizeof(*q->v));
            q->len--;
            if (q->len == 0)
                q->head = 0;
            return 1;
        }
    }
    return 0;
}

bool lora__radio_packet_accept(lora_radio_packet_gate_t *g, uint64_t end,
                               uint64_t sps) {
    if (g->have_end
        && (end > g->last_end ? end - g->last_end : g->last_end - end) <= sps)
        return false;
    g->last_end = end;
    g->have_end = true;
    return true;
}

int lora__radio_tx_validate(const lora_radio_capabilities_t *caps,
                            const lora_radio_device_config_t *cfg,
                            const lora_radio_tx_request_t *req,
                            uint64_t *tx_rf_hz) {
    if (!caps || !cfg || !req)
        return LORA_RADIO_ERR_INVAL;
    if (req->lane >= caps->max_tx_lanes)
        return LORA_RADIO_ERR_CAPABILITY;
    if (lora_params_valid(&req->phy) != 0)
        return LORA_RADIO_ERR_INVAL;
    if (!req->payload || req->payload_len < 1
        || req->payload_len > LORA_PAYLOAD_MAX)
        return LORA_RADIO_ERR_INVAL;
    if (!isfinite(req->gain_db))
        return LORA_RADIO_ERR_INVAL;
    uint64_t rf = 0;
    if (lora_radio_abs_freq(cfg->lo_hz, req->center_offset_hz, &rf) != 0)
        return LORA_RADIO_ERR_INVAL;
    if (tx_rf_hz)
        *tx_rf_hz = rf;
    return LORA_RADIO_OK;
}

int lora__radio_tx_plan(uint32_t *next_id, uint64_t now, uint64_t lane_free,
                        const lora_radio_tx_request_t *req, uint64_t dur,
                        uint32_t *id, uint64_t *start, uint64_t *end) {
    if (!next_id || !req || !id || !start || !end)
        return LORA_RADIO_ERR_INVAL;
    uint64_t want = req->start_sample ? req->start_sample : now;
    if (want < now)
        want = now;
    if (want < lane_free)
        want = lane_free;
    if (want > UINT64_MAX - dur)
        return LORA_RADIO_ERR_INVAL;
    *start = want;
    *end = want + dur;
    *id = (*next_id)++;
    if (*next_id == 0)
        *next_id = 1;
    return LORA_RADIO_OK;
}

uint64_t lora__radio_mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

void lora__radio_sleep_ns(uint64_t ns) {
    struct timespec ts;
    ts.tv_sec = (time_t)(ns / 1000000000ull);
    ts.tv_nsec = (long)(ns % 1000000000ull);
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR)
        ;
}

void lora__radio_sleep_ms(unsigned ms) {
    if (ms > 0)
        lora__radio_sleep_ns((uint64_t)ms * 1000000ull);
}

uint64_t lora__radio_samples_to_ns(uint64_t samples, uint32_t fs) {
    const uint64_t sec = samples / fs;
    const uint64_t rem = samples % fs;
    return sec * 1000000000ull + (rem * 1000000000ull) / fs;
}
