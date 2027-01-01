#ifndef LIBLORA_RADIO_PUMP_H
#define LIBLORA_RADIO_PUMP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Bound the per-pump work on a producer/consumer sample ring. */
#define LORA_RADIO_PUMP_MAX_CHUNKS 4u

typedef struct {
    /* Monotonic position of the producer: every sample before this index is
     * complete in the ring.  The ring position is this value modulo the ring
     * size, so the producer can never lap the reader unobserved. */
    uint64_t (*written_total)(void *ctx);
    /* Copy ``n`` samples starting at ring position ``rd`` out of the ring.
     * Returns 0 or a negative error. */
    int (*read)(void *ctx, uint32_t rd, size_t n);
    /* Process the ``n`` samples the last read copied.  Sets ``*queued`` when
     * an event became ready for the caller. */
    int (*process)(void *ctx, size_t n, bool *queued);
    void *ctx;
} lora_radio_pump_ops_t;

typedef struct {
    uint64_t rd_total;  /* monotonic samples consumed */
    uint64_t overruns;  /* ring overruns detected and resynced */
} lora_radio_pump_t;

/* Unread samples between the consumer and the producer. */
static inline uint64_t lora_radio_pump_backlog(
    const lora_radio_pump_t *p, const lora_radio_pump_ops_t *ops) {
    if (!p || !ops || !ops->written_total)
        return 0;
    const uint64_t wr = ops->written_total(ops->ctx);
    return wr >= p->rd_total ? wr - p->rd_total : 0;
}

/* Drain at most ``max_chunks`` full chunks from the ring between ``*rd`` and
 * the producer's cursor.  Stop as soon as a chunk queues an event, less than
 * one chunk is available, or the bound is reached.  Returns 1 when an event
 * was queued, 0 otherwise, or a callback's negative error.  ``rd_total``
 * advances once for each processed chunk.
 *
 * A reader a full ring behind has lost data.  The pump counts an overrun and
 * resyncs to the writer.  That is checked before each read and again after
 * it.  The second check drops a chunk when the producer reached a full ring
 * behind while it was being copied; the slot may already be torn by the next
 * write.  The dropped chunk is not processed. */
static inline int lora_radio_pump_drain(lora_radio_pump_t *p, uint32_t ring,
                                        size_t chunk, unsigned max_chunks,
                                        const lora_radio_pump_ops_t *ops) {
    if (!p || !ops || !ops->written_total || !ops->read || !ops->process
        || ring == 0 || chunk == 0)
        return -1;
    int queued = 0;
    for (unsigned i = 0; i < max_chunks; i++) {
        const uint64_t wr = ops->written_total(ops->ctx);
        if (wr < p->rd_total) {
            p->rd_total = wr;
        } else if (wr - p->rd_total >= ring) {
            p->overruns++;
            p->rd_total = wr;
            break;
        }
        if (wr - p->rd_total < chunk)
            break;
        const uint32_t rd = (uint32_t)(p->rd_total % ring);
        int rc = ops->read(ops->ctx, rd, chunk);
        if (rc < 0)
            return rc;
        const uint64_t wr_after = ops->written_total(ops->ctx);
        if (wr_after >= p->rd_total && wr_after - p->rd_total >= ring) {
            p->overruns++;
            p->rd_total = wr_after;
            break;
        }
        bool q = false;
        rc = ops->process(ops->ctx, chunk, &q);
        if (rc < 0)
            return rc;
        p->rd_total += chunk;
        if (q) {
            queued = 1;
            break;
        }
    }
    return queued;
}

/* Read a 64-bit counter exposed as two 32-bit registers that cannot be read
 * at once.  The high word changes when the low word wraps.  Repeat high,
 * low, high until both high reads agree: then no wrap fell between them and
 * the pair is consistent.  At most one wrap can fall in a read at the sample
 * rates this library runs. */
static inline uint64_t lora_radio_read_split_counter(
    uint32_t (*read_lo)(void *ctx), uint32_t (*read_hi)(void *ctx), void *ctx) {
    for (;;) {
        const uint32_t hi = read_hi(ctx);
        const uint32_t lo = read_lo(ctx);
        const uint32_t hi2 = read_hi(ctx);
        if (hi2 == hi)
            return ((uint64_t)hi2 << 32) | lo;
    }
}

#endif /* LIBLORA_RADIO_PUMP_H */
