/* test_radio_pump.c -- the radio backends' sample-ring pump.
 *
 * Internal-unit test of src/radio_pump.h.  A fake producer stands in for the
 * Pluto's DMA ring, so overruns, a chunk overwritten while it is copied, and
 * a split counter read across a wrap can be forced exactly. */

#include "liblora_radio/radio.h"
#include "radio_pump.h"
#include "test_util.h"

typedef struct {
    uint32_t ring;
    size_t chunk;
    uint64_t total;
    uint64_t grow;       /* producer advance per processed chunk */
    uint64_t grow_read;  /* producer advance during each read */
    unsigned calls;      /* process calls */
    unsigned reads;
    unsigned queue_at;
    unsigned fail_at;
    bool fail_read;
    uint32_t rds[16];
} pump_fake_t;

static uint64_t pump_fake_total(void *ctx) {
    return ((pump_fake_t *)ctx)->total;
}

static int pump_fake_read(void *ctx, uint32_t rd, size_t n) {
    pump_fake_t *f = ctx;
    (void)n;
    if (f->reads < 16)
        f->rds[f->reads] = rd;
    f->reads++;
    if (f->fail_read)
        return LORA_RADIO_ERR_STATE;
    f->total += f->grow_read;
    return 0;
}

static int pump_fake_process(void *ctx, size_t n, bool *queued) {
    pump_fake_t *f = ctx;
    (void)n;
    f->calls++;
    if (f->fail_at && f->calls == f->fail_at)
        return LORA_RADIO_ERR_STATE;
    if (f->queue_at && f->calls == f->queue_at)
        *queued = true;
    f->total += f->grow;
    return 0;
}

static lora_radio_pump_ops_t fake_ops(pump_fake_t *f) {
    return (lora_radio_pump_ops_t){pump_fake_total, pump_fake_read,
                                   pump_fake_process, f};
}

static void test_pump_drain_stops_when_event_queued(void) {
    TEST_BEGIN("pump stops at the chunk that queues an event");
    pump_fake_t f = {.ring = 16 * 4096u, .chunk = 4096, .queue_at = 2,
                     .total = 19u * 4096u};
    lora_radio_pump_t p = {.rd_total = 15u * 4096u};
    const lora_radio_pump_ops_t ops = fake_ops(&f);
    const int rc = lora_radio_pump_drain(&p, f.ring, f.chunk, 8, &ops);
    if (rc != 1 || f.calls != 2 || p.rd_total != 17u * 4096u
        || f.rds[0] != 15u * 4096u || f.rds[1] != 0) {
        TEST_FAIL("rc=%d calls=%u rd_total=%llu rd0=%u rd1=%u", rc, f.calls,
                  (unsigned long long)p.rd_total, f.rds[0], f.rds[1]);
        return;
    }
    TEST_PASS();
}

static void test_pump_drain_bounds_chunks_behind_real_time(void) {
    TEST_BEGIN("pump bounds chunks when behind real time");
    pump_fake_t f = {.ring = 64 * 4096u, .chunk = 4096, .grow = 4096,
                     .total = 4096};
    lora_radio_pump_t p = {0}; /* producer keeps up every chunk */
    const lora_radio_pump_ops_t ops = fake_ops(&f);
    const int rc = lora_radio_pump_drain(&p, f.ring, f.chunk,
                                         LORA_RADIO_PUMP_MAX_CHUNKS, &ops);
    if (rc != 0 || f.calls != LORA_RADIO_PUMP_MAX_CHUNKS
        || p.rd_total != (uint64_t)LORA_RADIO_PUMP_MAX_CHUNKS * 4096u) {
        TEST_FAIL("rc=%d calls=%u rd_total=%llu", rc, f.calls,
                  (unsigned long long)p.rd_total);
        return;
    }
    TEST_PASS();
}

static void test_pump_drain_empty_and_error(void) {
    TEST_BEGIN("pump drains nothing when short and propagates errors");
    pump_fake_t f = {.ring = 16 * 4096u, .chunk = 4096,
                     .total = 4096u + 4095u};
    lora_radio_pump_t p = {.rd_total = 4096u};
    const lora_radio_pump_ops_t ops = fake_ops(&f);
    if (lora_radio_pump_drain(&p, f.ring, f.chunk, 4, &ops) != 0
        || f.calls != 0 || p.rd_total != 4096u) {
        TEST_FAIL("short ring: calls=%u rd_total=%llu", f.calls,
                  (unsigned long long)p.rd_total);
        return;
    }
    f.total = p.rd_total + 3u * 4096u;
    f.fail_at = 1;
    const int rc = lora_radio_pump_drain(&p, f.ring, f.chunk, 4, &ops);
    if (rc >= 0 || f.calls != 1 || p.rd_total != 4096u) {
        TEST_FAIL("error: rc=%d calls=%u rd_total=%llu", rc, f.calls,
                  (unsigned long long)p.rd_total);
        return;
    }
    pump_fake_t g = {.ring = 16 * 4096u, .chunk = 4096, .total = 4096u,
                     .fail_read = true};
    lora_radio_pump_t q = {0};
    const lora_radio_pump_ops_t gops = fake_ops(&g);
    const int rrc = lora_radio_pump_drain(&q, g.ring, g.chunk, 4, &gops);
    if (rrc >= 0 || g.reads != 1 || g.calls != 0 || q.rd_total != 0
        || q.overruns != 0) {
        TEST_FAIL("read error: rc=%d reads=%u calls=%u rd_total=%llu overruns=%llu",
                  rrc, g.reads, g.calls, (unsigned long long)q.rd_total,
                  (unsigned long long)q.overruns);
        return;
    }
    TEST_PASS();
}

static void test_pump_drain_detects_overrun_and_resyncs(void) {
    TEST_BEGIN("pump detects a ring overrun and resyncs to the writer");
    pump_fake_t f = {.ring = 16 * 4096u, .chunk = 4096,
                     .total = 17u * 4096u};
    lora_radio_pump_t p = {0};
    const lora_radio_pump_ops_t ops = fake_ops(&f);
    const int rc = lora_radio_pump_drain(&p, f.ring, f.chunk, 4, &ops);
    if (rc != 0 || f.calls != 0 || p.overruns != 1
        || p.rd_total != f.total
        || lora_radio_pump_backlog(&p, &ops) != 0) {
        TEST_FAIL("overrun: rc=%d calls=%u overruns=%llu rd_total=%llu",
                  rc, f.calls, (unsigned long long)p.overruns,
                  (unsigned long long)p.rd_total);
        return;
    }
    f.total += 4096u;
    if (lora_radio_pump_drain(&p, f.ring, f.chunk, 1, &ops) != 0
        || f.calls != 1 || p.overruns != 1
        || p.rd_total != 18u * 4096u || f.rds[0] != 1u * 4096u) {
        TEST_FAIL("resume: calls=%u overruns=%llu rd_total=%llu rd0=%u",
                  f.calls, (unsigned long long)p.overruns,
                  (unsigned long long)p.rd_total, f.rds[0]);
        return;
    }
    TEST_PASS();
}

static void test_pump_drain_detects_overrun_mid_drain(void) {
    TEST_BEGIN("pump detects an overrun that happens while it is draining");
    pump_fake_t f = {.ring = 16 * 4096u, .chunk = 4096,
                     .total = 5u * 4096u, .grow = 10u * 4096u};
    lora_radio_pump_t p = {.rd_total = 1u * 4096u};
    const lora_radio_pump_ops_t ops = fake_ops(&f);
    const int rc = lora_radio_pump_drain(&p, f.ring, f.chunk, 8, &ops);
    if (rc != 0 || f.calls != 2 || p.overruns != 1
        || p.rd_total != f.total) {
        TEST_FAIL("mid-drain: rc=%d calls=%u overruns=%llu rd_total=%llu",
                  rc, f.calls, (unsigned long long)p.overruns,
                  (unsigned long long)p.rd_total);
        return;
    }
    TEST_PASS();
}

/* The reader starts one chunk short of a full ring behind.  The producer
 * laps the chunk while it is being copied: the copy is torn, so the chunk
 * must be dropped and counted, never processed. */
static void test_pump_drain_drops_chunk_overwritten_during_read(void) {
    TEST_BEGIN("pump drops a chunk the producer overwrote while copying it");
    pump_fake_t f = {.ring = 16 * 4096u, .chunk = 4096,
                     .total = 15u * 4096u, .grow_read = 4097u};
    lora_radio_pump_t p = {0};
    const lora_radio_pump_ops_t ops = fake_ops(&f);
    const int rc = lora_radio_pump_drain(&p, f.ring, f.chunk, 4, &ops);
    if (rc != 0 || f.reads != 1 || f.calls != 0 || p.overruns != 1
        || p.rd_total != 16u * 4096u + 1u) {
        TEST_FAIL("rc=%d reads=%u calls=%u overruns=%llu rd_total=%llu", rc,
                  f.reads, f.calls, (unsigned long long)p.overruns,
                  (unsigned long long)p.rd_total);
        return;
    }
    TEST_PASS();
}

/* The read reaches exactly a full ring behind while copying.  The writer may
 * already be tearing the oldest slot, so the conservative full-ring rule
 * drops the chunk. */
static void test_pump_drain_drops_chunk_at_full_ring(void) {
    TEST_BEGIN("pump drops a chunk when the producer reaches a full ring");
    pump_fake_t f = {.ring = 16 * 4096u, .chunk = 4096,
                     .total = 15u * 4096u, .grow_read = 4096u};
    lora_radio_pump_t p = {0};
    const lora_radio_pump_ops_t ops = fake_ops(&f);
    const int rc = lora_radio_pump_drain(&p, f.ring, f.chunk, 4, &ops);
    if (rc != 0 || f.reads != 1 || f.calls != 0 || p.overruns != 1
        || p.rd_total != 16u * 4096u) {
        TEST_FAIL("rc=%d reads=%u calls=%u overruns=%llu rd_total=%llu", rc,
                  f.reads, f.calls, (unsigned long long)p.overruns,
                  (unsigned long long)p.rd_total);
        return;
    }
    TEST_PASS();
}

/* A producer that advances during a read but stays inside the ring loses
 * nothing: the chunk is processed and no overrun is counted. */
static void test_pump_drain_keeps_chunk_when_producer_stays_behind(void) {
    TEST_BEGIN("pump keeps a chunk when the producer stays a ring behind");
    pump_fake_t f = {.ring = 16 * 4096u, .chunk = 4096,
                     .total = 14u * 4096u, .grow_read = 4096u};
    lora_radio_pump_t p = {0};
    const lora_radio_pump_ops_t ops = fake_ops(&f);
    const int rc = lora_radio_pump_drain(&p, f.ring, f.chunk, 1, &ops);
    if (rc != 0 || f.calls != 1 || p.overruns != 0
        || p.rd_total != 4096u) {
        TEST_FAIL("rc=%d calls=%u overruns=%llu rd_total=%llu", rc, f.calls,
                  (unsigned long long)p.overruns,
                  (unsigned long long)p.rd_total);
        return;
    }
    TEST_PASS();
}

/* A scripted 64-bit counter.  Each register read first advances it by one
 * step, so a wrap can be placed between any two reads. */
typedef struct {
    uint64_t value;
    uint64_t step;
} counter_fake_t;

static uint32_t counter_lo(void *ctx) {
    counter_fake_t *c = ctx;
    c->value += c->step;
    return (uint32_t)c->value;
}

static uint32_t counter_hi(void *ctx) {
    counter_fake_t *c = ctx;
    c->value += c->step;
    return (uint32_t)(c->value >> 32);
}

static void test_split_counter_across_a_wrap(void) {
    TEST_BEGIN("split counter read stays consistent across a low-word wrap");
    bool ok = true;
    /* Start so the wrap falls before, between, or after each of the reads.
     * The result must lie within the values seen during the call. */
    for (uint64_t back = 0; back <= 6 && ok; back++) {
        counter_fake_t c = {.value = (5ull << 32) - back, .step = 1};
        const uint64_t first = c.value;
        const uint64_t got = lora_radio_read_split_counter(counter_lo,
                                                           counter_hi, &c);
        ok = got > first && got <= c.value;
        if (!ok)
            TEST_FAIL("start 2^32*5-%llu: got %llx, window (%llx, %llx]",
                      (unsigned long long)back, (unsigned long long)got,
                      (unsigned long long)first, (unsigned long long)c.value);
    }
    if (ok)
        TEST_PASS();
}

int main(void) {
    printf("test_radio_pump\n");
    test_pump_drain_stops_when_event_queued();
    test_pump_drain_bounds_chunks_behind_real_time();
    test_pump_drain_empty_and_error();
    test_pump_drain_detects_overrun_and_resyncs();
    test_pump_drain_detects_overrun_mid_drain();
    test_pump_drain_drops_chunk_overwritten_during_read();
    test_pump_drain_drops_chunk_at_full_ring();
    test_pump_drain_keeps_chunk_when_producer_stays_behind();
    test_split_counter_across_a_wrap();
    TEST_SUMMARY();
    return TEST_EXIT();
}
