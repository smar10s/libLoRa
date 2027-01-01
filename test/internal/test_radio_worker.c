/* test_radio_worker.c -- decode-worker interleavings for the channel engine.
 *
 * Drives the shared worker and the Pluto channel engine on the host with an
 * injected decode and stage hooks.  The detector ring holds zeros; synthetic
 * detections exercise the margin wait, pending-queue overflow, and reset while
 * a copy is in flight without synthesizing whole frames. */

#include "liblora_radio/radio.h"
#include "radio_pluto_internal.h"
#include "radio_worker.h"
#include "test_util.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { FEED_CHUNK = PL_CHUNK * 20 };

static float g_zero[FEED_CHUNK];

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    bool block_copy;
    bool block_decode;
    bool copy_entered;
    bool decode_entered;
    bool copy_released;
    bool decode_released;
    unsigned copy_calls;
    unsigned decode_calls;
} hook_t;

typedef struct {
    pthread_mutex_t mu;
    int calls;
    size_t last_n;
    uint64_t last_rf;
} decode_rec_t;

static void hook_init(hook_t *h) {
    memset(h, 0, sizeof(*h));
    pthread_mutex_init(&h->mu, NULL);
    pthread_cond_init(&h->cv, NULL);
}

static void hook_destroy(hook_t *h) {
    pthread_cond_destroy(&h->cv);
    pthread_mutex_destroy(&h->mu);
}

static void hook_release_copy(hook_t *h) {
    pthread_mutex_lock(&h->mu);
    h->copy_released = true;
    pthread_cond_broadcast(&h->cv);
    pthread_mutex_unlock(&h->mu);
}

static void hook_release_decode(hook_t *h) {
    pthread_mutex_lock(&h->mu);
    h->decode_released = true;
    pthread_cond_broadcast(&h->cv);
    pthread_mutex_unlock(&h->mu);
}

static void hook_release_all(hook_t *h) {
    pthread_mutex_lock(&h->mu);
    h->block_copy = false;
    h->block_decode = false;
    h->copy_released = true;
    h->decode_released = true;
    pthread_cond_broadcast(&h->cv);
    pthread_mutex_unlock(&h->mu);
}

static void hook_fn(void *ctx, lora__worker_stage_t stage) {
    hook_t *h = ctx;
    pthread_mutex_lock(&h->mu);
    if (stage == LORA__WORKER_HOOK_COPY_START) {
        h->copy_calls++;
        h->copy_entered = true;
        pthread_cond_broadcast(&h->cv);
        while (h->block_copy && !h->copy_released)
            pthread_cond_wait(&h->cv, &h->mu);
    } else {
        h->decode_calls++;
        h->decode_entered = true;
        pthread_cond_broadcast(&h->cv);
        while (h->block_decode && !h->decode_released)
            pthread_cond_wait(&h->cv, &h->mu);
    }
    pthread_mutex_unlock(&h->mu);
}

static bool hook_wait_flag(hook_t *h, bool decode, int timeout_ms) {
    struct timespec start;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (;;) {
        pthread_mutex_lock(&h->mu);
        const bool got = decode ? h->decode_entered : h->copy_entered;
        pthread_mutex_unlock(&h->mu);
        if (got)
            return true;
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        const long elapsed = (now.tv_sec - start.tv_sec) * 1000L
            + (now.tv_nsec - start.tv_nsec) / 1000000L;
        if (elapsed >= timeout_ms)
            return false;
        usleep(1000);
    }
}

static void decode_rec_init(decode_rec_t *r) {
    memset(r, 0, sizeof(*r));
    pthread_mutex_init(&r->mu, NULL);
}

static void decode_rec_destroy(decode_rec_t *r) {
    pthread_mutex_destroy(&r->mu);
}

static int fake_decode(const float *re, const float *im, size_t n,
                       const lora_detection_t *det, const lora_params_t *phy,
                       uint32_t fs_dec, uint64_t rf_hz,
                       lora_decode_result_t *out, void *ctx) {
    decode_rec_t *r = ctx;
    (void)re;
    (void)im;
    (void)phy;
    (void)fs_dec;
    pthread_mutex_lock(&r->mu);
    r->calls++;
    r->last_n = n;
    r->last_rf = rf_hz;
    pthread_mutex_unlock(&r->mu);
    memset(out, 0, sizeof(*out));
    out->payload[0] = (uint8_t)det->coarse;
    out->payload_len = 1;
    out->end = 12;
    out->cr = 1;
    out->has_crc = true;
    out->crc_ok = true;
    out->sync_word = LORA_SYNC_WORD;
    return LORA_OK;
}

typedef struct {
    lora_radio_device_t dev;
    pl_device_t dstate;
    lora_radio_rx_t rx;
    pl_channel_t ch;
} fixture_t;

static int fixture_init(fixture_t *fx, const lora__worker_ops_t *ops) {
    memset(fx, 0, sizeof(*fx));
    lora_radio_channel_config_t cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.phy = lora_params(5, 125000, 1);
    cfg.stream_rate_hz = 125000;
    const int rc = lora__pl_channel_init(&fx->ch, &cfg, 915000000ull,
                                         2500000u);
    if (rc != LORA_RADIO_OK)
        return rc;
    if (ops)
        fx->ch.worker.ops = *ops;
    fx->rx.device = &fx->dev;
    fx->rx.state = &fx->ch;
    fx->dev.state = &fx->dstate;
    return LORA_RADIO_OK;
}

static void fixture_release(fixture_t *fx) {
    lora__pl_channel_release(&fx->ch);
    free(fx->dstate.rxq.v);
}

static int feed(fixture_t *fx, size_t samples) {
    while (samples > 0) {
        const size_t n = samples > FEED_CHUNK ? FEED_CHUNK : samples;
        const int rc = lora__pl_process_chunk(&fx->dev, &fx->rx, &fx->ch,
                                              g_zero, g_zero, n);
        if (rc != LORA_RADIO_OK)
            return rc;
        samples -= n;
    }
    return LORA_RADIO_OK;
}

static lora_detection_t make_det(uint64_t wstart, size_t len,
                                 uint64_t coarse) {
    lora_detection_t d;
    memset(&d, 0, sizeof d);
    d.window_start = wstart;
    d.window_end = wstart + len;
    d.coarse = coarse;
    d.band_limited = true;
    return d;
}

static lora__time_base_t make_tb(const fixture_t *fx, uint64_t origin) {
    lora__time_base_t tb;
    tb.t_origin_ns = origin;
    tb.fs_ch = fx->ch.fs_ch;
    tb.fs_dec = fx->ch.fs_dec;
    tb.det_decim = fx->ch.det_decim;
    return tb;
}

static void worker_copy_state(fixture_t *fx, bool *copying, bool *decoding,
                              size_t *pend) {
    lora__worker_t *w = &fx->ch.worker;
    pthread_mutex_lock(&w->mu);
    *copying = w->copy_active;
    *decoding = w->decode_active;
    *pend = w->pend_count;
    pthread_mutex_unlock(&w->mu);
}

static bool worker_collect_wait(fixture_t *fx, lora__worker_result_t *out,
                                int timeout_ms) {
    struct timespec start;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (;;) {
        if (lora__worker_collect(&fx->ch.worker, out) == 1)
            return true;
        lora__worker_kick(&fx->ch.worker);
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        const long elapsed = (now.tv_sec - start.tv_sec) * 1000L
            + (now.tv_nsec - start.tv_nsec) / 1000000L;
        if (elapsed >= timeout_ms)
            return false;
        usleep(200);
    }
}

typedef struct {
    fixture_t *fx;
    atomic_int in_call;
    atomic_int done;
    atomic_int stop;
    atomic_int rc;
} pusher_t;

static void *pusher_main(void *arg) {
    pusher_t *p = arg;
    while (!atomic_load(&p->stop)) {
        atomic_store(&p->in_call, 1);
        const int rc = lora__pl_process_chunk(&p->fx->dev, &p->fx->rx,
                                              &p->fx->ch, g_zero, g_zero,
                                              FEED_CHUNK);
        atomic_store(&p->in_call, 0);
        if (rc != LORA_RADIO_OK) {
            atomic_store(&p->rc, rc);
            break;
        }
        atomic_fetch_add(&p->done, 1);
    }
    return NULL;
}

static void test_worker_waits_for_ring_margin(void) {
    TEST_BEGIN("channel engine waits on ring margin while the worker copies");
    hook_t hook;
    hook_init(&hook);
    hook.block_copy = true;
    decode_rec_t rec;
    decode_rec_init(&rec);
    const lora__worker_ops_t ops = {fake_decode, &rec, hook_fn, &hook};
    fixture_t fx;
    bool ok = fixture_init(&fx, &ops) == LORA_RADIO_OK;
    if (ok)
        ok = feed(&fx, FEED_CHUNK) == LORA_RADIO_OK;
    if (ok)
        ok = lora__worker_start(&fx.ch.worker, false, -1) == LORA_RADIO_OK;
    if (ok) {
        const lora_detection_t det = make_det(0, 64, 8);
        const lora__time_base_t tb = make_tb(&fx, 111);
        ok = lora__worker_enqueue(&fx.ch.worker, &det, &tb) == LORA_RADIO_OK;
    }
    if (ok && !hook_wait_flag(&hook, false, 2000)) {
        TEST_FAIL("worker did not reach the copy hook");
        ok = false;
    }
    if (ok) {
        bool copying = false, decoding = false;
        size_t pend = 0;
        worker_copy_state(&fx, &copying, &decoding, &pend);
        if (!copying || !decoding) {
            TEST_FAIL("copy_active=%d decode_active=%d", copying, decoding);
            ok = false;
        }
        if (ok && lora__worker_queued(&fx.ch.worker) != 1) {
            TEST_FAIL("queued=%zu (want 1)",
                      lora__worker_queued(&fx.ch.worker));
            ok = false;
        }
    }

    pusher_t p;
    memset(&p, 0, sizeof p);
    p.fx = &fx;
    atomic_init(&p.in_call, 0);
    atomic_init(&p.done, 0);
    atomic_init(&p.stop, 0);
    atomic_init(&p.rc, 0);
    pthread_t pt;
    bool pusher_started = false;
    if (ok) {
        pusher_started = pthread_create(&pt, NULL, pusher_main, &p) == 0;
        if (!pusher_started) {
            TEST_FAIL("pusher thread");
            ok = false;
        }
    }
    if (ok) {
        struct timespec start;
        clock_gettime(CLOCK_MONOTONIC, &start);
        int stable = 0;
        int last_done = -1;
        bool blocked = false;
        while (!blocked) {
            const int done = atomic_load(&p.done);
            const bool in_call = atomic_load(&p.in_call) == 1;
            if (in_call && done == last_done)
                stable++;
            else {
                stable = 0;
                last_done = done;
            }
            if (stable >= 20) {
                blocked = true;
                break;
            }
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            const long elapsed = (now.tv_sec - start.tv_sec) * 1000L
                + (now.tv_nsec - start.tv_nsec) / 1000000L;
            if (elapsed >= 5000) {
                TEST_FAIL("pusher never blocked (done=%d margin wait missed)",
                          done);
                ok = false;
                break;
            }
            usleep(5000);
        }
        if (ok && atomic_load(&p.done) < 1) {
            TEST_FAIL("pusher never pushed before blocking");
            ok = false;
        }
        if (ok) {
            bool copying = false, decoding = false;
            size_t pend = 0;
            worker_copy_state(&fx, &copying, &decoding, &pend);
            if (!copying || !decoding) {
                TEST_FAIL("worker left copy while margin wait was pending");
                ok = false;
            }
        }
    }
    hook_release_copy(&hook);
    if (pusher_started) {
        atomic_store(&p.stop, 1);
        pthread_join(pt, NULL);
        if (ok && atomic_load(&p.rc) != 0) {
            TEST_FAIL("pusher rc=%d", atomic_load(&p.rc));
            ok = false;
        }
    }
    if (ok) {
        lora__worker_result_t wr;
        if (!worker_collect_wait(&fx, &wr, 2000)) {
            TEST_FAIL("no result after copy release");
            ok = false;
        } else if (wr.rc != 0 || wr.res.payload_len != 1
                   || wr.res.payload[0] != 8
                   || wr.det.window_start != 0
                   || wr.tb.t_origin_ns != 111) {
            TEST_FAIL("result rc=%d len=%zu marker=%u start=%llu tb=%llu",
                      wr.rc, wr.res.payload_len,
                      (unsigned)wr.res.payload[0],
                      (unsigned long long)wr.det.window_start,
                      (unsigned long long)wr.tb.t_origin_ns);
            ok = false;
        } else {
            pthread_mutex_lock(&rec.mu);
            const int calls = rec.calls;
            const size_t last_n = rec.last_n;
            pthread_mutex_unlock(&rec.mu);
            if (calls != 1 || last_n != 64) {
                TEST_FAIL("decode calls=%d n=%zu", calls, last_n);
                ok = false;
            }
        }
        if (ok && lora__worker_queued(&fx.ch.worker) != 0) {
            TEST_FAIL("queued=%zu after collect (want 0)",
                      lora__worker_queued(&fx.ch.worker));
            ok = false;
        }
    }
    hook_release_all(&hook);
    fixture_release(&fx);
    decode_rec_destroy(&rec);
    hook_destroy(&hook);
    if (ok)
        TEST_PASS();
}

static void test_worker_drops_oldest_on_overflow(void) {
    TEST_BEGIN("pending queue overflow drops the oldest detections");
    hook_t hook;
    hook_init(&hook);
    hook.block_decode = true;
    decode_rec_t rec;
    decode_rec_init(&rec);
    const lora__worker_ops_t ops = {fake_decode, &rec, hook_fn, &hook};
    fixture_t fx;
    bool ok = fixture_init(&fx, &ops) == LORA_RADIO_OK;
    if (ok)
        ok = feed(&fx, FEED_CHUNK) == LORA_RADIO_OK;
    if (ok)
        ok = lora__worker_start(&fx.ch.worker, false, -1) == LORA_RADIO_OK;
    if (ok) {
        const lora_detection_t det = make_det(0, 64, 8);
        const lora__time_base_t tb = make_tb(&fx, 1000);
        ok = lora__worker_enqueue(&fx.ch.worker, &det, &tb) == LORA_RADIO_OK;
    }
    if (ok && !hook_wait_flag(&hook, true, 2000)) {
        TEST_FAIL("worker did not reach the decode hook");
        ok = false;
    }
    if (ok) {
        for (int id = 1; id <= 10; id++) {
            const lora_detection_t det = make_det(0, 64, (uint64_t)(8 + id));
            const lora__time_base_t tb = make_tb(&fx, (uint64_t)(1000 + id));
            if (lora__worker_enqueue(&fx.ch.worker, &det, &tb)
                != LORA_RADIO_OK) {
                ok = false;
                break;
            }
        }
    }
    if (ok && lora__worker_dropped(&fx.ch.worker) != 2) {
        TEST_FAIL("dropped=%llu (want 2)",
                  (unsigned long long)lora__worker_dropped(&fx.ch.worker));
        ok = false;
    }
    if (ok && lora__worker_queued(&fx.ch.worker) != 9) {
        TEST_FAIL("queued=%zu (want 9)",
                  lora__worker_queued(&fx.ch.worker));
        ok = false;
    }
    if (ok)
        hook_release_decode(&hook);
    if (ok) {
        const uint8_t markers[9] = {8, 11, 12, 13, 14, 15, 16, 17, 18};
        const uint64_t origins[9] = {1000, 1003, 1004, 1005, 1006,
                                     1007, 1008, 1009, 1010};
        struct timespec start;
        clock_gettime(CLOCK_MONOTONIC, &start);
        int count = 0;
        while (ok && count < 9) {
            lora__worker_result_t wr;
            while (lora__worker_collect(&fx.ch.worker, &wr) == 1) {
                if (count >= 9) {
                    TEST_FAIL("extra result");
                    ok = false;
                    break;
                }
                if (wr.rc != 0 || wr.res.payload_len != 1
                    || wr.res.payload[0] != markers[count]
                    || wr.tb.t_origin_ns != origins[count]) {
                    TEST_FAIL("result %d rc=%d marker=%u len=%zu tb=%llu",
                              count, wr.rc, (unsigned)wr.res.payload[0],
                              wr.res.payload_len,
                              (unsigned long long)wr.tb.t_origin_ns);
                    ok = false;
                    break;
                }
                count++;
                lora__worker_kick(&fx.ch.worker);
            }
            if (!ok || count >= 9)
                break;
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            const long elapsed = (now.tv_sec - start.tv_sec) * 1000L
                + (now.tv_nsec - start.tv_nsec) / 1000000L;
            if (elapsed >= 2000) {
                TEST_FAIL("timed out after %d results", count);
                ok = false;
                break;
            }
            usleep(200);
        }
        if (ok && count != 9) {
            TEST_FAIL("results=%d (want 9)", count);
            ok = false;
        }
        if (ok && !lora__worker_idle(&fx.ch.worker)) {
            TEST_FAIL("worker not idle after drain");
            ok = false;
        }
        if (ok && lora__worker_queued(&fx.ch.worker) != 0) {
            TEST_FAIL("queued=%zu after drain (want 0)",
                      lora__worker_queued(&fx.ch.worker));
            ok = false;
        }
    }
    hook_release_all(&hook);
    fixture_release(&fx);
    decode_rec_destroy(&rec);
    hook_destroy(&hook);
    if (ok)
        TEST_PASS();
}

typedef struct {
    fixture_t *fx;
    atomic_int done;
    int rc;
} resetter_t;

static void *reset_main(void *arg) {
    resetter_t *r = arg;
    r->rc = lora__pl_channel_reset_dsp(&r->fx->ch);
    atomic_store(&r->done, 1);
    return NULL;
}

static void test_channel_reset_waits_for_copy_and_decode(void) {
    TEST_BEGIN("channel reset waits for copy and decode, then drops pending");
    hook_t hook;
    hook_init(&hook);
    hook.block_copy = true;
    hook.block_decode = true;
    decode_rec_t rec;
    decode_rec_init(&rec);
    const lora__worker_ops_t ops = {fake_decode, &rec, hook_fn, &hook};
    fixture_t fx;
    bool ok = fixture_init(&fx, &ops) == LORA_RADIO_OK;
    if (ok)
        ok = feed(&fx, FEED_CHUNK) == LORA_RADIO_OK;
    if (ok)
        ok = lora__worker_start(&fx.ch.worker, false, -1) == LORA_RADIO_OK;
    if (ok) {
        const lora_detection_t det = make_det(0, 64, 8);
        const lora__time_base_t tb = make_tb(&fx, 500);
        ok = lora__worker_enqueue(&fx.ch.worker, &det, &tb) == LORA_RADIO_OK;
    }
    if (ok && !hook_wait_flag(&hook, false, 2000)) {
        TEST_FAIL("worker did not reach the copy hook");
        ok = false;
    }
    if (ok) {
        const lora_detection_t det = make_det(0, 64, 9);
        const lora__time_base_t tb = make_tb(&fx, 501);
        if (lora__worker_enqueue(&fx.ch.worker, &det, &tb) != LORA_RADIO_OK) {
            TEST_FAIL("enqueue pending detection");
            ok = false;
        }
    }
    if (ok) {
        bool copying = false, decoding = false;
        size_t pend = 0;
        worker_copy_state(&fx, &copying, &decoding, &pend);
        if (!copying || pend != 1) {
            TEST_FAIL("copy_active=%d pending=%zu", copying, pend);
            ok = false;
        }
    }

    resetter_t r;
    memset(&r, 0, sizeof r);
    r.fx = &fx;
    atomic_init(&r.done, 0);
    pthread_t rt;
    bool reset_started = false;
    if (ok) {
        reset_started = pthread_create(&rt, NULL, reset_main, &r) == 0;
        if (!reset_started) {
            TEST_FAIL("reset thread");
            ok = false;
        }
    }
    if (ok) {
        usleep(20000);
        if (atomic_load(&r.done)) {
            TEST_FAIL("reset returned while the worker was copying");
            ok = false;
        }
    }
    hook_release_copy(&hook);
    if (ok && !hook_wait_flag(&hook, true, 2000)) {
        TEST_FAIL("worker did not reach the decode hook");
        ok = false;
    }
    if (ok) {
        usleep(20000);
        if (atomic_load(&r.done)) {
            TEST_FAIL("reset returned while the worker was decoding");
            ok = false;
        }
        bool copying = false, decoding = false;
        size_t pend = 0;
        worker_copy_state(&fx, &copying, &decoding, &pend);
        if (!decoding || pend != 1) {
            TEST_FAIL("decode_active=%d pending=%zu", decoding, pend);
            ok = false;
        }
    }
    hook_release_decode(&hook);
    if (reset_started) {
        pthread_join(rt, NULL);
        if (ok && r.rc != LORA_RADIO_OK) {
            TEST_FAIL("reset rc=%d", r.rc);
            ok = false;
        }
    }
    if (ok) {
        if (lora__worker_dropped(&fx.ch.worker) != 1) {
            TEST_FAIL("dropped=%llu (want 1)",
                      (unsigned long long)lora__worker_dropped(&fx.ch.worker));
            ok = false;
        }
        lora__worker_result_t wr;
        if (lora__worker_collect(&fx.ch.worker, &wr) != 1) {
            TEST_FAIL("result was lost across reset");
            ok = false;
        } else if (wr.rc != 0 || wr.res.payload[0] != 8
                   || wr.tb.t_origin_ns != 500) {
            TEST_FAIL("result rc=%d marker=%u tb=%llu", wr.rc,
                      (unsigned)wr.res.payload[0],
                      (unsigned long long)wr.tb.t_origin_ns);
            ok = false;
        } else if (!lora__worker_idle(&fx.ch.worker)) {
            TEST_FAIL("worker not idle after collecting");
            ok = false;
        }
    }
    hook_release_all(&hook);
    fixture_release(&fx);
    decode_rec_destroy(&rec);
    hook_destroy(&hook);
    if (ok)
        TEST_PASS();
}

typedef struct {
    fixture_t *fx;
    atomic_int started;
    atomic_int done;
} stopper_t;

static void *stop_main(void *arg) {
    stopper_t *s = arg;
    atomic_store(&s->started, 1);
    lora__worker_stop(&s->fx->ch.worker);
    atomic_store(&s->done, 1);
    return NULL;
}

static void test_worker_stop_waits_for_in_flight_decode(void) {
    TEST_BEGIN("worker stop waits for an in-flight decode");
    hook_t hook;
    hook_init(&hook);
    hook.block_decode = true;
    decode_rec_t rec;
    decode_rec_init(&rec);
    const lora__worker_ops_t ops = {fake_decode, &rec, hook_fn, &hook};
    fixture_t fx;
    bool ok = fixture_init(&fx, &ops) == LORA_RADIO_OK;
    if (ok)
        ok = feed(&fx, FEED_CHUNK) == LORA_RADIO_OK;
    if (ok)
        ok = lora__worker_start(&fx.ch.worker, false, -1) == LORA_RADIO_OK;
    if (ok) {
        const lora_detection_t det = make_det(0, 64, 8);
        const lora__time_base_t tb = make_tb(&fx, 700);
        ok = lora__worker_enqueue(&fx.ch.worker, &det, &tb) == LORA_RADIO_OK;
    }
    if (ok && !hook_wait_flag(&hook, true, 2000)) {
        TEST_FAIL("worker did not reach the decode hook");
        ok = false;
    }
    stopper_t s;
    memset(&s, 0, sizeof s);
    s.fx = &fx;
    atomic_init(&s.started, 0);
    atomic_init(&s.done, 0);
    pthread_t st;
    bool stop_started = false;
    if (ok) {
        stop_started = pthread_create(&st, NULL, stop_main, &s) == 0;
        if (!stop_started) {
            TEST_FAIL("stop thread");
            ok = false;
        }
    }
    if (ok) {
        while (!atomic_load(&s.started))
            usleep(1000);
        usleep(20000);
        if (atomic_load(&s.done)) {
            TEST_FAIL("stop returned while the worker was decoding");
            ok = false;
        }
    }
    hook_release_decode(&hook);
    if (stop_started) {
        pthread_join(st, NULL);
        if (ok && !atomic_load(&s.done)) {
            TEST_FAIL("stop did not finish");
            ok = false;
        }
    }
    if (ok && (fx.ch.worker.started || lora__worker_queued(&fx.ch.worker) != 0
               || lora__worker_dropped(&fx.ch.worker) != 0)) {
        TEST_FAIL("worker state after stop: started=%d queued=%zu dropped=%llu",
                  fx.ch.worker.started,
                  lora__worker_queued(&fx.ch.worker),
                  (unsigned long long)lora__worker_dropped(&fx.ch.worker));
        ok = false;
    }
    hook_release_all(&hook);
    fixture_release(&fx);
    decode_rec_destroy(&rec);
    hook_destroy(&hook);
    if (ok)
        TEST_PASS();
}

int main(void) {
    printf("test_radio_worker\n");
    test_worker_waits_for_ring_margin();
    test_worker_drops_oldest_on_overflow();
    test_channel_reset_waits_for_copy_and_decode();
    test_worker_stop_waits_for_in_flight_decode();
    TEST_SUMMARY();
    return TEST_EXIT();
}
