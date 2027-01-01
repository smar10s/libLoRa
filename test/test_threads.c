/* test_threads.c -- independent decoder calls on separate threads.
 *
 * The acquire paths keep scratch and filter caches per calling thread. Two
 * threads decoding different configurations at once must not observe each
 * other's scratch. */

#include "liblora/acquire.h"
#include "liblora/fft.h"
#include "liblora/mod.h"
#include "test_util.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#define RF_HZ 915000000u
#define FS_HZ 1000000u
#define PAYLOAD_LEN 16
#define ITERATIONS 4

typedef struct {
    lora_params_t params;
    uint8_t payload[PAYLOAD_LEN];
    float *re;
    float *im;
    size_t n;
    atomic_int *go;
    int rc;
} thread_job_t;

static void *decode_job(void *arg) {
    thread_job_t *job = arg;
    while (!atomic_load(job->go))
        ;
    for (int i = 0; i < ITERATIONS; i++) {
        lora_decode_result_t r;
        const int rc = lora_decode_iq(job->re, job->im, job->n, &job->params,
                                      FS_HZ, RF_HZ, &r, 1);
        if (rc != 1) {
            job->rc = rc;
            lora_thread_cache_release();
            return NULL;
        }
        if (r.payload_len != PAYLOAD_LEN
            || memcmp(r.payload, job->payload, PAYLOAD_LEN) != 0
            || !r.crc_ok) {
            job->rc = -1;
            lora_thread_cache_release();
            return NULL;
        }
    }
    job->rc = 0;
    lora_thread_cache_release();
    return NULL;
}

static int prepare_job(thread_job_t *job, uint8_t sf, uint16_t seed) {
    job->params = lora_params(sf, 250000, 1);
    for (size_t i = 0; i < PAYLOAD_LEN; i++)
        job->payload[i] = (uint8_t)(seed + i);
    job->re = NULL;
    job->im = NULL;
    job->n = 0;
    job->go = NULL;
    job->rc = -1;

    uint16_t syms[LORA_SYMBOLS_MAX];
    size_t n_sym = 0;
    if (lora_encode_symbols(job->payload, PAYLOAD_LEN, &job->params, syms, LORA_SYMBOLS_MAX,
                            &n_sym) != 0)
        return -1;
    const size_t total = lora_modulate_sample_count(&job->params, FS_HZ, n_sym);
    const size_t pad = 20 * (size_t)(1u << sf) * (FS_HZ / 250000u);
    job->n = total + 2 * pad;
    job->re = calloc(job->n, sizeof(float));
    job->im = calloc(job->n, sizeof(float));
    if (!job->re || !job->im)
        return -1;
    size_t n = 0;
    return lora_modulate(syms, n_sym, &job->params, FS_HZ, job->re + pad,
                         job->im + pad, total, &n);
}

static void free_job(thread_job_t *job) {
    free(job->re);
    free(job->im);
}

static void test_concurrent_decode_iq(void) {
    TEST_BEGIN("independent decode_iq calls run concurrently");
    thread_job_t a = {0}, b = {0};
    atomic_int go = 0;
    if (prepare_job(&a, 7, 0x20) != 0 || prepare_job(&b, 8, 0x90) != 0) {
        free_job(&a);
        free_job(&b);
        TEST_FAIL("prepare failed");
        return;
    }
    a.go = &go;
    b.go = &go;
    pthread_t ta, tb;
    if (pthread_create(&ta, NULL, decode_job, &a) != 0
        || pthread_create(&tb, NULL, decode_job, &b) != 0) {
        free_job(&a);
        free_job(&b);
        TEST_FAIL("pthread_create failed");
        return;
    }
    atomic_store(&go, 1);
    pthread_join(ta, NULL);
    pthread_join(tb, NULL);
    free_job(&a);
    free_job(&b);
    if (a.rc != 0 || b.rc != 0)
        TEST_FAIL("thread rc a=%d b=%d", a.rc, b.rc);
    else
        TEST_PASS();
}

/* Plan creation and teardown from several threads at once.  A decode
 * thread builds its plans on first use and on every configuration change,
 * so this is what concurrent receivers do.  Each round checks that the
 * primary plan still transforms an impulse correctly while a second plan is
 * created and destroyed. */
enum { PLAN_THREADS = 4, PLAN_ROUNDS = 300 };

static void *plan_job(void *arg) {
    int *rc = arg;
    *rc = 0;
    for (int r = 0; r < PLAN_ROUNDS && *rc == 0; r++) {
        const size_t n = (size_t)1 << (5 + (r % 8));
        lora_fft_plan *a = lora_fft_plan_create(n);
        lora_fft_plan *b = lora_fft_plan_create(4 * n);
        float *xr = lora_fft_alloc(n), *xi = lora_fft_alloc(n);
        float *yr = lora_fft_alloc(n), *yi = lora_fft_alloc(n);
        if (!a || !b || !xr || !xi || !yr || !yi) {
            *rc = 1;
        } else {
            memset(xr, 0, n * sizeof(float));
            memset(xi, 0, n * sizeof(float));
            xr[0] = 1.0f;
            lora_fft_forward(a, xr, xi, yr, yi);
            for (size_t k = 0; k < n; k++)
                if (yr[k] < 0.999f || yr[k] > 1.001f || yi[k] < -1e-3f
                    || yi[k] > 1e-3f)
                    *rc = 2;
        }
        lora_fft_free(xr);
        lora_fft_free(xi);
        lora_fft_free(yr);
        lora_fft_free(yi);
        lora_fft_plan_destroy(a);
        lora_fft_plan_destroy(b);
    }
    return NULL;
}

static void test_concurrent_plans(void) {
    TEST_BEGIN("FFT plans are created and destroyed concurrently");
    pthread_t t[PLAN_THREADS];
    int rc[PLAN_THREADS];
    for (int i = 0; i < PLAN_THREADS; i++)
        rc[i] = -1;
    int started = 0;
    for (; started < PLAN_THREADS; started++)
        if (pthread_create(&t[started], NULL, plan_job, &rc[started]) != 0)
            break;
    for (int i = 0; i < started; i++)
        pthread_join(t[i], NULL);
    bool ok = started == PLAN_THREADS;
    for (int i = 0; i < started; i++)
        ok = ok && rc[i] == 0;
    if (ok)
        TEST_PASS();
    else
        TEST_FAIL("started %d, rc %d %d %d %d", started, rc[0], rc[1], rc[2],
                  rc[3]);
}

int main(void) {
    test_concurrent_decode_iq();
    test_concurrent_plans();
    TEST_SUMMARY();
    return TEST_EXIT();
}
