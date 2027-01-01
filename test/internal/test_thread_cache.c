/* test_thread_cache.c -- the per-thread decode cache can be released.
 *
 * Internal-unit test: it asks the library whether the calling thread holds a
 * cached scratch set.  A decode fills the cache.  Releasing it must free the
 * cache, and a later decode must rebuild it and still decode. */

#include "acquire_internal.h"
#include "liblora/acquire.h"
#include "liblora/mod.h"
#include "test_util.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define RF_HZ 915000000u
#define FS_HZ 500000u

typedef struct {
    float *re, *im;
    size_t n;
    lora_params_t p;
    uint8_t payload[8];
} packet_t;

static int make_packet(packet_t *pk) {
    pk->p = lora_params(7, 125000, 1);
    for (size_t i = 0; i < sizeof pk->payload; i++)
        pk->payload[i] = (uint8_t)(0x30 + i);
    uint16_t syms[64];
    size_t n_sym = 0;
    if (lora_encode_symbols(pk->payload, sizeof pk->payload, &pk->p, syms, 64,
                            &n_sym) != 0)
        return -1;
    const size_t total = lora_modulate_sample_count(&pk->p, FS_HZ, n_sym);
    const size_t pad = 20 * 128 * (FS_HZ / 125000u);
    pk->n = total + 2 * pad;
    pk->re = calloc(pk->n, sizeof(float));
    pk->im = calloc(pk->n, sizeof(float));
    size_t n = 0;
    if (!pk->re || !pk->im)
        return -1;
    return lora_modulate(syms, n_sym, &pk->p, FS_HZ, pk->re + pad, pk->im + pad,
                         total, &n);
}

static bool decodes(const packet_t *pk) {
    lora_decode_result_t r;
    return lora_decode_iq(pk->re, pk->im, pk->n, &pk->p, FS_HZ, RF_HZ, &r, 1)
               == 1
           && r.crc_ok && r.payload_len == sizeof pk->payload
           && memcmp(r.payload, pk->payload, sizeof pk->payload) == 0;
}

typedef struct {
    const packet_t *pk;
    int rc;
} job_t;

/* Run on a fresh thread: the cache starts empty there. */
static void *release_job(void *arg) {
    job_t *job = arg;
    job->rc = 1;
    if (lora__thread_cache_held())
        return NULL;
    job->rc = 2;
    if (!decodes(job->pk) || !lora__thread_cache_held())
        return NULL;
    job->rc = 3;
    lora_thread_cache_release();
    if (lora__thread_cache_held())
        return NULL;
    job->rc = 4;
    lora_thread_cache_release(); /* a second release is a no-op */
    if (!decodes(job->pk) || !lora__thread_cache_held())
        return NULL;
    lora_thread_cache_release();
    job->rc = lora__thread_cache_held() ? 5 : 0;
    return NULL;
}

static void test_release(void) {
    TEST_BEGIN("thread cache release frees the cache and decode rebuilds it");
    packet_t pk = {0};
    if (make_packet(&pk) != 0) {
        free(pk.re);
        free(pk.im);
        TEST_FAIL("packet");
        return;
    }
    job_t job = {&pk, -1};
    pthread_t t;
    if (pthread_create(&t, NULL, release_job, &job) != 0) {
        TEST_FAIL("pthread_create");
    } else {
        pthread_join(t, NULL);
        if (job.rc == 0)
            TEST_PASS();
        else
            TEST_FAIL("failed at step %d", job.rc);
    }
    free(pk.re);
    free(pk.im);
}

int main(void) {
    printf("test_thread_cache\n");
    test_release();
    TEST_SUMMARY();
    return TEST_EXIT();
}
