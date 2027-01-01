/* radio_worker.c -- shared asynchronous decode worker for the radio
 * backends: one in-flight window copy and decode, a small pending queue, and
 * the ring-margin and reset coordination the detector ring needs. */

#define _GNU_SOURCE /* sched_setaffinity and cpu_set_t on glibc */

#include "radio_worker.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __linux__
#include <sched.h>
#endif

void lora__worker_init(lora__worker_t *w, lora__worker_prepare_fn prepare,
                       void *prepare_ctx) {
    memset(w, 0, sizeof(*w));
    w->prepare = prepare;
    w->prepare_ctx = prepare_ctx;
}

int lora__worker_resize(lora__worker_t *w, size_t cap) {
    if (cap <= w->win_cap)
        return LORA_RADIO_OK;
    /* Drop the old window before allocating its replacement: at SF12 it is
     * tens of MB and the Pluto cannot hold two at once. */
    free(w->win_re);
    free(w->win_im);
    w->win_re = NULL;
    w->win_im = NULL;
    w->win_cap = 0;
    float *re = malloc(cap * sizeof(float));
    float *im = malloc(cap * sizeof(float));
    if (!re || !im) {
        free(re);
        free(im);
        return LORA_RADIO_ERR_NOMEM;
    }
    w->win_re = re;
    w->win_im = im;
    w->win_cap = cap;
    return LORA_RADIO_OK;
}

void lora__worker_release(lora__worker_t *w) {
    if (!w)
        return;
    if (w->started)
        lora__worker_stop(w);
    free(w->win_re);
    free(w->win_im);
    memset(w, 0, sizeof(*w));
}

int lora__worker_decode(const lora__worker_ops_t *ops, const float *re,
                        const float *im, size_t n_samples,
                        const lora_detection_t *det, const lora_params_t *phy,
                        uint32_t fs_dec, uint64_t rf_hz,
                        lora_decode_result_t *out) {
    if (ops && ops->decode)
        return ops->decode(re, im, n_samples, det, phy, fs_dec, rf_hz, out,
                           ops->decode_ctx);
    return lora_decode_window(re, im, n_samples, det, phy, fs_dec, rf_hz,
                              out);
}

static void *worker_main(void *arg) {
    lora__worker_t *w = arg;
#ifdef __linux__
    if (w->decode_cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET((unsigned)w->decode_cpu, &set);
        (void)sched_setaffinity(0, sizeof set, &set);
    }
#endif
    pthread_mutex_lock(&w->mu);
    for (;;) {
        while (!w->stop && !w->job_ready)
            pthread_cond_wait(&w->cv, &w->mu);
        if (w->stop)
            break;
        w->job_ready = false;
        const lora__worker_job_t job = w->job;
        pthread_mutex_unlock(&w->mu);

        if (w->ops.hook)
            w->ops.hook(w->ops.hook_ctx, LORA__WORKER_HOOK_COPY_START);
        size_t off = 0;
        for (size_t s = 0; s < job.view.n_segments; s++) {
            const size_t n = job.view.seg[s].n;
            memcpy(w->win_re + off, job.view.seg[s].re, n * sizeof(float));
            memcpy(w->win_im + off, job.view.seg[s].im, n * sizeof(float));
            off += n;
        }
        pthread_mutex_lock(&w->mu);
        w->copy_active = false;
        pthread_cond_broadcast(&w->state_cv);
        pthread_mutex_unlock(&w->mu);

        if (w->ops.hook)
            w->ops.hook(w->ops.hook_ctx, LORA__WORKER_HOOK_DECODE_START);
        lora_decode_result_t res;
        memset(&res, 0, sizeof res);
        const int rc = lora__worker_decode(&w->ops, w->win_re, w->win_im,
                                           job.nw, &job.det, &job.phy,
                                           job.fs_dec, job.rf_hz, &res);
        pthread_mutex_lock(&w->mu);
        w->result = res;
        w->result_rc = rc;
        w->result_ready = true;
        w->decode_active = false;
        pthread_cond_broadcast(&w->state_cv);
    }
    pthread_mutex_unlock(&w->mu);
    /* The worker restarts on every reconfigure; free its decode cache. */
    lora_thread_cache_release();
    return NULL;
}

int lora__worker_start(lora__worker_t *w, bool pin_cpu, int decode_cpu) {
    if (w->started)
        return LORA_RADIO_ERR_STATE;
    w->decode_cpu = (pin_cpu && decode_cpu >= 0) ? decode_cpu : -1;
    if (pthread_mutex_init(&w->mu, NULL) != 0)
        return LORA_RADIO_ERR_STATE;
    if (pthread_cond_init(&w->cv, NULL) != 0) {
        pthread_mutex_destroy(&w->mu);
        return LORA_RADIO_ERR_STATE;
    }
    if (pthread_cond_init(&w->state_cv, NULL) != 0) {
        pthread_cond_destroy(&w->cv);
        pthread_mutex_destroy(&w->mu);
        return LORA_RADIO_ERR_STATE;
    }
    w->stop = false;
    w->job_ready = false;
    w->busy = false;
    w->result_ready = false;
    w->copy_active = false;
    w->decode_active = false;
    w->pend_head = 0;
    w->pend_count = 0;
    if (pthread_create(&w->thr, NULL, worker_main, w) != 0) {
        pthread_cond_destroy(&w->state_cv);
        pthread_cond_destroy(&w->cv);
        pthread_mutex_destroy(&w->mu);
        return LORA_RADIO_ERR_STATE;
    }
    w->started = true;
    return LORA_RADIO_OK;
}

void lora__worker_stop(lora__worker_t *w) {
    if (!w->started)
        return;
    pthread_mutex_lock(&w->mu);
    w->stop = true;
    pthread_cond_signal(&w->cv);
    pthread_mutex_unlock(&w->mu);
    pthread_join(w->thr, NULL);
    pthread_cond_destroy(&w->state_cv);
    pthread_cond_destroy(&w->cv);
    pthread_mutex_destroy(&w->mu);
    w->started = false;
    w->busy = false;
    w->job_ready = false;
    w->result_ready = false;
    w->copy_active = false;
    w->decode_active = false;
    w->pend_head = 0;
    w->pend_count = 0;
}

int lora__worker_kick(lora__worker_t *w) {
    if (!w->started)
        return LORA_RADIO_OK;
    while (!w->busy && w->pend_count > 0) {
        const lora_detection_t det = w->pending_det[w->pend_head];
        const lora__time_base_t tb = w->pending_tb[w->pend_head];
        w->pend_head = (w->pend_head + 1) % LORA__WORKER_PENDING_MAX;
        w->pend_count--;
        if (w->pend_count == 0)
            w->pend_head = 0;
        if (det.coarse < det.window_start) {
            w->dropped++;
            continue;
        }
        lora__worker_job_t job;
        memset(&job, 0, sizeof job);
        if (!w->prepare || w->prepare(w->prepare_ctx, &det, &job) != 0) {
            w->dropped++;
            continue;
        }
        size_t nw = 0;
        for (size_t s = 0; s < job.view.n_segments; s++)
            nw += job.view.seg[s].n;
        if (nw == 0) {
            w->dropped++;
            continue;
        }
        job.det = det;
        job.det.window_start = 0;
        job.det.window_end = nw;
        job.det.coarse = det.coarse - det.window_start;
        job.meta = det;
        job.tb = tb;
        job.nw = nw;
        pthread_mutex_lock(&w->mu);
        w->job = job;
        w->result_ready = false;
        w->copy_active = true;
        w->decode_active = true;
        w->busy = true;
        w->job_ready = true;
        pthread_cond_signal(&w->cv);
        pthread_mutex_unlock(&w->mu);
        return LORA_RADIO_OK;
    }
    return LORA_RADIO_OK;
}

int lora__worker_enqueue(lora__worker_t *w, const lora_detection_t *det,
                         const lora__time_base_t *tb) {
    if (w->pend_count == LORA__WORKER_PENDING_MAX) {
        w->pend_head = (w->pend_head + 1) % LORA__WORKER_PENDING_MAX;
        w->pend_count--;
        w->dropped++;
    }
    const size_t idx = (w->pend_head + w->pend_count)
                       % LORA__WORKER_PENDING_MAX;
    w->pending_det[idx] = *det;
    w->pending_tb[idx] = *tb;
    w->pend_count++;
    return lora__worker_kick(w);
}

int lora__worker_collect(lora__worker_t *w, lora__worker_result_t *out) {
    if (!w->started)
        return 0;
    pthread_mutex_lock(&w->mu);
    if (!w->result_ready) {
        pthread_mutex_unlock(&w->mu);
        return 0;
    }
    out->rc = w->result_rc;
    out->res = w->result;
    out->det = w->job.meta;
    out->tb = w->job.tb;
    w->result_ready = false;
    w->busy = false;
    pthread_mutex_unlock(&w->mu);
    return 1;
}

bool lora__worker_idle(lora__worker_t *w) {
    if (!w->started)
        return w->pend_count == 0;
    pthread_mutex_lock(&w->mu);
    const bool idle = !w->busy && w->pend_count == 0;
    pthread_mutex_unlock(&w->mu);
    return idle;
}

void lora__worker_quiesce(lora__worker_t *w) {
    if (w->started) {
        pthread_mutex_lock(&w->mu);
        while (w->copy_active || w->decode_active)
            pthread_cond_wait(&w->state_cv, &w->mu);
        pthread_mutex_unlock(&w->mu);
    }
    if (w->pend_count > 0) {
        w->dropped += w->pend_count;
        w->pend_head = 0;
        w->pend_count = 0;
    }
}

void lora__worker_wait_margin(lora__worker_t *w,
                              const lora_stream_detect_t *sd, size_t n_ch) {
    if (!w->started)
        return;
    pthread_mutex_lock(&w->mu);
    while (w->copy_active
           && lora_stream_detect_view_margin(sd, &w->job.meta) <= n_ch)
        pthread_cond_wait(&w->state_cv, &w->mu);
    pthread_mutex_unlock(&w->mu);
}

uint64_t lora__worker_dropped(const lora__worker_t *w) {
    return w->dropped;
}

size_t lora__worker_queued(const lora__worker_t *w) {
    if (!w->started)
        return w->pend_count;
    lora__worker_t *mw = (lora__worker_t *)w;
    pthread_mutex_lock(&mw->mu);
    const size_t n = w->pend_count + (w->busy ? 1u : 0u);
    pthread_mutex_unlock(&mw->mu);
    return n;
}
