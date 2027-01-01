#ifndef LIBLORA_RADIO_WORKER_H
#define LIBLORA_RADIO_WORKER_H

/* Shared asynchronous decode worker for liblora_radio backends.
 *
 * One decode runs at a time on a worker thread.  Detections wait as small
 * records because their samples stay in the owning detector ring.  The owner
 * thread resolves each detection into a window view when the worker is free.
 * While the worker copies a window the ring must not overwrite it; the owner
 * calls lora__worker_wait_margin before pushing more samples and
 * lora__worker_quiesce before replacing the detector. */

#include "liblora/acquire.h"
#include "liblora/common.h"
#include "liblora/demod.h"
#include "liblora_radio/radio.h"

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { LORA__WORKER_PENDING_MAX = 8 };

/* Timing inputs captured when a detection is queued.  A result keeps the time
 * base it was received under, even if the backend restarts RX before it
 * lands. */
typedef struct {
    uint64_t t_origin_ns;
    uint32_t fs_ch;
    uint32_t fs_dec;
    uint32_t det_decim;
} lora__time_base_t;

/* Test seam stages.  The hook runs on the worker thread: COPY_START while the
 * window has not been copied yet (copy_active stays set), DECODE_START after
 * the copy is complete (decode_active stays set). */
typedef enum {
    LORA__WORKER_HOOK_COPY_START = 0,
    LORA__WORKER_HOOK_DECODE_START,
} lora__worker_stage_t;

typedef int (*lora__worker_decode_fn)(
    const float *re, const float *im, size_t n_samples,
    const lora_detection_t *det, const lora_params_t *phy,
    uint32_t fs_dec, uint64_t rf_hz, lora_decode_result_t *out, void *ctx);

typedef struct {
    lora__worker_decode_fn decode; /* NULL selects lora_decode_window */
    void *decode_ctx;
    void (*hook)(void *ctx, lora__worker_stage_t stage); /* optional */
    void *hook_ctx;
} lora__worker_ops_t;

typedef struct {
    lora_detection_t det;  /* local frame: window_start 0, coarse relative */
    lora_detection_t meta; /* absolute detection, carried to the result */
    lora__time_base_t tb;  /* timing carried to the result */
    lora_params_t phy;
    uint32_t fs_dec;
    uint64_t rf_hz;
    lora_window_view_t view;
    size_t nw;
} lora__worker_job_t;

/* Resolve a queued detection into a job.  Called on the owner thread when the
 * worker is free.  Fill the view and decode parameters; return nonzero to
 * drop the detection (window overwritten or empty). */
typedef int (*lora__worker_prepare_fn)(void *ctx,
                                       const lora_detection_t *det,
                                       lora__worker_job_t *job);

typedef struct {
    int rc;
    lora_decode_result_t res;
    lora_detection_t det; /* absolute; window_start is the absolute start */
    lora__time_base_t tb;
} lora__worker_result_t;

typedef struct {
    lora__worker_ops_t ops;
    lora__worker_prepare_fn prepare;
    void *prepare_ctx;

    bool started;
    int decode_cpu; /* -1 leaves the worker unpinned */
    pthread_t thr;
    pthread_mutex_t mu;
    pthread_cond_t cv;       /* job available */
    pthread_cond_t state_cv; /* copy/decode state changed */
    bool stop;
    bool job_ready;
    bool busy;
    bool result_ready;
    bool copy_active;
    bool decode_active;
    int result_rc;
    lora_decode_result_t result;
    lora__worker_job_t job;
    float *win_re;
    float *win_im;
    size_t win_cap;
    lora_detection_t pending_det[LORA__WORKER_PENDING_MAX];
    lora__time_base_t pending_tb[LORA__WORKER_PENDING_MAX];
    size_t pend_head;
    size_t pend_count; /* pending fields are owner-thread only */
    uint64_t dropped;
} lora__worker_t;

/* Initialize a stopped worker.  The window buffer starts empty. */
void lora__worker_init(lora__worker_t *w, lora__worker_prepare_fn prepare,
                       void *prepare_ctx);
/* Grow the window buffer to at least ``cap`` samples, if needed. */
int lora__worker_resize(lora__worker_t *w, size_t cap);
/* Stop the worker if running and free its window buffer. */
void lora__worker_release(lora__worker_t *w);
int lora__worker_start(lora__worker_t *w, bool pin_cpu, int decode_cpu);
void lora__worker_stop(lora__worker_t *w);
/* Run one decode with the configured operation.  Safe on the owner thread
 * when the worker is not running. */
int lora__worker_decode(const lora__worker_ops_t *ops, const float *re,
                        const float *im, size_t n_samples,
                        const lora_detection_t *det, const lora_params_t *phy,
                        uint32_t fs_dec, uint64_t rf_hz,
                        lora_decode_result_t *out);
/* Queue a detection (dropping the oldest on overflow) and start the next job
 * when the worker is free.  Requires a started worker. */
int lora__worker_enqueue(lora__worker_t *w, const lora_detection_t *det,
                         const lora__time_base_t *tb);
/* Start the next pending job if the worker is idle. */
int lora__worker_kick(lora__worker_t *w);
/* Collect a finished decode.  Returns 1 when one was written, 0 otherwise. */
int lora__worker_collect(lora__worker_t *w, lora__worker_result_t *out);
bool lora__worker_idle(lora__worker_t *w);
/* Wait for an in-flight copy and decode to finish, then drop pending
 * detections and count them as dropped.  A finished result stays collectable. */
void lora__worker_quiesce(lora__worker_t *w);
/* Wait until no copy is in flight or the detection window keeps at least
 * ``n_ch`` more samples of ring margin. */
void lora__worker_wait_margin(lora__worker_t *w,
                              const lora_stream_detect_t *sd, size_t n_ch);
uint64_t lora__worker_dropped(const lora__worker_t *w);
/* Detections accepted but not yet delivered as a collected result: pending
 * entries plus an in-flight or finished job. */
size_t lora__worker_queued(const lora__worker_t *w);

#ifdef __cplusplus
}
#endif

#endif /* LIBLORA_RADIO_WORKER_H */
