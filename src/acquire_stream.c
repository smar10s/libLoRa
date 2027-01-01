/* acquire_stream.c -- the 64-bit streaming detector (lora_stream_detect). */

#include "acquire_internal.h"

#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>

static inline float sd_hsum_f32(float32x4_t v) {
#if defined(__aarch64__)
    return vaddvq_f32(v);
#else
    const float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    return vget_lane_f32(vpadd_f32(s, s), 0);
#endif
}
#endif

/* ------------------------------------------------------------------ */
/* Streaming detector (lora_stream_detect)                             */
/* ------------------------------------------------------------------ */

enum {
    SD_DEFAULT_CAL = 80,     /* default calibration slots */
    SD_FLOOR_SLOTS = 80,     /* recent peaks used to track the energy floor */
    SD_MAX_PENDING  = 8,     /* pending-detection queue capacity */
    SD_WINDOW_PRE   = 8,     /* pre-preamble margin in symbol-slots */
    SD_WINDOW_POST  = 64,    /* post-packet margin in symbol-slots (SFO resample
                              * needs extra tail beyond the packet to avoid
                              * zero-fill corruption on the trailing symbols) */
};

/* Slots held after the preamble run's quorum ends.  The window loses the
 * quorum about three slots after the run.  The sync, the SFD and the header
 * follow it: 12.25 symbols at SF7-12, 14.25 with the SF5/6 prefix.  Twelve
 * covers both from the quorum's end.  The header's eight symbols can agree by
 * chance at SF5, so a shorter tail fires on them. */
enum { SD_RUN_TAIL = 12 };

/* Preamble run ends kept for frame-head deduplication.  One calibration
 * window can hold several packets, and their run ends are recorded before
 * the heads collected during calibration are checked. */
enum { SD_RUN_ENDS = 16 };

/* Frame heads confirmed during calibration, emitted after the replay. */
enum { SD_CAL_HEADS = 32 };


/* A pending detection waiting for enough post-preamble data to arrive. */
typedef struct {
    uint64_t coarse_abs;   /* absolute decimated-sample index: preamble start,
                            * or a symbol before sync 1 for a frame head */
    int      cfo_bin;      /* coarse CFO bin (mode of the run) */
    uint64_t window_start; /* absolute decimated-sample index */
    uint64_t window_end;   /* end of the largest configured-CR window; the
                            * detection is ready once the head reaches it */
} sd_pending_t;

/* Streaming FIR length: the taps plus one leading zero, a multiple of four
 * lanes.  The zero tap leaves the output unchanged.  Each output needs the
 * SD_AA_HIST samples before it.  Input is filtered SD_AA_BLOCK samples at a
 * time. */
enum { SD_AA_LEN = 32, SD_AA_HIST = SD_AA_LEN - 1, SD_AA_BLOCK = 4096 };

struct lora_stream_detect {
    /* LoRa / sample-rate parameters. */
    uint32_t N;       /* 2^sf */
    uint32_t os;      /* decimated oversampling ratio (fs_dec / bw) */
    uint32_t sps;     /* samples per slot at decimated rate (N * os) */
    uint32_t decim;   /* full-rate to decimated-rate subsampling factor */
    uint8_t  sf;
    uint32_t bw_hz;
    uint32_t fs_dec;  /* decimated sample rate */

    /* Ring buffer at decimated rate.  Capacity is the exact minimum needed,
     * not a power of two: at SF12 rounding up would cost tens of MB.
     * Wrapping uses a conditional subtract, which costs the same as a mask
     * on the Cortex-A9 because the branch is predicted. */
    float *ring_re;
    float *ring_im;
    size_t cap;
    /* Absolute positions are 64-bit: a 32-bit count wraps in under half an
     * hour at 2.5 MSPS. */
    uint64_t head;    /* absolute write cursor (decimated samples written so far) */
    size_t ring_pos;  /* physical write position in [0, cap); maintained by
                       * conditional subtract so no divide is needed */
    bool started;     /* any input sample has been pushed */

    /* Band-edge FIR state.  The filter runs at every rate.  It processes
     * full-rate samples and emits one sample per ``decim`` inputs.  Input
     * is filtered a block at a time from a linear buffer.  The buffer
     * starts with the previous block's last SD_AA_HIST samples.  The kernel
     * is padded to SD_AA_LEN with a leading zero, a whole number of SIMD
     * lanes. */
    float aa_kernel[SD_AA_LEN];                    /* zero, then the taps */
    float aa_buf_re[SD_AA_HIST + SD_AA_BLOCK];     /* history + block, real */
    float aa_buf_im[SD_AA_HIST + SD_AA_BLOCK];     /* history + block, imag */
    size_t aa_phase;  /* offset of the next output into the next block */

    /* Per-slot DSP. */
    float *refr, *refi;                   /* conjugate upchirp, N floats */
    lora_fft_plan *plan;                  /* N-point FFT */
    float *mr, *mi, *fr, *fi;            /* dechirp scratch, N floats each */

    /* Slot accumulator: decimated samples since last complete slot. */
    size_t slot_acc;
    uint64_t slot_idx;    /* absolute slot counter */
    uint64_t slot_origin; /* slot index of the first pushed sample */

    /* Calibration state.  The per-slot bins and peaks are kept so the
     * calibration window can be replayed through the detector once the floor
     * is known.  A packet can start while the receiver is calibrating. */
    float *cal_mags;
    float *cal_scratch;   /* percentile work copy; lora__float_percentile25 mutates */
    uint16_t *cal_bins;
    unsigned cal_cap;
    unsigned cal_count;
    bool cal_done;
    float energy_floor;
    /* After calibration, cal_mags becomes a ring of recent peaks.  The floor
     * is half the lowest peak in the ring, so it follows the signal down
     * instead of freezing at the calibration level. */
    unsigned floor_pos;

    /* Sliding preamble window: the last PREAMBLE_SLOTS dechirped bins, with
     * each slot's peak so the coarse start can ignore low-energy slots. */
    uint16_t window[PREAMBLE_SLOTS];
    float window_peak[PREAMBLE_SLOTS];
    size_t window_count;
    uint64_t suppress_until; /* slot index after the last emitted preamble */
    /* After a detection, hold while the window keeps a quorum on the run's
     * bin.  The preamble may be any length (D11). */
    bool in_run;
    int run_bin;

    /* Pending-detection queue: detections waiting for tail samples. */
    sd_pending_t pending[SD_MAX_PENDING];
    int pend_head;  /* next write position */
    int pend_count;

    /* Ready-detection queue: detections ready for the caller to pop. */
    lora_detection_t ready_q[SD_MAX_PENDING];
    int ready_head;   /* next read position (circular) */
    int ready_count;

    /* Max symbol count for the configured params (including margin). */
    size_t max_syms;
    size_t max_window;

    /* Frame-head path (ARCHITECTURE.md 5.1, D12).  A trigger at slot j
     * is confirmed once slot j + 5 completes, from the slots' folded chips.
     * One frame triggers at neighbouring slots, so the best head within
     * four symbols is held.  It is emitted unless a preamble run of the
     * same packet ended near it. */
    sync_set_t sync;
    uint16_t raw_peaks[8];  /* raw slot peaks, by slot index mod 8 */
    float raw_up_prom[8];   /* up-chirp peak/mean power, by slot index mod 8 */
    uint16_t raw_down[8];   /* down-chirp peaks, by slot index mod 8 */
    float raw_down_prom[8]; /* down-chirp peak/mean power, by slot index mod 8 */
    uint64_t raw_slot;      /* index of the next slot to complete */
    float *hx_r, *hx_i;     /* 8 slots folded to one sample per chip */
    /* The last 8 slots folded to one sample per chip, by slot index mod 8.
     * The slot dechirp folds each slot anyway; keeping the fold saves the
     * confirm a second pass over the ring. */
    float *fold_r, *fold_i;
    bool has_hold;
    head_t hold;            /* sync1 in absolute chips */
    uint64_t run_ends[SD_RUN_ENDS]; /* recent preamble runs' ends, in samples */
    unsigned n_run_ends;
    /* Confirmed heads held until the calibration replay can deduplicate
     * them against the preamble runs it emits. */
    head_t cal_heads[SD_CAL_HEADS];
    unsigned n_cal_heads;
};

lora_stream_detect_t *lora_stream_detect_new(
    const lora_params_t *params, uint32_t fs, unsigned cal_slots) {
    if (!params || lora_params_valid(params) != 0
        || !lora__sync_set_valid(params))
        return NULL;
    if (lora__snap_rate(&fs, params->bw_hz) != 0)
        return NULL;

    const int decim = lora__sd_decimation_factor(fs, params->bw_hz);
    const uint32_t fs_dec = fs / (uint32_t)decim;
    const uint32_t N = 1u << params->sf;
    const uint32_t os = fs_dec / params->bw_hz;
    size_t sps_sz = 0;
    if (os == 0 || !lora__size_mul(N, os, &sps_sz) || sps_sz == 0)
        return NULL;
    const uint32_t sps = (uint32_t)sps_sz;
    if (cal_slots == 0)
        cal_slots = SD_DEFAULT_CAL;
    size_t cal_samples = 0;
    if (!lora__size_mul((size_t)cal_slots, sps_sz, &cal_samples))
        return NULL;

    /* Window sizing: worst-case packet for the configured CR.  The explicit
     * header may reveal a shorter payload, but the detector doesn't know that
     * yet.  Use CR4 for the ring capacity (it must hold any detection), but
     * the configured CR for the readiness threshold (when the detection can
     * be popped).  LDRO is determined by (sf, bw): only SF11/BW125,
     * SF12/BW125, SF12/BW250 (lora_ldro). */
    const bool ldro = lora_ldro(params);
    size_t max_syms_cr4 = 0, max_syms_configured = 0;
    if (!lora__size_add(lora_total_symbol_count(params->sf, 4,
                                                LORA_PAYLOAD_MAX, true, ldro),
                        16, &max_syms_cr4)
        || !lora__size_add(lora_total_symbol_count(params->sf, params->cr,
                                                   LORA_PAYLOAD_MAX, true,
                                                   ldro),
                           16, &max_syms_configured)
        || max_syms_cr4 == 0 || max_syms_configured == 0)
        return NULL;
    size_t ring_slots = 0, max_window = 0;
    if (!lora__size_add(SD_WINDOW_PRE, max_syms_cr4, &ring_slots)
        || !lora__size_add(ring_slots, SD_WINDOW_POST, &ring_slots)
        || !lora__size_mul(ring_slots, sps_sz, &max_window))
        return NULL;
    size_t emit_slots = 0, emit_window = 0;
    if (!lora__size_add(SD_WINDOW_PRE, max_syms_configured, &emit_slots)
        || !lora__size_add(emit_slots, SD_WINDOW_POST, &emit_slots)
        || !lora__size_add(emit_slots, 1, &emit_slots)
        || !lora__size_mul(emit_slots, sps_sz, &emit_window))
        return NULL;

    /* Ring must hold at least max_window + one extra slot (for in-progress
     * writes), and calibration samples.  The capacity is the exact minimum
     * (no power-of-two rounding); ring indexing uses conditional subtract. */
    size_t base_cap = 0, cap = 0;
    if (!lora__size_add(max_window, sps_sz, &base_cap)
        || !lora__size_add(base_cap, cal_samples, &cap))
        return NULL;
    size_t ring_bytes = 0, cal_float_bytes = 0, cal_bin_bytes = 0;
    if (!lora__size_mul(cap, sizeof(float), &ring_bytes)
        || !lora__size_mul(cal_slots, sizeof(float), &cal_float_bytes)
        || !lora__size_mul(cal_slots, sizeof(uint16_t), &cal_bin_bytes))
        return NULL;

    lora_stream_detect_t *sd = calloc(1, sizeof(*sd));
    if (!sd)
        return NULL;

    sd->N = N;
    sd->os = os;
    sd->sps = sps;
    sd->decim = (uint32_t)decim;
    sd->sf = params->sf;
    sd->bw_hz = params->bw_hz;
    sd->fs_dec = fs_dec;
    sd->cap = cap;
    sd->head = 0;
    sd->ring_pos = 0;
    sd->slot_acc = 0;
    sd->slot_idx = 0;
    sd->max_syms = max_syms_configured;
    sd->max_window = emit_window;

    /* Band-edge FIR: precompute kernel, zero history.  It runs at every
     * rate, so the ring always holds band-limited samples. */
    sd->aa_kernel[0] = 0.0f;
    lora__design_antialias((int)(fs / params->bw_hz), sd->aa_kernel + 1);
    memset(sd->aa_buf_re, 0, sizeof(sd->aa_buf_re));
    memset(sd->aa_buf_im, 0, sizeof(sd->aa_buf_im));
    /* The causal FIR's output at input position j is centred at j minus half
     * the kernel, so start emitting at half the kernel.  The first output
     * then centres on input sample 0 and the slot grid matches the batch
     * paths' zero-phase grid (Python ``acquire.decimate``). */
    sd->aa_phase = SD_AA_HIST / 2;

    sd->ring_re = calloc(1, ring_bytes);
    sd->ring_im = calloc(1, ring_bytes);
    sd->refr = malloc(N * sizeof(float));
    sd->refi = malloc(N * sizeof(float));
    sd->plan = lora_fft_plan_create(N);
    sd->mr = lora_fft_alloc(N);
    sd->mi = lora_fft_alloc(N);
    sd->fr = lora_fft_alloc(N);
    sd->fi = lora_fft_alloc(N);

    lora__sync_set_build(params, &sd->sync);
    sd->hx_r = malloc(8 * (size_t)N * sizeof(float));
    sd->hx_i = malloc(8 * (size_t)N * sizeof(float));
    sd->fold_r = malloc(8 * (size_t)N * sizeof(float));
    sd->fold_i = malloc(8 * (size_t)N * sizeof(float));

    sd->cal_cap = cal_slots;
    sd->cal_mags = malloc(cal_float_bytes);
    sd->cal_scratch = malloc(cal_float_bytes);
    sd->cal_bins = malloc(cal_bin_bytes);
    sd->cal_count = 0;
    sd->cal_done = false;
    sd->energy_floor = 0.0f;

    memset(sd->window, 0xFF, sizeof(sd->window)); /* INVALID_BIN */
    sd->window_count = 0;
    sd->suppress_until = 0;
    sd->in_run = false;
    sd->run_bin = 0;

    sd->pend_head = 0;
    sd->pend_count = 0;
    sd->ready_head = 0;
    sd->ready_count = 0;

    if (!sd->ring_re || !sd->ring_im || !sd->refr || !sd->refi || !sd->plan
        || !sd->mr || !sd->mi || !sd->fr || !sd->fi || !sd->cal_mags
        || !sd->cal_scratch || !sd->cal_bins || !sd->hx_r || !sd->hx_i
        || !sd->fold_r || !sd->fold_i) {
        lora_stream_detect_free(sd);
        return NULL;
    }

    /* Build chip-rate conjugate upchirp reference. */
    lora__make_upchirp(N, 1, 0, N, sd->refr, sd->refi);

    return sd;
}

void lora_stream_detect_free(lora_stream_detect_t *sd) {
    if (!sd)
        return;
    free(sd->ring_re);
    free(sd->ring_im);
    free(sd->refr);
    free(sd->refi);
    lora_fft_plan_destroy(sd->plan);
    lora_fft_free(sd->mr);
    lora_fft_free(sd->mi);
    lora_fft_free(sd->fr);
    lora_fft_free(sd->fi);
    free(sd->cal_mags);
    free(sd->cal_scratch);
    free(sd->cal_bins);
    free(sd->hx_r);
    free(sd->hx_i);
    free(sd->fold_r);
    free(sd->fold_i);
    free(sd);
}

uint32_t lora_stream_detect_fs(const lora_stream_detect_t *sd) {
    return sd ? sd->fs_dec : 0;
}

bool lora_stream_detect_calibrated(const lora_stream_detect_t *sd) {
    return sd ? sd->cal_done : false;
}

/* Largest window any emission path can produce.  It spans the pre-margin,
 * the worst-case packet for the configured CR, and the post-margin.  One
 * extra slot covers the slot-boundary rounding in the emit path. */
size_t lora_stream_detect_max_window(const lora_stream_detect_t *sd) {
    return sd ? sd->max_window : 0;
}

uint64_t lora_stream_detect_head(const lora_stream_detect_t *sd) {
    return sd ? sd->head : 0;
}

size_t lora_stream_detect_queued(const lora_stream_detect_t *sd) {
    if (!sd)
        return 0;
    return (size_t)sd->pend_count + (size_t)sd->ready_count;
}

int lora_stream_detect_reserve_history(lora_stream_detect_t *sd,
                                       size_t samples) {
    if (!sd)
        return LORA_ERR_INVAL;
    /* The ring is empty only before the first push.  Reallocating later
     * would discard samples a pending detection still points at. */
    if (sd->started || sd->head != 0 || sd->slot_acc != 0)
        return LORA_ERR_INVAL;
    if (samples == 0)
        return LORA_OK;
    size_t new_cap = 0, bytes = 0;
    if (!lora__size_add(sd->cap, samples, &new_cap)
        || !lora__size_mul(new_cap, sizeof(float), &bytes))
        return LORA_ERR_INVAL;
    float *re = calloc(1, bytes);
    float *im = calloc(1, bytes);
    if (!re || !im) {
        free(re);
        free(im);
        return LORA_ERR_NOMEM;
    }
    free(sd->ring_re);
    free(sd->ring_im);
    sd->ring_re = re;
    sd->ring_im = im;
    sd->cap = new_cap;
    sd->ring_pos = 0;
    return LORA_OK;
}

#if defined(__ARM_NEON) && !defined(__aarch64__)
/* 32-bit ARM NEON versions of the per-slot hot loops.  The 64-bit host
 * keeps the scalar reference path so the test suite stays bit-exact with
 * the Python oracle. */
static inline void sd_mul_conj_ref(const float *kr, const float *ki,
                                   const float *rr, const float *ri,
                                   float *mr, float *mi, uint32_t N) {
    for (uint32_t n = 0; n < N; n += 4) {
        const float32x4_t a = vld1q_f32(kr + n);
        const float32x4_t b = vld1q_f32(ki + n);
        const float32x4_t c = vld1q_f32(rr + n);
        const float32x4_t d = vld1q_f32(ri + n);
        const float32x4_t re = vmlaq_f32(vmulq_f32(a, c), b, d);
        const float32x4_t im = vmlsq_f32(vmulq_f32(b, c), a, d);
        vst1q_f32(mr + n, re);
        vst1q_f32(mi + n, im);
    }
}

static inline void sd_mul_ref(const float *kr, const float *ki,
                              const float *rr, const float *ri,
                              float *mr, float *mi, uint32_t N) {
    for (uint32_t n = 0; n < N; n += 4) {
        const float32x4_t a = vld1q_f32(kr + n);
        const float32x4_t b = vld1q_f32(ki + n);
        const float32x4_t c = vld1q_f32(rr + n);
        const float32x4_t d = vld1q_f32(ri + n);
        const float32x4_t re = vmlsq_f32(vmulq_f32(a, c), b, d);
        const float32x4_t im = vmlaq_f32(vmulq_f32(a, d), b, c);
        vst1q_f32(mr + n, re);
        vst1q_f32(mi + n, im);
    }
}

/* Peak bin and sum of |FFT|^2 over N bins.  The first bin at the peak wins,
 * matching the scalar argmax. */
static inline int sd_spec_stats(const float *fr, const float *fi, uint32_t N,
                                float *sum_out, float *best_out) {
    float32x4_t vsum = vdupq_n_f32(0.0f);
    float32x4_t vmax = vdupq_n_f32(-1.0f);
    for (uint32_t n = 0; n < N; n += 4) {
        const float32x4_t re = vld1q_f32(fr + n);
        const float32x4_t im = vld1q_f32(fi + n);
        const float32x4_t m2 = vmlaq_f32(vmulq_f32(re, re), im, im);
        vsum = vaddq_f32(vsum, m2);
        vmax = vmaxq_f32(vmax, m2);
    }
    float ts[4], tm[4];
    vst1q_f32(ts, vsum);
    vst1q_f32(tm, vmax);
    const float sum = (ts[0] + ts[1]) + (ts[2] + ts[3]);
    const float best = fmaxf(fmaxf(tm[0], tm[1]), fmaxf(tm[2], tm[3]));
    int best_i = 0;
    for (uint32_t n = 0; n < N; n++) {
        const float m2 = fr[n] * fr[n] + fi[n] * fi[n];
        if (m2 == best) {
            best_i = (int)n;
            break;
        }
    }
    *sum_out = sum;
    *best_out = best;
    return best_i;
}

#endif

/* Dechirp the slot that ends at the current ring head.  The slot occupies
 * ring samples [head - sps, head).  Returns the argmax bin and writes
 * the peak magnitude to *peak and the peak/mean power ratio to *prom_out. */
static int sd_dechirp_slot(lora_stream_detect_t *sd, float *peak,
                           float *prom_out) {
    const uint32_t N = sd->N;
    const uint32_t os = sd->os;
    const size_t cap = sd->cap;
    /* Physical ring position of the slot start: ring_pos points one past the
     * last written sample, so the slot occupies [ring_pos - sps, ring_pos). */
    size_t pos = (sd->ring_pos >= sd->sps)
               ? sd->ring_pos - sd->sps
               : sd->ring_pos + cap - sd->sps;
    /* Fold os samples per chip.  The folded chips are kept for the
     * frame-head confirm. */
    const float inv_os = 1.0f / (float)os;
    float *keep_r = sd->fold_r + (size_t)(sd->raw_slot % 8) * N;
    float *keep_i = sd->fold_i + (size_t)(sd->raw_slot % 8) * N;
#if defined(__ARM_NEON) && !defined(__aarch64__)
    if (pos + sd->sps <= cap) {
        const float *rp = sd->ring_re + pos;
        const float *ip = sd->ring_im + pos;
        switch (os) {
        case 2:
            for (uint32_t n = 0; n < N; n++, rp += 2, ip += 2) {
                keep_r[n] = (rp[0] + rp[1]) * inv_os;
                keep_i[n] = (ip[0] + ip[1]) * inv_os;
            }
            break;
        case 4:
            for (uint32_t n = 0; n < N; n++, rp += 4, ip += 4) {
                const float a = ((rp[0] + rp[1]) + rp[2]) + rp[3];
                const float b = ((ip[0] + ip[1]) + ip[2]) + ip[3];
                keep_r[n] = a * inv_os;
                keep_i[n] = b * inv_os;
            }
            break;
        case 5:
            for (uint32_t n = 0; n < N; n++, rp += 5, ip += 5) {
                const float a = (((rp[0] + rp[1]) + rp[2]) + rp[3]) + rp[4];
                const float b = (((ip[0] + ip[1]) + ip[2]) + ip[3]) + ip[4];
                keep_r[n] = a * inv_os;
                keep_i[n] = b * inv_os;
            }
            break;
        default:
            for (uint32_t n = 0; n < N; n++, rp += os, ip += os) {
                float sr = 0.0f, si = 0.0f;
                for (uint32_t j = 0; j < os; j++) {
                    sr += rp[j];
                    si += ip[j];
                }
                keep_r[n] = sr * inv_os;
                keep_i[n] = si * inv_os;
            }
            break;
        }
    } else {
        for (uint32_t n = 0; n < N; n++) {
            float sr = 0.0f, si = 0.0f;
            for (uint32_t j = 0; j < os; j++) {
                sr += sd->ring_re[pos];
                si += sd->ring_im[pos];
                if (++pos >= cap) pos = 0;
            }
            keep_r[n] = sr * inv_os;
            keep_i[n] = si * inv_os;
        }
    }
    sd_mul_conj_ref(keep_r, keep_i, sd->refr, sd->refi, sd->mr, sd->mi, N);
    lora_fft_forward(sd->plan, sd->mr, sd->mi, sd->fr, sd->fi);
    float sum_mag, best_mag;
    const int best = sd_spec_stats(sd->fr, sd->fi, N, &sum_mag, &best_mag);
#else
    for (uint32_t n = 0; n < N; n++) {
        float sr = 0.0f, si = 0.0f;
        for (uint32_t j = 0; j < os; j++) {
            sr += sd->ring_re[pos];
            si += sd->ring_im[pos];
            if (++pos >= cap) pos = 0;
        }
        sr *= inv_os;
        si *= inv_os;
        keep_r[n] = sr;
        keep_i[n] = si;
        sd->mr[n] = sr * sd->refr[n] + si * sd->refi[n];
        sd->mi[n] = si * sd->refr[n] - sr * sd->refi[n];
    }
    lora_fft_forward(sd->plan, sd->mr, sd->mi, sd->fr, sd->fi);
    int best = 0;
    float best_mag = -1.0f;
    for (uint32_t n = 0; n < N; n++) {
        const float mag = sd->fr[n] * sd->fr[n] + sd->fi[n] * sd->fi[n];
        if (mag > best_mag) {
            best_mag = mag;
            best = (int)n;
        }
    }
    float sum_mag = 0.0f;
    for (uint32_t n = 0; n < N; n++)
        sum_mag += sd->fr[n] * sd->fr[n] + sd->fi[n] * sd->fi[n];
#endif
    if (peak)
        *peak = sqrtf(best_mag);
    if (prom_out)
        *prom_out = best_mag / (sum_mag / (float)N + 1e-20f);
    return best;
}

/* Dechirp the current slot against the up-chirp to get its down-chirp peak
 * and peak-to-mean-power ratio.  The trigger for the frame head reads both
 * slots of the SFD's down-chirp pair, without depending on the up-chirp slot
 * steps that two overlapping packets can mix. */
static int sd_down_slot(lora_stream_detect_t *sd, float *prom_out) {
    const uint32_t N = sd->N;
    const float *kr = sd->fold_r + (size_t)(sd->raw_slot % 8) * N;
    const float *ki = sd->fold_i + (size_t)(sd->raw_slot % 8) * N;
#if defined(__ARM_NEON) && !defined(__aarch64__)
    sd_mul_ref(kr, ki, sd->refr, sd->refi, sd->mr, sd->mi, N);
    lora_fft_forward(sd->plan, sd->mr, sd->mi, sd->fr, sd->fi);
    float sum, best_m;
    const int best = sd_spec_stats(sd->fr, sd->fi, N, &sum, &best_m);
#else
    for (uint32_t n = 0; n < N; n++) {
        const float a = kr[n], b = ki[n];
        const float c = sd->refr[n], d = sd->refi[n];
        sd->mr[n] = a * c - b * d;
        sd->mi[n] = a * d + b * c;
    }
    lora_fft_forward(sd->plan, sd->mr, sd->mi, sd->fr, sd->fi);
    int best = 0;
    float best_m = -1.0f;
    for (uint32_t n = 0; n < N; n++) {
        const float m2 = sd->fr[n] * sd->fr[n] + sd->fi[n] * sd->fi[n];
        if (m2 > best_m) {
            best_m = m2;
            best = (int)n;
        }
    }
    float sum = 0.0f;
    for (uint32_t n = 0; n < N; n++)
        sum += sd->fr[n] * sd->fr[n] + sd->fi[n] * sd->fi[n];
#endif
    *prom_out = best_m / (sum / (float)N + 1e-20f);
    return best;
}

/* Emit a detection at ``coarse_abs``: compute window bounds and queue it as
 * pending. */
static void sd_emit_at(lora_stream_detect_t *sd, uint64_t coarse_abs,
                       int cfo_bin) {
    if (sd->pend_count >= SD_MAX_PENDING)
        return; /* queue full; drop detection */

    const uint64_t sps = sd->sps;

    /* Window bounds in absolute decimated-sample indices. */
    const uint64_t pre_margin = (uint64_t)SD_WINDOW_PRE * sps;
    const uint64_t window_start =
        (coarse_abs >= pre_margin) ? coarse_abs - pre_margin : 0;

    /* Window end uses the configured-CR max symbol count.  The detection is
     * ready once the whole window is in the ring, so the decoder has the
     * tail its clock search needs. */
    const uint64_t tail_slots = (uint64_t)sd->max_syms + SD_WINDOW_POST;
    if (tail_slots > UINT64_MAX / sps
        || coarse_abs > UINT64_MAX - tail_slots * sps)
        return;
    const uint64_t window_end = coarse_abs + tail_slots * sps;

    const int idx = (sd->pend_head + sd->pend_count) % SD_MAX_PENDING;
    sd->pending[idx].coarse_abs = coarse_abs;
    sd->pending[idx].cfo_bin = cfo_bin;
    sd->pending[idx].window_start = window_start;
    sd->pending[idx].window_end = window_end;
    sd->pend_count++;

    /* Every emitted window must fit the advertised bound, or a caller that
     * sized its buffers correctly still overruns them. */
    assert(window_end - window_start <= lora_stream_detect_max_window(sd));
}

/* Emit a preamble detection at the start of slot ``run_start_slot``. */
static void sd_emit_detection(lora_stream_detect_t *sd, uint64_t run_start_slot,
                              int cfo_bin) {
    sd_emit_at(sd, run_start_slot * sd->sps, cfo_bin);
}

/* Apply one slot to the sliding preamble window.  Shared by the live path and
 * the calibration replay so both use one copy of the majority and emission
 * logic.  ``sd->slot_idx`` is the absolute index of this slot. */
static void sd_update_window(lora_stream_detect_t *sd, int bin, float peak) {
    const uint32_t N = sd->N;

    if (peak <= sd->energy_floor)
        bin = INVALID_BIN;

    memmove(&sd->window[0], &sd->window[1],
            (PREAMBLE_SLOTS - 1) * sizeof(sd->window[0]));
    memmove(&sd->window_peak[0], &sd->window_peak[1],
            (PREAMBLE_SLOTS - 1) * sizeof(sd->window_peak[0]));
    sd->window[PREAMBLE_SLOTS - 1] = (uint16_t)bin;
    sd->window_peak[PREAMBLE_SLOTS - 1] = peak;
    if (sd->window_count < PREAMBLE_SLOTS) {
        sd->window_count++;
        sd->slot_idx++;
        return;
    }

    if (sd->in_run) {
        /* The run lasts while this window still holds the quorum on its bin.
         * When it ends, the sync, SFD and header follow; the tail holds over
         * them so the header cannot vote as a new preamble. */
        int count = 0;
        for (int j = 0; j < PREAMBLE_SLOTS; j++)
            count += sd->window[j] != INVALID_BIN
                     && lora__bin_within_one((int)sd->window[j], sd->run_bin, (int)N);
        if (count < PREAMBLE_MIN_AGREE) {
            sd->in_run = false;
            sd->suppress_until = sd->slot_idx + SD_RUN_TAIL;
            /* The run ends one past its last on-bin slot in this window.  A
             * frame head near it is the same packet's. */
            uint64_t last = sd->slot_idx + 1 - PREAMBLE_SLOTS;
            for (int j = 0; j < PREAMBLE_SLOTS; j++)
                if (sd->window[j] != INVALID_BIN
                    && lora__bin_within_one((int)sd->window[j], sd->run_bin, (int)N))
                    last = sd->slot_idx + 1 - PREAMBLE_SLOTS + (uint64_t)j;
            sd->run_ends[sd->n_run_ends++ % SD_RUN_ENDS] = (last + 1) * sd->sps;
        }
        sd->slot_idx++;
        return;
    }
    if (sd->slot_idx < sd->suppress_until) {
        sd->slot_idx++;
        return;
    }

    int best_bin = 0;
    if (lora__window_majority(sd->window, N, &best_bin)
        < PREAMBLE_MIN_AGREE) {
        sd->slot_idx++;
        return;
    }

    /* window[0] is slot_idx - (PREAMBLE_SLOTS - 1).  Emit at the first strong
     * agreeing slot, then skip the rest of this preamble.
     *
     * At low SF there are few bins, so a noise slot's dechirp often lands
     * inside the one-bin vote tolerance.  Such a slot votes, and taking the
     * first agreeing slot would pull the coarse start several symbols early.
     * The decoder cannot recover that far.  A real preamble slot is within a few
     * dB of its neighbours, so reject agreeing slots far below the strongest
     * agreeing slot; that pins the start to the packet. */
    const uint64_t first_slot = (sd->slot_idx + 1) - PREAMBLE_SLOTS;
    const int tol = 1;
    float best_peak = 0.0f;
    for (int j = 0; j < PREAMBLE_SLOTS; j++) {
        const uint16_t s = sd->window[j];
        if (s != INVALID_BIN
            && lora__bin_within_tol((int)s, best_bin, (int)N, tol)
            && sd->window_peak[j] > best_peak)
            best_peak = sd->window_peak[j];
    }
    const float peak_gate = PREAMBLE_START_PEAK_FRAC * best_peak;
    uint64_t start = sd->slot_idx;
    for (int j = 0; j < PREAMBLE_SLOTS; j++) {
        const uint16_t s = sd->window[j];
        if (s != INVALID_BIN
            && lora__bin_within_tol((int)s, best_bin, (int)N, tol)
            && sd->window_peak[j] >= peak_gate) {
            start = first_slot + (uint64_t)j;
            break;
        }
    }
    sd_emit_detection(sd, start, best_bin);
    /* Hold from the current slot, not the (possibly earlier) first agreeing
     * slot; otherwise the same window re-emits as it slides.  The hold lasts
     * as long as the preamble does, at any length. */
    sd->in_run = true;
    sd->run_bin = best_bin;
    sd->slot_idx++;
}

/* Emit the held frame head, unless it belongs to a recent preamble run
 * (lora__head_in_run).  That run's detection already covers it. */
static void sd_release_head(lora_stream_detect_t *sd) {
    if (!sd->has_hold)
        return;
    sd->has_hold = false;
    if (!sd->cal_done) {
        if (sd->n_cal_heads < SD_CAL_HEADS)
            sd->cal_heads[sd->n_cal_heads++] = sd->hold;
        return;
    }
    const size_t sps = sd->sps;
    const uint64_t sync1 = sd->hold.sync1 * sd->os;
    const unsigned n = sd->n_run_ends < SD_RUN_ENDS
                       ? sd->n_run_ends : SD_RUN_ENDS;
    for (unsigned i = 0; i < n; i++)
        if (lora__head_in_run(sync1, sd->run_ends[i], sps))
            return;
    sd_emit_at(sd, sync1 >= sps ? sync1 - sps : 0, sd->hold.bin);
}

/* Release the frame heads confirmed during calibration.  The preamble replay
 * has already recorded its run ends, so a head that belongs to a detected
 * preamble is suppressed here. */
static void sd_flush_cal_heads(lora_stream_detect_t *sd) {
    if (sd->has_hold) {
        sd->has_hold = false;
        if (sd->n_cal_heads < SD_CAL_HEADS)
            sd->cal_heads[sd->n_cal_heads++] = sd->hold;
    }
    const size_t sps = sd->sps;
    const unsigned nr = sd->n_run_ends < SD_RUN_ENDS
                        ? sd->n_run_ends : SD_RUN_ENDS;
    for (unsigned h = 0; h < sd->n_cal_heads; h++) {
        const uint64_t sync1 = sd->cal_heads[h].sync1 * sd->os;
        bool dup = false;
        for (unsigned i = 0; i < nr && !dup; i++)
            dup = lora__head_in_run(sync1, sd->run_ends[i], sps);
        if (!dup)
            sd_emit_at(sd, sync1 >= sps ? sync1 - sps : 0,
                       sd->cal_heads[h].bin);
    }
    sd->n_cal_heads = 0;
}

/* Frame-head step for the slot just completed, slot ``t``.  A trigger at
 * slot j = t - 5 is confirmed now: its SFD and frame-head symbols lie in
 * slots j - 2 to j + 5, the last eight slots. */
static NOINLINE void sd_frame_slot(lora_stream_detect_t *sd, uint64_t t) {
    if (t < sd->slot_origin + 7)
        return;
    const uint64_t j = t - 5;
    /* A trigger at ``j`` can confirm a head up to slot j + 1, four symbols
     * past one held at h only while j <= h + 6.  Later triggers cannot
     * merge, so the hold releases then. */
    if (sd->has_hold && j > (sd->hold.sync1 >> sd->sf) + 6)
        sd_release_head(sd);
    const int N = (int)sd->N;
    const int a = (int)sd->raw_peaks[j % 8];
    bool any = false;
    for (uint64_t d = j + 1; d <= j + 3 && !any; d++) {
        const unsigned d0 = (unsigned)(d % 8), d1 = (unsigned)((d + 1) % 8);
        any = sd->raw_down_prom[d0] >= HEAD_DOWN_PROM
            && sd->raw_down_prom[d1] >= HEAD_DOWN_PROM
            && lora__bin_within_tol((int)sd->raw_down[d0], (int)sd->raw_down[d1], N, 1);
    }
    if (!any)
        return;

    /* Slots j - 2 .. j + 5, already folded by the slot dechirp, in time
     * order.  They are the last eight slots. */
    const size_t L = 8 * sd->N;
    uint16_t down_hint[8];
    for (size_t q = 0; q < 8; q++) {
        const size_t src = (size_t)((j - 2 + q) % 8) * sd->N;
        memcpy(sd->hx_r + q * sd->N, sd->fold_r + src, sd->N * sizeof(float));
        memcpy(sd->hx_i + q * sd->N, sd->fold_i + src, sd->N * sizeof(float));
        down_hint[q] = sd->raw_down[(j - 2 + q) % 8];
    }
    const head_ctx_t h = {sd->plan, sd->refr, sd->refi, sd->mr,
                          sd->mi,   sd->fr,   sd->fi};
    for (int p = 0; p < sd->sync.n_pairs; p++) {
        uint16_t seeds[3];
        int ns = 0;
        seeds[ns++] = (uint16_t)a;
        seeds[ns++] = sd->raw_peaks[(j - 1) % 8];
        seeds[ns++] = sd->raw_peaks[(j - 2) % 8];
        head_t r;
        if (!lora__head_confirm(&h, sd->hx_r, sd->hx_i, L, 2, seeds, ns, sd->N,
                          sd->sync.pairs[p], down_hint, &r)
            || r.score < HEAD_SCORE)
            continue;
        r.sync1 += (j - 2) * sd->N;
        if (sd->has_hold) {
            const uint64_t d = r.sync1 > sd->hold.sync1
                                   ? r.sync1 - sd->hold.sync1
                                   : sd->hold.sync1 - r.sync1;
            if (d <= 4 * (uint64_t)sd->N) {
                if (r.score > sd->hold.score)
                    sd->hold = r;
                continue;
            }
            sd_release_head(sd);
        }
        sd->hold = r;
        sd->has_hold = true;
    }
}

/* Process one completed slot.  Kept out of line: it runs once per slot,
 * and inlining it into the per-sample filter loop slowed that loop. */
static NOINLINE void sd_process_slot(lora_stream_detect_t *sd) {
    const uint64_t t = sd->raw_slot;
    float peak = 0.0f, up_prom = 0.0f;
    int bin = sd_dechirp_slot(sd, &peak, &up_prom);
    sd->raw_peaks[t % 8] = (uint16_t)bin;
    sd->raw_up_prom[t % 8] = up_prom;
    /* A frame head begins with two sync up-chirps and then the SFD's two
     * down-chirps.  Run the down-chirp trigger only while one of the last
     * eight slots had up-chirp prominence (peak/mean power) at least the
     * gate: noise and silence cannot carry a frame head, and the trigger is
     * the expensive half of the slot.  The gate keeps every SFD pair at the
     * 10% PER SNR while most noise slots stay below it.  SF5 and SF6 have
     * lower signal prominence, so they gate lower. */
    const bool frame_on = lora__frame_path_on(&sd->sync);
    bool down_on = false;
    if (frame_on) {
        const float gate = sd->sf <= 5 ? 11.0f : sd->sf == 6 ? 12.0f : 13.0f;
        const uint64_t seen = t + 1 - sd->slot_origin;
        const unsigned nwin = seen < 8 ? (unsigned)seen : 8;
        for (unsigned q = 0; q < nwin; q++) {
            if (sd->raw_up_prom[(t - q) % 8] >= gate) {
                down_on = true;
                break;
            }
        }
    }
    float down_prom = 0.0f;
    int down_bin = 0;
    if (down_on)
        down_bin = sd_down_slot(sd, &down_prom);
    sd->raw_down[t % 8] = (uint16_t)down_bin;
    sd->raw_down_prom[t % 8] = down_prom;
    sd->raw_slot = t + 1;
    if (frame_on)
        sd_frame_slot(sd, t);

    if (!sd->cal_done) {
        /* Calibration phase.  Keep each slot's bin and peak: a packet can
         * arrive while the receiver is calibrating, and its preamble must
         * still be available once the floor is set. */
        if (sd->cal_count < sd->cal_cap) {
            sd->cal_mags[sd->cal_count] = peak;
            sd->cal_bins[sd->cal_count] = (uint16_t)bin;
        }
        sd->cal_count++;
        if (sd->cal_count >= sd->cal_cap) {
            /* Percentile mutates its input; keep the bin/peak pairing intact
             * for the replay below. */
            memcpy(sd->cal_scratch, sd->cal_mags,
                   (size_t)sd->cal_cap * sizeof(float));
            const float noise =
                lora__float_percentile25(sd->cal_scratch, sd->cal_cap);
            /* Below the noise floor: rejects exact silence, keeps weak
             * preamble slots.  The window majority does the detecting. */
            sd->energy_floor = noise * 0.5f;
            sd->floor_pos = 0;
            sd->cal_done = true;

            /* Replay the calibration window with the final floor.  Without
             * this, a packet that started during calibration is discarded
             * and the detector never locks. */
            sd->slot_idx = sd->slot_origin;
            sd->window_count = 0;
            sd->suppress_until = 0;
            sd->in_run = false;
            sd->run_bin = 0;
            for (int j = 0; j < PREAMBLE_SLOTS; j++)
                sd->window[j] = INVALID_BIN;
            for (unsigned c = 0; c < sd->cal_cap; c++)
                sd_update_window(sd, (int)sd->cal_bins[c], sd->cal_mags[c]);
            sd_flush_cal_heads(sd);
        }
        return;
    }

    /* Follow the lowest recent peak.  A long, strong packet inside the
     * calibration window sets a high floor; without this, a later packet
     * 10 dB weaker stays below it and never reaches the window vote.  One
     * weak slot lowers the ring minimum immediately, and the ring forgets
     * a deep dropout after cal_slots. */
    const unsigned ring = sd->cal_cap < SD_FLOOR_SLOTS
        ? sd->cal_cap : SD_FLOOR_SLOTS;
    sd->cal_mags[sd->floor_pos] = peak;
    sd->floor_pos = (sd->floor_pos + 1) % ring;
    float min_peak = sd->cal_mags[0];
    for (unsigned i = 1; i < ring; i++) {
        if (sd->cal_mags[i] < min_peak)
            min_peak = sd->cal_mags[i];
    }
    sd->energy_floor = min_peak * 0.5f;

    sd_update_window(sd, bin, peak);
}

/* Check if any pending detections are now ready (tail samples have arrived). */
static void sd_check_pending(lora_stream_detect_t *sd) {
    while (sd->pend_count > 0) {
        sd_pending_t *p = &sd->pending[sd->pend_head];
        if (sd->head < p->window_end)
            break; /* not enough post-preamble data yet */

        /* Check that the window start hasn't been overwritten by the ring. */
        if (sd->head - p->window_start > sd->cap) {
            /* Overrun: discard this detection. */
            sd->pend_head = (sd->pend_head + 1) % SD_MAX_PENDING;
            sd->pend_count--;
            continue;
        }

        /* Move to the ready queue.  The window_end is the ideal value;
         * lora_stream_detect_window() clips to what is actually available. */
        if (sd->ready_count < SD_MAX_PENDING) {
            const int ri = (sd->ready_head + sd->ready_count) % SD_MAX_PENDING;
            sd->ready_q[ri].window_start = p->window_start;
            sd->ready_q[ri].window_end = p->window_end;
            sd->ready_q[ri].coarse = p->coarse_abs;
            sd->ready_q[ri].cfo_bin = p->cfo_bin;
            sd->ready_q[ri].band_limited = true; /* filtered on push */
            sd->ready_count++;
        }
        sd->pend_head = (sd->pend_head + 1) % SD_MAX_PENDING;
        sd->pend_count--;
    }
}

/* Write one band-limited sample to the ring and run the slot detector when a
 * slot completes. */
static inline void sd_ring_write(lora_stream_detect_t *sd, float sr, float si) {
    sd->ring_re[sd->ring_pos] = sr;
    sd->ring_im[sd->ring_pos] = si;
    if (++sd->ring_pos >= sd->cap) sd->ring_pos = 0;
    sd->head++;
    if (++sd->slot_acc >= sd->sps) {
        sd_process_slot(sd);
        sd->slot_acc = 0;
    }
}

int lora_stream_detect_push(lora_stream_detect_t *sd,
                            const float *re, const float *im, size_t n) {
    if (!sd || (!re && n > 0) || (!im && n > 0))
        return LORA_ERR_INVAL;
    if (n > 0)
        sd->started = true;

    /* Band-edge FIR + decimation, a block at a time.  Each block is copied
     * after the last SD_AA_LEN - 1 input samples, so every output is one
     * contiguous dot product.  On the Cortex-A9 a linear buffer is several
     * times faster than a per-sample circular history.  It matters most at
     * BW500, where every sample is filtered. */
    /* Kernel h[0] is the leading zero of SD_AA_LEN; start at the first tap.
     * The 16-sample path matches four vectors on re and four on im, so the
     * ring write is a pair of vector stores instead of sixteen scalar ones. */
    const uint32_t decim = sd->decim;
    const float *h = sd->aa_kernel;
    float *br = sd->aa_buf_re, *bi = sd->aa_buf_im;
    size_t off = 0;
    while (off < n) {
        const size_t k = (n - off < SD_AA_BLOCK) ? n - off : SD_AA_BLOCK;
        memcpy(br + SD_AA_HIST, re + off, k * sizeof(float));
        memcpy(bi + SD_AA_HIST, im + off, k * sizeof(float));
        /* Output j's window is buffer[j .. j + SD_AA_LEN - 1].  It ends at
         * block sample j. */
        size_t j = sd->aa_phase;
#if defined(__ARM_NEON)
        if (decim == 1) {
            for (; j + 16 <= k; j += 16) {
                const float32x4_t z = vdupq_n_f32(0.0f);
                float32x4_t r0 = z, r1 = z, r2 = z, r3 = z;
                float32x4_t i0 = z, i1 = z, i2 = z, i3 = z;
                const float *wr = br + j;
                const float *wi = bi + j;
                for (int t = 1; t < SD_AA_LEN; t++) {
                    const float32x4_t ht = vdupq_n_f32(h[t]);
                    r0 = vmlaq_f32(r0, ht, vld1q_f32(wr + t));
                    r1 = vmlaq_f32(r1, ht, vld1q_f32(wr + t + 4));
                    r2 = vmlaq_f32(r2, ht, vld1q_f32(wr + t + 8));
                    r3 = vmlaq_f32(r3, ht, vld1q_f32(wr + t + 12));
                    i0 = vmlaq_f32(i0, ht, vld1q_f32(wi + t));
                    i1 = vmlaq_f32(i1, ht, vld1q_f32(wi + t + 4));
                    i2 = vmlaq_f32(i2, ht, vld1q_f32(wi + t + 8));
                    i3 = vmlaq_f32(i3, ht, vld1q_f32(wi + t + 12));
                }
                if (sd->ring_pos + 16 <= sd->cap
                    && sd->slot_acc + 16 <= sd->sps) {
                    float *dst_re = sd->ring_re + sd->ring_pos;
                    float *dst_im = sd->ring_im + sd->ring_pos;
                    vst1q_f32(dst_re, r0);
                    vst1q_f32(dst_re + 4, r1);
                    vst1q_f32(dst_re + 8, r2);
                    vst1q_f32(dst_re + 12, r3);
                    vst1q_f32(dst_im, i0);
                    vst1q_f32(dst_im + 4, i1);
                    vst1q_f32(dst_im + 8, i2);
                    vst1q_f32(dst_im + 12, i3);
                    sd->ring_pos += 16;
                    if (sd->ring_pos == sd->cap)
                        sd->ring_pos = 0;
                    sd->head += 16;
                    sd->slot_acc += 16;
                    if (sd->slot_acc == sd->sps) {
                        sd->slot_acc = 0;
                        sd_process_slot(sd);
                    }
                } else {
                    float outr[16], outi[16];
                    vst1q_f32(outr, r0);
                    vst1q_f32(outr + 4, r1);
                    vst1q_f32(outr + 8, r2);
                    vst1q_f32(outr + 12, r3);
                    vst1q_f32(outi, i0);
                    vst1q_f32(outi + 4, i1);
                    vst1q_f32(outi + 8, i2);
                    vst1q_f32(outi + 12, i3);
                    for (int l = 0; l < 16; l++)
                        sd_ring_write(sd, outr[l], outi[l]);
                }
            }
            for (; j + 8 <= k; j += 8) {
                float32x4_t r0 = vdupq_n_f32(0.0f), i0 = r0, r1 = r0, i1 = r0;
                const float *wr = br + j;
                const float *wi = bi + j;
                for (int t = 1; t < SD_AA_LEN; t++) {
                    const float32x4_t ht = vdupq_n_f32(h[t]);
                    r0 = vmlaq_f32(r0, ht, vld1q_f32(wr + t));
                    i0 = vmlaq_f32(i0, ht, vld1q_f32(wi + t));
                    r1 = vmlaq_f32(r1, ht, vld1q_f32(wr + t + 4));
                    i1 = vmlaq_f32(i1, ht, vld1q_f32(wi + t + 4));
                }
                float outr[8], outi[8];
                vst1q_f32(outr, r0);
                vst1q_f32(outi, i0);
                vst1q_f32(outr + 4, r1);
                vst1q_f32(outi + 4, i1);
                for (int l = 0; l < 8; l++)
                    sd_ring_write(sd, outr[l], outi[l]);
            }
        } else {
            for (; j < k; j += decim) {
                const float *wr = br + j;
                const float *wi = bi + j;
                float32x4_t r0 = vdupq_n_f32(0.0f), r1 = r0;
                float32x4_t i0 = r0, i1 = r0;
                for (int t = 0; t < SD_AA_LEN; t += 8) {
                    const float32x4_t h0 = vld1q_f32(h + t);
                    const float32x4_t h1 = vld1q_f32(h + t + 4);
                    r0 = vmlaq_f32(r0, h0, vld1q_f32(wr + t));
                    i0 = vmlaq_f32(i0, h0, vld1q_f32(wi + t));
                    r1 = vmlaq_f32(r1, h1, vld1q_f32(wr + t + 4));
                    i1 = vmlaq_f32(i1, h1, vld1q_f32(wi + t + 4));
                }
                sd_ring_write(sd, sd_hsum_f32(vaddq_f32(r0, r1)),
                              sd_hsum_f32(vaddq_f32(i0, i1)));
            }
        }
#endif
        for (; j < k; j += decim) {
            const float *wr = br + j;
            const float *wi = bi + j;
            float sr = 0.0f, si = 0.0f;
            for (int t = 1; t < SD_AA_LEN; t++) {
                sr += h[t] * wr[t];
                si += h[t] * wi[t];
            }
            sd_ring_write(sd, sr, si);
        }
        /* The next output's offset into the next block. */
        sd->aa_phase = j - k;
        memmove(br, br + k, SD_AA_HIST * sizeof(float));
        memmove(bi, bi + k, SD_AA_HIST * sizeof(float));
        off += k;
    }

    sd_check_pending(sd);
    return LORA_OK;
}

int lora_stream_detect_pop(lora_stream_detect_t *sd, lora_detection_t *det) {
    if (!sd || !det)
        return LORA_ERR_INVAL;
    if (sd->ready_count == 0)
        return 0;

    *det = sd->ready_q[sd->ready_head];
    sd->ready_head = (sd->ready_head + 1) % SD_MAX_PENDING;
    sd->ready_count--;
    return 1;
}

/* Locate a detection's window in the ring.  Fills the physical start and
 * the length, clipped to the samples written so far.  Returns LORA_OK,
 * LORA_ERR_INVAL for an empty window, or LORA_ERR_OVERRUN when the ring has
 * already overwritten its start. */
static int sd_locate(const lora_stream_detect_t *sd, const lora_detection_t *det,
                     size_t *pos_out, size_t *len_out) {
    const uint64_t wstart = det->window_start;
    uint64_t wend = det->window_end;
    if (wend > sd->head)
        wend = sd->head;
    if (wend <= wstart)
        return LORA_ERR_INVAL;
    /* The oldest sample in the ring is at head - cap. */
    const uint64_t age = sd->head - wstart;
    if (age > sd->cap)
        return LORA_ERR_OVERRUN;
    /* ring_pos corresponds to head, so wstart is age samples behind it. */
    const size_t a = (size_t)age;
    *pos_out = (sd->ring_pos >= a) ? sd->ring_pos - a : sd->ring_pos + sd->cap - a;
    *len_out = (size_t)(wend - wstart);
    return LORA_OK;
}

int lora_stream_detect_window(const lora_stream_detect_t *sd,
                              const lora_detection_t *det,
                              float *re, float *im) {
    if (!sd || !det || !re || !im)
        return LORA_ERR_INVAL;
    lora_window_view_t v;
    const int rc = lora_stream_detect_window_view(sd, det, &v);
    if (rc != 0)
        return rc;
    size_t n = 0;
    for (size_t s = 0; s < v.n_segments; s++) {
        memcpy(re + n, v.seg[s].re, v.seg[s].n * sizeof(float));
        memcpy(im + n, v.seg[s].im, v.seg[s].n * sizeof(float));
        n += v.seg[s].n;
    }
    return (int)n;
}

int lora_stream_detect_window_view(const lora_stream_detect_t *sd,
                                   const lora_detection_t *det,
                                   lora_window_view_t *out) {
    if (!sd || !det || !out)
        return LORA_ERR_INVAL;
    memset(out, 0, sizeof(*out));
    size_t pos, wlen;
    const int rc = sd_locate(sd, det, &pos, &wlen);
    if (rc != 0)
        return rc;
    const size_t first = (sd->cap - pos < wlen) ? sd->cap - pos : wlen;
    out->seg[0].re = sd->ring_re + pos;
    out->seg[0].im = sd->ring_im + pos;
    out->seg[0].n = first;
    out->n_segments = 1;
    if (wlen > first) {
        out->seg[1].re = sd->ring_re;
        out->seg[1].im = sd->ring_im;
        out->seg[1].n = wlen - first;
        out->n_segments = 2;
    }
    return LORA_OK;
}

size_t lora_stream_detect_view_margin(const lora_stream_detect_t *sd,
                                      const lora_detection_t *det) {
    if (!sd || !det || sd->cap == 0)
        return 0;
    const uint64_t wstart = det->window_start;
    if (wstart > sd->head)
        return 0;
    const uint64_t age = sd->head - wstart;
    if (age >= sd->cap)
        return 0;
    return sd->cap - (size_t)age;
}

void lora__stream_detect_set_origin(lora_stream_detect_t *sd, uint64_t head) {
    if (!sd || sd->head != 0 || sd->slot_acc != 0 || head % sd->sps != 0)
        return;
    sd->head = head;
    sd->slot_idx = sd->raw_slot = sd->slot_origin = head / sd->sps;
}
