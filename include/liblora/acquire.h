#ifndef LIBLORA_ACQUIRE_H
#define LIBLORA_ACQUIRE_H

#include <stddef.h>
#include <stdint.h>

#include "liblora/common.h"
#include "liblora/demod.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A detected preamble candidate window (D6).  The window is bounded to the
 * longest packet the SF can carry, so its size does not depend on the
 * actual payload length.
 *
 * Coordinates depend on the producer.  ``lora_detect`` gives indices into
 * the caller's buffer, at the input rate.  The streaming detector gives
 * absolute positions in its decimated stream, counted from the first push.
 * They are 64-bit because a stream outlives a 32-bit count: at 2.5 MSPS one
 * wraps in under half an hour.  ``lora_decode_window`` takes indices into
 * the buffer it is given.
 *
 * ``band_limited`` says the samples are already low-passed to the signal
 * band edge, so the decoder must not filter them again.  A second pass
 * costs sensitivity.  The streaming detector sets it on its windows.
 * ``lora_detect`` clears it, because it reads the caller's raw samples.  A
 * zero-filled detection is treated as raw, which is always safe. */
typedef struct {
    uint64_t window_start;
    uint64_t window_end;
    uint64_t coarse; /* coarse detection point: the preamble's start, or
                      * one symbol before sync 1 for a frame head
                      * candidate */
    int    cfo_bin;  /* coarse integer CFO bin */
    bool   band_limited; /* samples already low-passed to the band edge */
} lora_detection_t;

/* Detector: emit preamble candidate windows over the whole capture.  Cost is
 * independent of payload length and of the decoder's search width (no FEC).
 * Candidates are capped at 8 per longest-packet air time, in time order, so
 * noise in one span cannot starve a later packet; the total scales with the
 * capture's air time.  Writes at most ``max_detections`` windows and returns
 * the count, LORA_ERR_INVAL, or LORA_ERR_NOMEM. */
int lora_detect(const float *re, const float *im, size_t n_samples,
                const lora_params_t *params, uint32_t fs, lora_detection_t *out,
                size_t max_detections);

/* Decoder: decode one detection window.  Predicts the sample-clock ratio from
 * the window's carrier offset and decodes with that clock folded into the
 * sample reads.  On failure it retries once at zero clock offset.  At most two
 * decode attempts, no clock ladder and no vote (D8).  Returns LORA_OK and
 * fills ``*out`` on a CRC-clean decode, LORA_NO_DECODE otherwise, or
 * LORA_ERR_INVAL / LORA_ERR_NOMEM.
 *
 * The decoder measures the preamble from the detection window (D11) and
 * reports it in ``out``, with the packet's data start and end in input
 * samples.  A preamble detection window holds the whole preamble at any
 * length.  A frame-head detection window reserves 9 symbols before sync 1;
 * a longer preamble found that way is reported as 9.  Two decodes whose
 * ends lie within a symbol of each other are the same packet, found by two
 * detections; a caller drops the second.  The liblora_radio backends do.
 * The declared rate is snapped to the nearest whole multiple of ``bw_hz``
 * within a small clock tolerance; a rate further off is rejected.  One
 * sample per chip is supported (D7).
 * A header that declares the CRC absent is accepted only when
 * ``params->allow_crc_off`` is set; the result then has ``has_crc`` false and
 * ``crc_ok`` false, meaning unverified (D10).
 *
 * ``rf_hz`` is the RF carrier the capture was tuned to, in Hz.  It relates the
 * carrier offset to the clock offset.  It must be nonzero.
 *
 * The decoder reuses one scratch set and one anti-alias kernel per calling
 * thread.  The scratch set holds FFT plans and chirp tables, about 1 MB at
 * SF12.  It stays allocated until the thread calls
 * lora_thread_cache_release(); it is not freed when the thread exits.
 * Independent calls on different threads do not share mutable state.  A
 * nested call on the same thread gets separate scratch instead of borrowing
 * the outer call's cache.
 * The opaque streaming detector and decoder handles are single-threaded; do
 * not share one handle between threads.  The profiling counters
 * (LIBLORA_PROFILE builds) are process-global and not thread-safe; one decode
 * worker thread is safe to profile, concurrent ones race.
 *
 * ``re``/``im`` are borrowed for the call only.  ``out`` is written on
 * success.  ``det`` is borrowed. */
int lora_decode_window(const float *re, const float *im, size_t n_samples,
                       const lora_detection_t *det, const lora_params_t *params,
                       uint32_t fs, uint32_t rf_hz, lora_decode_result_t *out);

/* Free the calling thread's cached decode scratch.  A thread that decoded
 * should call it before it exits, or the cache leaks.  The next decode on the
 * thread rebuilds the cache, so calling it early only costs time.  Safe to
 * call when nothing is cached. */
void lora_thread_cache_release(void);

/* Acquisition: detect candidate windows on the unmodified samples, then decode
 * every candidate with at most two attempts (D8), collecting each decoded
 * packet.  No clock ladder and no vote.  Two decodes whose ends lie within one
 * symbol are the same packet found by two detections; the first is kept.
 *
 * ``re``/``im`` hold ``n_samples`` complex samples at rate ``fs``.  ``params``
 * supplies sf/bw/cr (the CR is forced).  A CRC-off frame is accepted only when
 * ``params->allow_crc_off`` is set (D10).  ``fs`` must be a whole multiple of
 * ``bw_hz``, within the clock-snap tolerance, so one symbol is an integer
 * number of samples (decisions.md D2).
 *
 * ``rf_hz`` is the RF carrier the capture was tuned to, in Hz.  It relates the
 * carrier offset to the clock offset.  It must be nonzero.
 *
 * Writes at most ``max_out`` packets to ``out``, in time order, and returns
 * the number written (0 if no packet decoded), LORA_ERR_INVAL, or
 * LORA_ERR_NOMEM. */
int lora_decode_iq(const float *re, const float *im, size_t n_samples,
                   const lora_params_t *params, uint32_t fs, uint32_t rf_hz,
                   lora_decode_result_t *out, size_t max_out);

/* ── Streaming detector ─────────────────────────────────────────────── */

/** Opaque streaming detector state. */
typedef struct lora_stream_detect lora_stream_detect_t;

/**
 * Allocate a streaming detector for a single LoRa configuration.
 *
 * Measures the noise floor from the first `cal_slots` symbol-slots of IQ
 * pushed via lora_stream_detect_push(), then begins detection.  Detections
 * are retrieved via lora_stream_detect_pop().
 *
 * @param params   LoRa parameters (sf, bw_hz, cr, allow_crc_off).
 * @param fs       Sample rate in Hz (must be near a whole multiple of
 *                 bw_hz; snapped within the clock tolerance).
 * @param cal_slots Number of symbol-slots for noise-floor calibration
 *                  (0 = use default ~80).
 * The returned handle is owned by the caller, owns all of its buffers, and is
 * single-threaded.  Independent detectors share no mutable state.  Free it
 * with lora_stream_detect_free().
 *
 * @return Allocated detector, or NULL on invalid params / alloc failure.
 */
lora_stream_detect_t *lora_stream_detect_new(
    const lora_params_t *params, uint32_t fs, unsigned cal_slots);

/**
 * Push IQ samples into the streaming detector.
 *
 * Samples are split-complex float at the configured sample rate.
 * Internally decimated and buffered.  May trigger zero or more detections.
 * Detections become ready when the push returns.
 *
 * The ring holds one worst-case window plus calibration and any history
 * reserved with lora_stream_detect_reserve_history().  A single push longer
 * than that can lose a detection that completed inside it.  Push in chunks,
 * as the radio backends do.  At most eight pending and eight ready
 * detections are held; excess detections are dropped.
 *
 * @return LORA_OK, or LORA_ERR_INVAL.
 */
int lora_stream_detect_push(lora_stream_detect_t *sd,
                            const float *re, const float *im, size_t n);

/**
 * Pop the next detection, if any.
 *
 * The detection's window_start / window_end / coarse are absolute indices in
 * the decimated stream, counted from the first push.  Call
 * lora_stream_detect_window() to extract the samples.
 *
 * @param det  Output detection (written only if a detection is available).
 * @return 1 if a detection was popped, 0 if none was ready, or
 *         LORA_ERR_INVAL.
 */
int lora_stream_detect_pop(lora_stream_detect_t *sd, lora_detection_t *det);

/**
 * Extract the IQ window for a popped detection into caller-owned buffers.
 *
 * The window is at the decimated sample rate (fs / decim).  Size both buffers
 * with lora_stream_detect_max_window(); a buffer sized from the LoRa
 * parameters alone will be too small and this call will overrun it.
 *
 * @return Sample count written, LORA_ERR_INVAL, or LORA_ERR_OVERRUN when the
 *         ring has already overwritten the window.
 */
int lora_stream_detect_window(const lora_stream_detect_t *sd,
                              const lora_detection_t *det,
                              float *re, float *im);

/* One contiguous span of a window inside the detector ring.  A circular ring
 * splits a window into at most two spans. */
typedef struct {
    const float *re;
    const float *im;
    size_t n;
} lora_window_segment_t;

typedef struct {
    lora_window_segment_t seg[2];
    size_t n_segments;
} lora_window_view_t;

/**
 * View the IQ window for a popped detection in place, without copying.
 *
 * The returned buffers are borrowed from the detector ring.  They stay valid
 * while the detector head advances by less than lora_stream_detect_view_margin()
 * samples; pushing past that overwrites the window.  The view must be taken on
 * the thread that owns the detector.  Another thread may read the buffers only
 * while the margin holds and the owner does not free or reconfigure the
 * detector.
 *
 * @return LORA_OK, LORA_ERR_INVAL, or LORA_ERR_OVERRUN when the window is
 *         already overwritten.
 */
int lora_stream_detect_window_view(const lora_stream_detect_t *sd,
                                   const lora_detection_t *det,
                                   lora_window_view_t *out);

/**
 * Samples that can still be pushed before the detection window is overwritten.
 *
 * @return Sample count; 0 when invalid or already overwritten.
 */
size_t lora_stream_detect_view_margin(const lora_stream_detect_t *sd,
                                      const lora_detection_t *det);

/**
 * Largest window this detector can ever emit, in decimated samples.
 *
 * Allocate the lora_stream_detect_window() buffers to this size.  The bound
 * depends on margins the detector keeps private, so a caller cannot derive it
 * from the LoRa parameters alone.  Ask for it rather than recomputing it.
 *
 * @return Sample count, or 0 if `sd` is NULL.
 */
size_t lora_stream_detect_max_window(const lora_stream_detect_t *sd);

/**
 * Absolute write cursor, in decimated samples.
 *
 * This is the number of centred samples written to the ring.  The band-edge
 * filter delays its output by half its length (15 raw samples), so the cursor
 * trails the number of samples pushed by that group delay.  Two calls bracket
 * a span of ring history; pass the older value to a detection's window_start
 * and the newer value to its window_end to extract it.
 *
 * @return Decimated sample count, or 0 if `sd` is NULL.
 */
uint64_t lora_stream_detect_head(const lora_stream_detect_t *sd);

/**
 * Number of detections emitted but not yet popped.
 *
 * Counts both candidates still collecting tail samples and candidates ready
 * in the pop queue.  A caller that expects a packet can use it to tell a
 * detector miss (zero) from a decode failure (a candidate exists or existed).
 *
 * @return Detection count, or 0 if `sd` is NULL.
 */
size_t lora_stream_detect_queued(const lora_stream_detect_t *sd);

/**
 * Reserve extra ring history, in decimated samples.
 *
 * Must be called before any samples are pushed.  The default ring holds just
 * enough for one detection window; a caller that needs to look back past that
 * window (for example, a failure dump armed before the packet arrived) asks
 * for the extra history here.
 *
 * @return LORA_OK, LORA_ERR_INVAL for NULL or a detector that has already
 *         pushed samples (even a partial slot), or LORA_ERR_NOMEM.
 */
int lora_stream_detect_reserve_history(lora_stream_detect_t *sd, size_t samples);

/** Free a streaming detector. */
void lora_stream_detect_free(lora_stream_detect_t *sd);

/** Query the decimated sample rate (for passing to lora_decode_window). */
uint32_t lora_stream_detect_fs(const lora_stream_detect_t *sd);

/** Returns true once the calibration phase is complete. */
bool lora_stream_detect_calibrated(const lora_stream_detect_t *sd);

#ifdef __cplusplus
}
#endif

#endif /* LIBLORA_ACQUIRE_H */
