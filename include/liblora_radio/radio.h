#ifndef LIBLORA_RADIO_H
#define LIBLORA_RADIO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "liblora/common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes.  Every failure is negative. */
enum {
    LORA_RADIO_OK = 0,
    LORA_RADIO_ERR_INVAL = -1,
    LORA_RADIO_ERR_NOMEM = -2,
    LORA_RADIO_ERR_CAPABILITY = -3,
    LORA_RADIO_ERR_STATE = -4,
};

/* Threading and ownership contract.
 *
 * A device owns its channels and its RX/TX event queues.  Operations on one
 * device (including opening or closing one of its channels) are single-threaded
 * and require external synchronization if shared.  Independent devices may run
 * on separate threads.  The underlying PHY library keeps per-thread scratch
 * caches (see liblora.h), so channels on different devices do not contend.
 * FFTW plan creation and destruction are serialized process-wide; executing a
 * plan takes no lock.
 *
 * Event payloads are copied into the caller's event struct.  TX requests copy
 * the payload at submit time; the caller may release it immediately.  The
 * ``user`` pointer is returned unmodified in the TX completion and is never
 * dereferenced by the library.
 *
 * An RX event's channel handle is valid until that channel is closed or
 * reconfigured.  Closing a channel drops any of its queued events.  Closing a
 * device releases all of its channels and discards queued events.
 */

typedef struct lora_radio_device lora_radio_device_t;
typedef struct lora_radio_rx lora_radio_rx_t;

/* Front-end configuration.  The LO is the device's synthesizer frequency;
 * channels and transmit items carry offsets relative to it. */
typedef struct {
    uint32_t sample_rate_hz; /* device IQ rate; positive */
    uint64_t lo_hz;          /* local oscillator in Hz */
    uint32_t analog_bw_hz;   /* analog front-end bandwidth in Hz; positive */
    float rx_gain_db;        /* receive gain in dB */
    float tx_power_dbm;      /* nominal transmit power in dBm */
} lora_radio_device_config_t;

typedef struct {
    uint32_t max_rx_channels;
    uint32_t max_tx_lanes;
    bool concurrent_rx_tx;
} lora_radio_capabilities_t;

/* One receive channel.  ``phy`` carries SF/BW/CR, sync set, and receive
 * parameters.  The channel centre is the device LO plus ``center_offset_hz``.
 * ``stream_rate_hz`` is the IQ rate delivered to the decoder; it must be an
 * integer multiple of the channel bandwidth and need not equal the device
 * sample rate.  ``calibration_slots`` is passed to the streaming detector
 * (0 selects the library default). */
typedef struct {
    lora_params_t phy;
    int64_t center_offset_hz;
    uint32_t stream_rate_hz;
    unsigned calibration_slots;
} lora_radio_channel_config_t;

/* Receiver detector state for carrier-sense and calibration checks.  ``queued``
 * counts detections the detector has emitted or is still collecting, plus
 * windows the decode worker has pending or in flight; ``busy`` is true while
 * any are pending or ready (``queued > 0``).  ``detections`` counts detection
 * windows the backend has popped from the streaming detector.
 * ``dropped_windows`` counts detections the decode worker discarded because
 * its bounded queue was full or its window was overwritten before extraction,
 * plus inline window-extraction failures and inline decode errors.  A window
 * that simply does not decode is not a drop.  The streaming
 * detector's own pending and ready queues are also bounded and can drop before
 * a pop; those drops are not counted here.  The Pluto backend
 * restarts RX around each TX and resets ``overruns`` there; ``detections``
 * and ``dropped_windows`` persist across those restarts and reset when the
 * channel is reconfigured with ``lora_radio_rx_reconfigure``.
 * ``backlog_samples`` is the unread sample count in the backend ring; it
 * grows while the receiver falls behind real time.  ``overruns`` counts
 * times the reader fell a full ring behind and resynced, dropping the
 * overwritten samples.  Loopback backends report zero for the four counters
 * (``detections``, ``dropped_windows``, ``backlog_samples``, ``overruns``). */
typedef struct {
    bool calibrated;
    bool busy;
    size_t queued;
    uint64_t detections;
    uint64_t dropped_windows;
    uint64_t backlog_samples;
    uint64_t overruns;
} lora_radio_rx_status_t;

/* One decoded packet.  ``sample`` is the packet-end sample index since the
 * current RX start; a TX-triggered RX restart resets it to zero.  ``time_ns``
 * is the device monotonic clock at that point.
 * ``freq_offset_hz`` is the received carrier offset from the channel centre.
 * ``snr_db`` is the decoder's in-band SNR estimate.  ``rssi_db`` is the mean
 * frame input power in dB relative to unit sample amplitude (not dBm; a
 * front-end gain calibration is needed for an absolute level). */
typedef struct {
    lora_radio_rx_t *channel;
    uint8_t payload[LORA_PAYLOAD_MAX];
    size_t payload_len;
    uint8_t cr;
    bool has_crc;
    bool crc_ok;
    uint8_t sync_word;
    int preamble_len;
    uint64_t sample;
    uint64_t time_ns;
    float freq_offset_hz;
    float snr_db;
    float rssi_db;
} lora_radio_rx_event_t;

/* One scheduled transmit item.  ``lane`` selects a transmit path.
 * ``center_offset_hz`` is the transmit centre relative to the device LO.
 * ``gain_db`` scales the item relative to the device's nominal power.
 * ``start_sample`` is the earliest device sample to start, where 0 requests
 * the next available sample; items on one lane are serialized. */
typedef struct {
    uint32_t lane;
    int64_t center_offset_hz;
    lora_params_t phy;
    float gain_db;
    uint64_t start_sample;
    const uint8_t *payload;
    size_t payload_len;
    void *user;
} lora_radio_tx_request_t;

/* Completion for one submitted item.  ``status`` is 0 when sent or negative on
 * failure.  ``start_sample`` and ``end_sample`` are the scheduled device
 * sample window; loopback reports the exact virtual-clock window, hardware
 * backends report the window they scheduled. */
typedef struct {
    uint32_t id;
    uint32_t lane;
    void *user;
    int status;
    uint64_t start_sample;
    uint64_t end_sample;
} lora_radio_tx_completion_t;

/* Pluto/styx backend options.  ``settle_ms`` is the retune settle wait used
 * after frequency changes and around TX; 0 uses the backend default (200 ms).
 * ``skip_decode`` runs the streaming detector and pops its detections without
 * extracting windows or decoding, for detector-only load measurements.
 *
 * Decoding runs on a worker thread when CPU1 is online, falling back to the
 * caller's thread otherwise.  A worker thread creation failure fails channel
 * open or reconfiguration.  ``decode_inline`` forces the caller's thread.
 * When ``pin_decode_cpu`` is true, ``decode_cpu`` names the CPU to pin the
 * worker to (0 is valid).  When it is false (the default) the worker is
 * unpinned. */
typedef struct {
    unsigned settle_ms;
    bool skip_decode;
    bool decode_inline;
    bool pin_decode_cpu;
    int decode_cpu;
} lora_radio_pluto_options_t;

/* Open a single-channel half-duplex Pluto device through the on-device Styx
 * HAL and DDR DMA engines.  This backend is available only on a Pluto/styx
 * build; on other builds it returns NULL.  The device config's analog_bw_hz
 * sets the RX and TX analog filters, and rx_gain_db selects manual gain (AGC
 * off).  Transmit power maps to AD9361 attenuation against a nominal 10 dBm
 * full-gain reference, clamped to the gain range:
 * atten = clamp(10 - tx_power_dbm - item.gain_db, 0, 89.75).
 * Each channel's stream_rate_hz must divide the device sample rate.  TX
 * serializes against RX: the backend stops the receiver around each
 * transmission and restarts it afterward.  Returned device is freed with
 * lora_radio_close(). */
lora_radio_device_t *lora_radio_pluto_open(
    const lora_radio_device_config_t *cfg,
    const lora_radio_pluto_options_t *options);

/* Loopback backend options.  A NULL pointer or an all-zero struct selects the
 * defaults: one RX channel, one TX lane, concurrent RX/TX (the loopback is
 * a wired full-duplex channel), and inline decode.  Set concurrent_rx_tx false
 * to model a half-duplex front end that does not hear its own transmission.
 * Because false is also the zero value of a bool, the two capacity fields must
 * be non-zero for an explicit concurrent_rx_tx false to be honoured.  Set
 * threaded true to decode on a worker thread, as the Pluto backend does; the
 * caller services it through poll_rx(), rx_wait(), and loopback_advance(). */
typedef struct {
    uint32_t max_rx_channels;
    uint32_t max_tx_lanes;
    bool concurrent_rx_tx;
    bool threaded;
} lora_radio_loopback_options_t;

/* Open a host-testable loopback device.  The backend synthesizes scheduled TX
 * frames into its open RX channels on a virtual device clock advanced by
 * lora_radio_loopback_advance().  Returned device is freed with
 * lora_radio_close(). */
lora_radio_device_t *lora_radio_loopback_open(
    const lora_radio_device_config_t *cfg,
    const lora_radio_loopback_options_t *options);

void lora_radio_close(lora_radio_device_t *dev);

/* Read back the current front-end configuration. */
int lora_radio_get_config(const lora_radio_device_t *dev,
                          lora_radio_device_config_t *out);

int lora_radio_get_capabilities(const lora_radio_device_t *dev,
                                lora_radio_capabilities_t *out);

/* Update the front-end configuration at runtime.  The backend may reject a
 * change to the sample rate or analog bandwidth while channels are open, and
 * returns LORA_RADIO_ERR_STATE while any TX item is still queued. */
int lora_radio_reconfigure(lora_radio_device_t *dev,
                           const lora_radio_device_config_t *cfg);

/* Open, close, or reconfigure a receive channel.  A new channel is allocated
 * and owned by the device until lora_radio_rx_close().  Reconfiguring a channel
 * restarts its streaming detector and drops its queued events.  If
 * reconfiguration fails, the Pluto backend leaves the channel stopped until it
 * is reconfigured again or closed. */
int lora_radio_rx_open(lora_radio_device_t *dev,
                       const lora_radio_channel_config_t *cfg,
                       lora_radio_rx_t **out);
void lora_radio_rx_close(lora_radio_rx_t *rx);
int lora_radio_rx_reconfigure(lora_radio_rx_t *rx,
                              const lora_radio_channel_config_t *cfg);

/* Pop one RX event.  Returns 1 when an event was written, 0 when none is
 * queued, negative on error.  This call does not service due scheduled TX
 * items; use lora_radio_rx_wait() or lora_radio_poll_tx() for that. */
int lora_radio_poll_rx(lora_radio_device_t *dev, lora_radio_rx_event_t *out);

/* Wait up to ``timeout_ms`` for an RX event, servicing the backend while
 * waiting.  Returns 1 when an event was written, 0 on timeout, negative on
 * error.  A loopback device does not advance its virtual clock here.  An
 * inline loopback returns immediately (0 or an already-queued event); a
 * threaded loopback services its decode worker and waits up to the timeout
 * for an event.  A negative timeout waits indefinitely. */
int lora_radio_rx_wait(lora_radio_device_t *dev, int timeout_ms,
                       lora_radio_rx_event_t *out);

/* Read the channel's detector state.  Returns 0 on success, negative on
 * invalid arguments. */
int lora_radio_get_rx_status(const lora_radio_rx_t *rx,
                             lora_radio_rx_status_t *out);

/* Submit a scheduled transmit item.  On success writes its completion id and
 * returns 0.  The request payload is copied before this call returns. */
int lora_radio_tx_submit(lora_radio_device_t *dev,
                         const lora_radio_tx_request_t *req,
                         uint32_t *id);

/* Pop one TX completion.  Returns 1 when a completion was written, 0 when none
 * is queued, negative on error.  A hardware backend may service a due
 * scheduled item before returning, so this call can block for one frame. */
int lora_radio_poll_tx(lora_radio_device_t *dev,
                       lora_radio_tx_completion_t *out);

/* Blocking single-frame helper: submit request, wait for its completion, and
 * return the completion status. */
int lora_radio_tx_frame(lora_radio_device_t *dev,
                        const lora_radio_tx_request_t *req);

/* Advance the loopback backend's virtual device clock by ``device_samples``
 * at the configured device sample rate.  This delivers scheduled TX frames and
 * idle silence to open RX channels.  A threaded loopback also services its
 * decode worker and may wait for an in-flight window copy.  On non-loopback
 * devices it returns LORA_RADIO_ERR_CAPABILITY. */
int lora_radio_loopback_advance(lora_radio_device_t *dev,
                                uint64_t device_samples);

#ifdef __cplusplus
}
#endif

#endif /* LIBLORA_RADIO_H */
