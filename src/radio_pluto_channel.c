/* radio_pluto_channel.c -- HAL-free channel engine for the Pluto backend:
 * channel-offset rotation, anti-alias decimation, the streaming detector
 * feed, and the decode worker. */

#include "radio_pluto_internal.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static uint64_t pl_gcd(uint64_t a, uint64_t b) {
    while (b != 0) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/* ── Channel converter: anti-alias decimation and channel offset ───── */

static void pl_design_fir(float *h, uint32_t decim) {
    const double fc = 0.45 / (double)decim;
    const int half = PL_FIR_TAPS / 2;
    double sum = 0.0;
    for (int i = 0; i < PL_FIR_TAPS; i++) {
        const double n = (double)(i - half);
        double sinc;
        if (fabs(n) < 1e-12)
            sinc = 2.0 * fc;
        else
            sinc = sin(2.0 * M_PI * fc * n) / (M_PI * n);
        const double w = 0.54
            - 0.46 * cos(2.0 * M_PI * (double)i / (double)(PL_FIR_TAPS - 1));
        h[i] = (float)(sinc * w);
        sum += h[i];
    }
    if (sum != 0.0) {
        const float inv = (float)(1.0 / sum);
        for (int i = 0; i < PL_FIR_TAPS; i++)
            h[i] *= inv;
    }
}

static int pl_rotation_init(pl_channel_t *ch, uint32_t dev_fs) {
    const int64_t off = ch->cfg.center_offset_hz;
    if (off == 0)
        return LORA_RADIO_OK;
    const uint64_t mag = (off < 0)
        ? (uint64_t)(-(off + 1)) + 1u : (uint64_t)off;
    const uint64_t period = (uint64_t)dev_fs / pl_gcd(mag, dev_fs);
    if (period <= PL_ROT_TABLE_MAX) {
        /* Four extra entries let an unaligned four-float load run past the
         * period without a wrap branch. */
        const size_t table_len = (size_t)period + 4;
        ch->rot_cos = malloc(table_len * sizeof(float));
        ch->rot_sin = malloc(table_len * sizeof(float));
        if (!ch->rot_cos || !ch->rot_sin)
            return LORA_RADIO_ERR_NOMEM;
        for (size_t k = 0; k < table_len; k++) {
            const double ph = -2.0 * M_PI * (double)off
                              * (double)(k % (size_t)period)
                              / (double)dev_fs;
            ch->rot_cos[k] = (float)cos(ph);
            ch->rot_sin[k] = (float)sin(ph);
        }
        ch->rot_table = true;
        ch->rot_period = (size_t)period;
        ch->rot_pos = 0;
    } else {
        ch->rot_table = false;
        ch->rot_period = (size_t)period;
        ch->rot_pos = 0;
        ch->rot_step = -2.0 * M_PI * (double)off / (double)dev_fs;
        const double sr = cos(ch->rot_step);
        const double si = sin(ch->rot_step);
        ch->rot_step_re = (float)sr;
        ch->rot_step_im = (float)si;
        ch->rot_cur_re = 1.0f;
        ch->rot_cur_im = 0.0f;
    }
    return LORA_RADIO_OK;
}

/* Rotate the channel offset to DC at the device rate, then low-pass and
 * decimate to the channel stream rate.  Mixing after decimation would fold
 * an offset outside the channel's own Nyquist band before the filter sees it.
 *
 * A zero offset at the channel rate is the identity: the detector reads the
 * caller's chunk directly instead of copying it into the channel buffer. */
size_t lora__pl_convert(pl_channel_t *ch, const float *in_re,
                        const float *in_im, size_t ns,
                        const float **out_re, const float **out_im) {
    if (ch->cfg.center_offset_hz == 0 && ch->decim == 1) {
        *out_re = in_re;
        *out_im = in_im;
        return ns;
    }
    float *dst_re = ch->ch_re;
    float *dst_im = ch->ch_im;
#if defined(__ARM_NEON)
    /* BW500 has no valid decimation at 2.5 MSPS, so it reaches here at full
     * rate; rotate four samples per step. */
    if (ch->decim == 1 && ch->cfg.center_offset_hz != 0
        && ch->rot_table && ch->rot_period >= 4) {
        size_t i = 0, out = 0;
        const size_t period = ch->rot_period;
        const size_t n4 = ns - (ns % 4);
        size_t rp = ch->rot_pos;
        for (; i < n4; i += 4) {
            const float32x4_t xr = vld1q_f32(in_re + i);
            const float32x4_t xi = vld1q_f32(in_im + i);
            const float32x4_t c = vld1q_f32(ch->rot_cos + rp);
            const float32x4_t s = vld1q_f32(ch->rot_sin + rp);
            const float32x4_t rr = vmlsq_f32(vmulq_f32(xr, c), xi, s);
            const float32x4_t ri = vmlaq_f32(vmulq_f32(xr, s), xi, c);
            vst1q_f32(dst_re + out, rr);
            vst1q_f32(dst_im + out, ri);
            out += 4;
            rp += 4;
            if (rp >= period)
                rp -= period;
        }
        for (; i < ns; i++) {
            const float c = ch->rot_cos[rp];
            const float s = ch->rot_sin[rp];
            const float xr = in_re[i], xi = in_im[i];
            dst_re[out] = xr * c - xi * s;
            dst_im[out] = xr * s + xi * c;
            out++;
            if (++rp == period)
                rp = 0;
        }
        ch->rot_pos = rp;
        *out_re = dst_re;
        *out_im = dst_im;
        return out;
    }
#endif
    size_t out = 0;
    const bool rotate = ch->cfg.center_offset_hz != 0;
    for (size_t i = 0; i < ns; i++) {
        float xr = in_re[i];
        float xi = in_im[i];
        if (rotate) {
            float c, s;
            if (ch->rot_table) {
                c = ch->rot_cos[ch->rot_pos];
                s = ch->rot_sin[ch->rot_pos];
                if (++ch->rot_pos == ch->rot_period)
                    ch->rot_pos = 0;
            } else {
                c = ch->rot_cur_re;
                s = ch->rot_cur_im;
                float nr = ch->rot_cur_re * ch->rot_step_re
                           - ch->rot_cur_im * ch->rot_step_im;
                float ni = ch->rot_cur_re * ch->rot_step_im
                           + ch->rot_cur_im * ch->rot_step_re;
                if (++ch->rot_pos == ch->rot_period) {
                    ch->rot_pos = 0;
                    nr = 1.0f;
                    ni = 0.0f;
                } else if ((ch->rot_pos & 255u) == 0) {
                    const double ph = remainder(ch->rot_step
                                                * (double)ch->rot_pos,
                                                2.0 * M_PI);
                    nr = (float)cos(ph);
                    ni = (float)sin(ph);
                }
                ch->rot_cur_re = nr;
                ch->rot_cur_im = ni;
            }
            const float rx = xr * c - xi * s;
            const float ix = xr * s + xi * c;
            xr = rx;
            xi = ix;
        }
        if (ch->decim == 1) {
            dst_re[out] = xr;
            dst_im[out] = xi;
            out++;
            continue;
        }
        const size_t push = ch->ring_pos;
        ch->ring_re[push] = xr;
        ch->ring_im[push] = xi;
        ch->ring_pos = push + 1;
        if (ch->ring_pos == PL_FIR_TAPS)
            ch->ring_pos = 0;
        if (++ch->in_count < ch->decim)
            continue;
        ch->in_count = 0;
        float sr = 0.0f, si = 0.0f;
        size_t idx = push;
        for (int j = 0; j < PL_FIR_TAPS; j++) {
            sr += ch->fir[j] * ch->ring_re[idx];
            si += ch->fir[j] * ch->ring_im[idx];
            idx = (idx == 0) ? PL_FIR_TAPS - 1 : idx - 1;
        }
        dst_re[out] = sr;
        dst_im[out] = si;
        out++;
    }
    *out_re = dst_re;
    *out_im = dst_im;
    return out;
}

static int pl_prepare(void *ctx, const lora_detection_t *det,
                      lora__worker_job_t *job) {
    pl_channel_t *ch = ctx;
    lora_window_view_t view;
    if (lora_stream_detect_window_view(ch->sd, det, &view) != 0)
        return -1;
    job->view = view;
    job->phy = ch->cfg.phy;
    job->fs_dec = ch->fs_dec;
    job->rf_hz = ch->rf_hz;
    return 0;
}

int lora__pl_channel_reset_dsp(pl_channel_t *ch) {
    /* The worker may still be copying out of the detector ring or decoding in
     * the window buffer.  Wait for both to finish: the ring is replaced here
     * and the window buffer may be reallocated; the worker holds a pointer to
     * neither once both flags clear.  A result already in the worker is a
     * value copy and is still collected later. */
    lora__worker_quiesce(&ch->worker);
    /* Drop the old detector before allocating its replacement: at SF12 the
     * ring is tens of MB and the Pluto cannot hold two at once.  On failure
     * ch->sd stays NULL and the channel remains stopped until the next reset
     * or close. */
    lora_stream_detect_free(ch->sd);
    ch->sd = NULL;
    lora_stream_detect_t *sd = lora_stream_detect_new(
        &ch->cfg.phy, ch->fs_ch, ch->cfg.calibration_slots);
    if (!sd)
        return LORA_RADIO_ERR_NOMEM;
    const uint32_t fs_dec = lora_stream_detect_fs(sd);
    if (fs_dec == 0 || ch->fs_ch % fs_dec != 0) {
        lora_stream_detect_free(sd);
        return LORA_RADIO_ERR_INVAL;
    }
    const size_t win_cap = lora_stream_detect_max_window(sd);
    const int rrc = lora__worker_resize(&ch->worker, win_cap);
    if (rrc != LORA_RADIO_OK) {
        lora_stream_detect_free(sd);
        return rrc;
    }
    ch->sd = sd;
    ch->fs_dec = fs_dec;
    ch->det_decim = ch->fs_ch / fs_dec;
    ch->gate.have_end = false;
    memset(ch->ring_re, 0, sizeof ch->ring_re);
    memset(ch->ring_im, 0, sizeof ch->ring_im);
    ch->ring_pos = 0;
    ch->in_count = 0;
    ch->rot_pos = 0;
    if (!ch->rot_table) {
        ch->rot_cur_re = 1.0f;
        ch->rot_cur_im = 0.0f;
    }
    return LORA_RADIO_OK;
}

void lora__pl_channel_release(pl_channel_t *ch) {
    if (!ch)
        return;
    lora__worker_release(&ch->worker);
    lora_stream_detect_free(ch->sd);
    free(ch->rot_cos);
    free(ch->rot_sin);
    free(ch->ch_re);
    free(ch->ch_im);
    memset(ch, 0, sizeof(*ch));
}

int lora__pl_channel_init(pl_channel_t *ch,
                           const lora_radio_channel_config_t *cfg,
                           uint64_t rf_hz, uint32_t dev_fs) {
    memset(ch, 0, sizeof(*ch));
    ch->cfg = *cfg;
    ch->rf_hz = rf_hz;
    ch->fs_ch = cfg->stream_rate_hz;
    if (ch->fs_ch == 0 || dev_fs % ch->fs_ch != 0)
        return LORA_RADIO_ERR_CAPABILITY;
    ch->decim = dev_fs / ch->fs_ch;
    if (ch->decim > 1)
        pl_design_fir(ch->fir, ch->decim);
    lora__worker_init(&ch->worker, pl_prepare, ch);

    ch->ch_re = malloc(PL_CHUNK * sizeof(float));
    ch->ch_im = malloc(PL_CHUNK * sizeof(float));
    if (!ch->ch_re || !ch->ch_im) {
        lora__pl_channel_release(ch);
        return LORA_RADIO_ERR_NOMEM;
    }
    const int rc = pl_rotation_init(ch, dev_fs);
    if (rc != LORA_RADIO_OK) {
        lora__pl_channel_release(ch);
        return rc;
    }
    const int drc = lora__pl_channel_reset_dsp(ch);
    if (drc != LORA_RADIO_OK) {
        lora__pl_channel_release(ch);
        return drc;
    }
    return LORA_RADIO_OK;
}

/* ── Decode worker ─────────────────────────────────────────────────── */

static bool pl_cpu_list_has(const char *s, int cpu) {
    const char *p = s;
    while (*p && *p != '\n') {
        if (*p < '0' || *p > '9')
            return false;
        char *end = NULL;
        const long first = strtol(p, &end, 10);
        long last = first;
        p = end;
        if (*p == '-') {
            p++;
            if (*p < '0' || *p > '9')
                return false;
            last = strtol(p, &end, 10);
            p = end;
        }
        if (cpu >= first && cpu <= last)
            return true;
        if (*p == ',') {
            p++;
            continue;
        }
        if (*p == '\0' || *p == '\n')
            return false;
        return false;
    }
    return false;
}

static bool pl_cpu_online(int cpu) {
    if (cpu < 0)
        return false;
    char path[64];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/online", cpu);
    FILE *f = fopen(path, "r");
    if (f) {
        int online = 0;
        const bool read = fscanf(f, "%d", &online) == 1;
        fclose(f);
        return read && online != 0;
    }
    f = fopen("/sys/devices/system/cpu/online", "r");
    if (f) {
        char buf[256];
        const size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        buf[n] = '\0';
        return pl_cpu_list_has(buf, cpu);
    }
    const long online = sysconf(_SC_NPROCESSORS_ONLN);
    return online > 0 && cpu < online;
}

int lora__pl_worker_start(pl_channel_t *ch, bool decode_inline,
                           bool pin_cpu, int decode_cpu) {
    if (decode_inline || !pl_cpu_online(1))
        return LORA_RADIO_OK;
    return lora__worker_start(&ch->worker, pin_cpu, decode_cpu);
}

void lora__pl_worker_stop(pl_channel_t *ch) {
    lora__worker_stop(&ch->worker);
}

static void pl_time_base_now(const pl_channel_t *ch, pl_time_base_t *tb) {
    tb->t_origin_ns = ch->t_origin_ns;
    tb->fs_ch = ch->fs_ch;
    tb->fs_dec = ch->fs_dec;
    tb->det_decim = ch->det_decim;
}

static int pl_emit_result(lora_radio_device_t *dev, lora_radio_rx_t *rx,
                          pl_channel_t *ch, const lora_decode_result_t *res,
                          uint64_t abs_window_start,
                          const pl_time_base_t *tb) {
    pl_device_t *d = dev->state;
    const uint64_t abs_dec_end = abs_window_start + (uint64_t)res->end;
    const uint64_t sps = (uint64_t)(1u << ch->cfg.phy.sf)
                       * (tb->fs_dec / ch->cfg.phy.bw_hz);
    if (!lora__radio_packet_accept(&ch->gate, abs_dec_end, sps))
        return LORA_RADIO_OK;
    lora_radio_rx_event_t ev;
    memset(&ev, 0, sizeof ev);
    ev.channel = rx;
    memcpy(ev.payload, res->payload, res->payload_len);
    ev.payload_len = res->payload_len;
    ev.cr = res->cr;
    ev.has_crc = res->has_crc;
    ev.crc_ok = res->crc_ok;
    ev.sync_word = res->sync_word;
    ev.preamble_len = res->preamble_len;
    ev.sample = abs_dec_end * tb->det_decim;
    ev.time_ns = tb->t_origin_ns + lora__radio_samples_to_ns(ev.sample, tb->fs_ch);
    ev.freq_offset_hz = res->freq_offset_hz;
    ev.snr_db = res->snr_db;
    ev.rssi_db = res->rssi_db;
    return lora__radio_rxq_push(&d->rxq, &ev);
}

int lora__pl_worker_service(lora_radio_device_t *dev, lora_radio_rx_t *rx,
                             pl_channel_t *ch) {
    if (!ch->worker.started)
        return LORA_RADIO_OK;
    lora__worker_result_t wr;
    const int got = lora__worker_collect(&ch->worker, &wr);
    if (got < 0)
        return got;
    if (got == 1 && wr.rc == 0) {
        const int erc = pl_emit_result(dev, rx, ch, &wr.res,
                                       wr.det.window_start, &wr.tb);
        if (erc != LORA_RADIO_OK)
            return erc;
    }
    return lora__worker_kick(&ch->worker);
}

int lora__pl_worker_drain(lora_radio_device_t *dev, lora_radio_rx_t *rx,
                           pl_channel_t *ch) {
    if (!ch->worker.started)
        return LORA_RADIO_OK;
    for (;;) {
        const int rc = lora__pl_worker_service(dev, rx, ch);
        if (rc != LORA_RADIO_OK)
            return rc;
        if (lora__worker_idle(&ch->worker))
            return LORA_RADIO_OK;
        usleep(200);
    }
}

/* ── RX processing ─────────────────────────────────────────────────── */

int lora__pl_process_chunk(lora_radio_device_t *dev, lora_radio_rx_t *rx,
                            pl_channel_t *ch, const float *in_re,
                            const float *in_im, size_t ns) {
    pl_device_t *d = dev->state;
    const int svc = lora__pl_worker_service(dev, rx, ch);
    if (svc != LORA_RADIO_OK)
        return svc;
    const float *ch_re = NULL, *ch_im = NULL;
    const size_t n_ch = lora__pl_convert(ch, in_re, in_im, ns, &ch_re, &ch_im);
    if (n_ch == 0)
        return LORA_RADIO_OK;
    lora__worker_wait_margin(&ch->worker, ch->sd, n_ch);
    if (lora_stream_detect_push(ch->sd, ch_re, ch_im, n_ch) != 0)
        return LORA_RADIO_ERR_STATE;

    lora_detection_t det;
    int pop;
    while ((pop = lora_stream_detect_pop(ch->sd, &det)) == 1) {
        if (det.coarse < det.window_start)
            continue;
        ch->detections++;
        if (d->skip_decode)
            continue;
        if (ch->worker.started) {
            pl_time_base_t tb;
            pl_time_base_now(ch, &tb);
            const int erc = lora__worker_enqueue(&ch->worker, &det, &tb);
            if (erc != LORA_RADIO_OK)
                return erc;
            continue;
        }
        const int nw = lora_stream_detect_window(ch->sd, &det,
                                                 ch->worker.win_re,
                                                 ch->worker.win_im);
        if (nw <= 0) {
            ch->dropped++;
            continue;
        }
        lora_detection_t d_local = det;
        d_local.window_start = 0;
        d_local.window_end = (size_t)nw;
        d_local.coarse = det.coarse - det.window_start;
        lora_decode_result_t res;
        const int drc = lora__worker_decode(&ch->worker.ops, ch->worker.win_re,
                                            ch->worker.win_im, (size_t)nw,
                                            &d_local, &ch->cfg.phy,
                                            ch->fs_dec, ch->rf_hz, &res);
        if (drc != 0) {
            /* No decode is a normal outcome, as in the worker path.  Only
             * a decode error loses the window. */
            if (drc < 0)
                ch->dropped++;
            continue;
        }
        pl_time_base_t tb;
        pl_time_base_now(ch, &tb);
        const int erc = pl_emit_result(dev, rx, ch, &res, det.window_start,
                                       &tb);
        if (erc != LORA_RADIO_OK)
            return erc;
    }
    if (pop < 0)
        return LORA_RADIO_ERR_STATE;
    return LORA_RADIO_OK;
}
