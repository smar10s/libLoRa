/* acquire_frame_head.c -- the chip-rate frame-head path (D12). */

#include "acquire_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

/* ------------------------------------------------------------------ */
/* Frame head (ARCHITECTURE.md 5.1, D12)                             */
/* ------------------------------------------------------------------ */

/* A louder packet's tail can cover most of a preamble, so the run fails the
 * quorum.  The packet's frame head is then still clear: two sync chirps and
 * the SFD.
 *
 * A trigger reads each symbol slot's peak bin.  It fires where two slots step
 * as the frame head does: preamble to sync 1, sync 1 to sync 2, or preamble
 * straight to sync 2.  Slots straddle symbols, so all three steps occur.  A
 * confirm then looks for the SFD's two down-chirps on one bin.  The sync peak
 * and the SFD peak give the frame's chip offset and carrier: up-chirps peak
 * at c - tau and down-chirps at c + tau.  It dechirps the four frame-head
 * symbols on that grid.  Each adds its expected-bin peak over its spectrum
 * mean.  The scan runs at one sample per chip. */
/* A hypothesis stops at its first symbol below this.  Noise gives ~2.5. */
static const float HEAD_PRUNE = 4.0f;
/* The four symbols' total a frame head needs. */
const float HEAD_SCORE = 24.0f;
/* Frame-head trigger: the SFD's two consecutive down-chirps land on one bin
 * (within one), and each has a peak-to-mean-power ratio at least this high.
 * A real down-chirp scored 18-82; noise rarely clears 8.  This replaces the
 * clean slot-step trigger, which a mixture of two packets can hide. */
const float HEAD_DOWN_PROM = 8.0f;

void lora__sync_set_build(const lora_params_t *p, sync_set_t *s) {
    memset(s, 0, sizeof(*s));
    for (int w = 0; w < 256; w++) {
        if (!lora_sync_accepts(p, (uint8_t)w))
            continue;
        uint16_t b[2];
        lora_sync_bins((uint8_t)w, p->sf, b);
        bool seen = false;
        for (int i = 0; i < s->n_pairs && i < HEAD_MAX_PAIRS; i++)
            seen |= s->pairs[i].s1 == b[0] && s->pairs[i].s2 == b[1];
        /* Past the cap the exact count no longer matters. */
        if (!seen) {
            if (s->n_pairs < HEAD_MAX_PAIRS)
                s->pairs[s->n_pairs] = (sync_pair_t){b[0], b[1]};
            if (s->n_pairs <= HEAD_MAX_PAIRS)
                s->n_pairs++;
        }
        for (int c = 0; c < 2; c++) {
            bool have = false;
            for (int i = 0; i < s->n_v[c]; i++)
                have |= s->v[c][i] == b[c];
            if (!have && s->n_v[c] < SYNC_VALUES)
                s->v[c][s->n_v[c]++] = b[c];
        }
    }
}

/* True when a frame head at ``sync1`` belongs to the preamble run that
 * ended at ``run_end`` (both in samples).  A decode that still lands on
 * the same packet twice is the caller's to drop, by the packet's end
 * (lora_decode_window). */
bool lora__head_in_run(uint64_t sync1, uint64_t run_end, size_t sps) {
    return (sync1 > run_end ? sync1 - run_end : run_end - sync1)
           <= (uint64_t)HEAD_DEDUP * sps;
}

bool lora__frame_path_on(const sync_set_t *s) {
    return s->n_pairs >= 1 && s->n_pairs <= HEAD_MAX_PAIRS;
}

/* Dechirp one chip-rate symbol at ``off`` into ``h->fr``/``h->fi``.  ``down``
 * multiplies by the up-chirp, which dechirps a down-chirp; otherwise by its
 * conjugate. */
static void head_spectrum(const head_ctx_t *h, const float *xr, const float *xi,
                          size_t off, uint32_t N, bool down) {
    for (uint32_t n = 0; n < N; n++) {
        const float a = xr[off + n], b = xi[off + n];
        const float c = h->upr[n], d = down ? h->upi[n] : -h->upi[n];
        h->mr[n] = a * c - b * d;
        h->mi[n] = a * d + b * c;
    }
    lora_fft_forward(h->plan, h->mr, h->mi, h->fr, h->fi);
}

/* The dechirped peak bin; ``*prom_out``, if given, is its power over the
 * mean bin power. */
int lora__head_dechirp(const head_ctx_t *h, const float *xr, const float *xi,
                        size_t off, uint32_t N, bool down, float *prom_out) {
    head_spectrum(h, xr, xi, off, N, down);
    int best = 0;
    float best_m = -1.0f;
    float sum_m = 0.0f;
    for (uint32_t n = 0; n < N; n++) {
        const float m2 = h->fr[n] * h->fr[n] + h->fi[n] * h->fi[n];
        if (prom_out)
            sum_m += m2;
        if (m2 > best_m) {
            best_m = m2;
            best = (int)n;
        }
    }
    if (prom_out)
        *prom_out = best_m / (sum_m / (float)N + 1e-20f);
    return best;
}

/* Best of three bins around ``b`` over the dechirped spectrum's mean.  The
 * magnitude sum is vectorised on ARM; two Newton steps turn the reciprocal
 * square-root estimate into a full-precision square root. */
static float head_ratio(const head_ctx_t *h, const float *xr, const float *xi,
                        size_t off, uint32_t N, bool down, int b) {
    head_spectrum(h, xr, xi, off, N, down);
    const float *fr = h->fr, *fi = h->fi;
    float sum = 0.0f;
#if defined(__ARM_NEON)
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t three_half = vdupq_n_f32(1.5f);
    const float32x4_t tiny = vdupq_n_f32(1e-20f);
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (uint32_t n = 0; n < N; n += 4) {
        const float32x4_t re = vld1q_f32(fr + n);
        const float32x4_t im = vld1q_f32(fi + n);
        const float32x4_t m2 = vmlaq_f32(vmulq_f32(re, re), im, im);
        const float32x4_t x = vmaxq_f32(m2, tiny);
        float32x4_t y = vrsqrteq_f32(x);
        y = vmulq_f32(y, vsubq_f32(
            three_half, vmulq_f32(vmulq_f32(half, x), vmulq_f32(y, y))));
        y = vmulq_f32(y, vsubq_f32(
            three_half, vmulq_f32(vmulq_f32(half, x), vmulq_f32(y, y))));
        acc = vaddq_f32(acc, vmulq_f32(x, y));
    }
    float tmp[4];
    vst1q_f32(tmp, acc);
    sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#else
    for (uint32_t n = 0; n < N; n++)
        sum += sqrtf(fr[n] * fr[n] + fi[n] * fi[n]);
#endif
    float m = 0.0f;
    for (int d = -1; d <= 1; d++) {
        const uint32_t idx = (uint32_t)((b + d + (int)N) % (int)N);
        const float m2 = fr[idx] * fr[idx] + fi[idx] * fi[idx];
        if (m2 > m)
            m = m2;
    }
    return sqrtf(m) / (sum / (float)N + 1e-12f);
}

/* Score the frame head a trigger at slot ``j`` implies.  ``x`` holds ``L``
 * chips; ``peaks[j]`` is slot ``j``'s up-chirp peak.  Writes the best
 * hypothesis and returns true, or false when the SFD is not found. */
bool lora__head_confirm(const head_ctx_t *h, const float *xr, const float *xi,
                         size_t L, size_t j, const uint16_t *seeds,
                         int n_seeds, uint32_t N, sync_pair_t sp,
                         const uint16_t *down_hint, head_t *best) {
    const int Ni = (int)N;
    int down[5];
    bool have[5] = {false, false, false, false, false};
    bool found = false;
    for (size_t k = j + 1; k <= j + 3; k++) {
        if ((k + 2) * N > L)
            break;
        for (size_t q = k; q <= k + 1; q++) {
            const size_t i = q - (j + 1);
            if (!have[i]) {
                down[i] = down_hint ? (int)down_hint[q]
                                    : lora__head_dechirp(h, xr, xi, q * N, N, true,
                                                   NULL);
                have[i] = true;
            }
        }
        const int a = down[k - (j + 1)], b = down[k + 1 - (j + 1)];
        if (!lora__bin_within_one(a, b, Ni))
            continue;
        int us[2 * 3];
        int n_us = 0;
        for (int si = 0; si < n_seeds; si++) {
            const int cands[2] = {
                (int)seeds[si] % Ni,
                (((int)seeds[si] - (int)sp.s1) % Ni + Ni) % Ni,
            };
            for (int q = 0; q < 2; q++) {
                bool dup = false;
                for (int q2 = 0; q2 < n_us; q2++)
                    dup |= us[q2] == cands[q];
                if (!dup)
                    us[n_us++] = cands[q];
            }
        }
        for (int ui = 0; ui < n_us; ui++) {
            const int u = us[ui];
            const int two_tau = ((a - u) % Ni + Ni) % Ni;
            for (int t2 = 0; t2 < 2; t2++) {
                const double tau = (double)(two_tau + t2 * Ni) / 2.0;
                const int c = (int)(llrint((double)u + tau) % Ni);
                for (int back = 2; back <= 3; back++) {
                    const double sd = ((double)k - back) * (double)N
                                    + fmod(tau, (double)N);
                    const long long s = llrint(sd);
                    if (s < 0 || (size_t)s + 4 * N > L)
                        continue;
                    const int bins[4] = {(c + (int)sp.s1) % Ni,
                                         (c + (int)sp.s2) % Ni, c, c};
                    float score = 0.0f;
                    for (int i = 0; i < 4; i++) {
                        const float r = head_ratio(h, xr, xi,
                                                   (size_t)s + (size_t)i * N,
                                                   N, i >= 2, bins[i]);
                        if (r < HEAD_PRUNE) {
                            score = 0.0f;
                            break;
                        }
                        score += r;
                    }
                    if (!found || score > best->score) {
                        best->score = score;
                        best->sync1 = (size_t)s;
                        best->bin = u;
                        found = true;
                    }
                }
            }
        }
    }
    return found;
}

static int head_cmp_time(const void *a, const void *b) {
    const head_t *x = a, *y = b;
    return (x->sync1 > y->sync1) - (x->sync1 < y->sync1);
}

static int head_cmp_score(const void *a, const void *b) {
    const head_t *x = a, *y = b;
    return (x->score < y->score) - (x->score > y->score);
}

/* Every confirmed frame head in ``x`` (``L`` chips, slots from its first
 * chip), in time order.  ``peaks`` holds each slot's up-chirp peak.  One
 * frame can trigger at neighbouring slots, so only the best head within four
 * symbols is kept.  Writes at most ``cap``; returns the count, or -1 on
 * allocation failure.  Returns 0 when the frame path is off.
 *
 * ``work`` is the head list before deduplication.  A caller with scratch
 * passes it, sized for the most heads ``x`` can hold; it then keeps what
 * fits instead of allocating, and the decoder path stays allocation-free.
 * With ``work`` null the list is grown on the heap. */
int lora__scan_heads(const head_ctx_t *h, const float *xr, const float *xi,
                      size_t L, uint32_t N, const uint16_t *peaks,
                      const uint16_t *down_peaks, const float *down_prom,
                      const sync_set_t *ss, head_t *out, int cap,
                      head_t *work, size_t work_cap) {
    const size_t k = L / N;
    if (k < 6 || !lora__frame_path_on(ss))
        return 0;
    size_t n_found = 0, found_cap = work ? work_cap : 16;
    head_t *found = work;
    if (!found) {
        found = malloc(found_cap * sizeof(head_t));
        if (!found)
            return -1;
    }
    bool full = false;
    for (int p = 0; p < ss->n_pairs && !full; p++) {
        for (size_t j = 0; j + 1 < k && !full; j++) {
            bool trig = false;
            for (size_t d = j + 1; d <= j + 3 && !trig; d++) {
                if (d + 1 >= k)
                    break;
                trig = down_prom[d] >= HEAD_DOWN_PROM
                    && down_prom[d + 1] >= HEAD_DOWN_PROM
                    && lora__bin_within_tol((int)down_peaks[d],
                                      (int)down_peaks[d + 1], (int)N, 1);
            }
            if (!trig)
                continue;
            uint16_t seeds[3];
            int ns = 0;
            seeds[ns++] = peaks[j];
            if (j >= 1)
                seeds[ns++] = peaks[j - 1];
            if (j >= 2)
                seeds[ns++] = peaks[j - 2];
            head_t r;
            if (!lora__head_confirm(h, xr, xi, L, j, seeds, ns, N, ss->pairs[p],
                              down_peaks, &r)
                || r.score < HEAD_SCORE)
                continue;
            if (n_found == found_cap) {
                if (work) {
                    full = true;
                    break;
                }
                head_t *g = realloc(found, 2 * found_cap * sizeof(head_t));
                if (!g) {
                    free(found);
                    return -1;
                }
                found = g;
                found_cap *= 2;
            }
            found[n_found++] = r;
        }
    }
    qsort(found, n_found, sizeof(head_t), head_cmp_score);
    size_t n_kept = 0;
    for (size_t i = 0; i < n_found; i++) {
        bool near = false;
        for (size_t q = 0; q < n_kept && !near; q++) {
            const uint64_t a = found[i].sync1, b = found[q].sync1;
            near = (a > b ? a - b : b - a) <= 4 * (uint64_t)N;
        }
        if (!near)
            found[n_kept++] = found[i];
    }
    qsort(found, n_kept, sizeof(head_t), head_cmp_time);
    const int n_out = (int)(n_kept < (size_t)cap ? n_kept : (size_t)cap);
    memcpy(out, found, (size_t)n_out * sizeof(head_t));
    if (!work)
        free(found);
    return n_out;
}
