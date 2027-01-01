/* acquire_preamble.c -- slot majority, sync matching, coarse preamble
 * search, and preamble run helpers. */

#include "acquire_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* Quickselect: find the k-th smallest float in O(n) average time.     */
/* The array is modified in-place (partially reordered).               */
/* ------------------------------------------------------------------ */

static void float_swap(float *a, float *b) {
    const float t = *a;
    *a = *b;
    *b = t;
}

/* Partition [lo, hi] around the pivot at ``pi``.  Returns the final pivot
 * index.  After the call, all elements in [lo, ret) are <= pivot and all
 * elements in (ret, hi] are >= pivot. */
static size_t float_partition(float *v, size_t lo, size_t hi, size_t pi) {
    const float pv = v[pi];
    float_swap(&v[pi], &v[hi]);
    size_t store = lo;
    for (size_t i = lo; i < hi; i++) {
        if (v[i] < pv) {
            float_swap(&v[store], &v[i]);
            store++;
        }
    }
    float_swap(&v[store], &v[hi]);
    return store;
}

/* Return the value of the k-th smallest element (0-indexed).
 * Destroys the ordering of ``v``. */
float lora__float_kth(float *v, size_t n, size_t k) {
    if (n == 0)
        return 0.0f;
    size_t lo = 0, hi = n - 1;
    while (lo < hi) {
        /* Median-of-three pivot for robustness against sorted input. */
        const size_t mid = lo + (hi - lo) / 2;
        if (v[lo] > v[mid]) float_swap(&v[lo], &v[mid]);
        if (v[lo] > v[hi])  float_swap(&v[lo], &v[hi]);
        if (v[mid] > v[hi]) float_swap(&v[mid], &v[hi]);
        const size_t pi = float_partition(v, lo, hi, mid);
        if (k == pi)
            return v[pi];
        else if (k < pi)
            hi = pi - 1;
        else
            lo = pi + 1;
    }
    return v[lo];
}

/* Interpolated percentile from an unsorted array.  Needs two values at
 * floor(rank) and ceil(rank), so we select both via two quickselect calls
 * (the first partitions, so the second is cheaper).  Mutates ``v``. */
float lora__float_percentile25(float *v, size_t n) {
    if (n == 0)
        return 0.0f;
    const double rank = 0.25 * (double)(n - 1);
    const size_t lo = (size_t)floor(rank);
    const size_t hi = (size_t)ceil(rank);
    const float vlo = lora__float_kth(v, n, lo);
    const float vhi = (lo == hi) ? vlo : lora__float_kth(v, n, hi);
    return vlo + (vhi - vlo) * (float)(rank - (double)lo);
}
const float PREAMBLE_START_PEAK_FRAC = 0.25f;

/* ------------------------------------------------------------------ */
/* Preamble detection                                                  */
/* ------------------------------------------------------------------ */

int lora__preamble_cmp(const void *a, const void *b) {
    const preamble_t *x = a, *y = b;
    if (x->offset != y->offset)
        return (x->offset > y->offset) - (x->offset < y->offset);
    return (x->cfo > y->cfo) - (x->cfo < y->cfo);
}

/* Circular bin distance <= tol. */
int lora__bin_within_tol(int a, int b, int N, int tol) {
    const int d = abs(a - b);
    return d <= tol || d >= N - tol;
}

int lora__bin_within_one(int a, int b, int N) {
    return lora__bin_within_tol(a, b, N, 1);
}

/* Sync-word tolerance in bins.  The frame's fractional timing and carrier
 * can move a sync chirp's bin by up to 1.5, so allow +/-2. */
enum { SYNC_TOL_BINS = 2 };

/* A sync check on one read can be fooled by two near-equal overlapping
 * packets: the frame's tone and the interferer's split the peak, so the
 * argmax picks the interferer.  A local peak within this fraction of the
 * strongest bin still matches the chirp. */
static const float SYNC_TIE_FRAC = 0.75f;

static bool sync_chirp_tie(const float *mag, int expected, int N) {
    float maxv = 0.0f;
    for (int n = 0; n < N; n++)
        if (mag[n] > maxv)
            maxv = mag[n];
    if (maxv <= 0.0f)
        return false;
    const float best = SYNC_TIE_FRAC * maxv;
    for (int d = -2; d <= 2; d++) {
        const int k = (expected + d + N) % N;
        if (mag[k] >= best && mag[k] >= mag[(k - 1 + N) % N]
            && mag[k] >= mag[(k + 1) % N])
            return true;
    }
    return false;
}

/* The lowest accepted sync byte whose chirps match the two read bins (or a
 * tied local peak near the sync bins), or -1.  At SF5/6 two bytes can send
 * the same chirps; the lowest is reported. */
int lora__match_sync(const lora_params_t *params, const uint16_t sbins[2],
                      const float *mag0, const float *mag1) {
    const int N = 1 << params->sf;
    for (int w = 0; w < 256; w++) {
        if (!lora_sync_accepts(params, (uint8_t)w))
            continue;
        uint16_t want[2];
        lora_sync_bins((uint8_t)w, params->sf, want);
        if (lora__bin_within_tol((int)sbins[0], (int)want[0], N, SYNC_TOL_BINS)
            && lora__bin_within_tol((int)sbins[1], (int)want[1], N, SYNC_TOL_BINS))
            return w;
        if (sync_chirp_tie(mag0, (int)want[0], N)
            && sync_chirp_tie(mag1, (int)want[1], N))
            return w;
    }
    return -1;
}

/* True when the receiver accepts at least one sync byte. */
bool lora__sync_set_valid(const lora_params_t *params) {
    for (size_t i = 0; i < sizeof(params->sync_accept); i++)
        if (params->sync_accept[i])
            return true;
    return false;
}

/* Majority bin over one PREAMBLE_SLOTS window.  Invalid slots (below the
 * energy floor) do not vote.  Returns the best agreeing count and writes the
 * window centre; 0 means no quorum candidate.
 *
 * A vote counts within one bin of a candidate centre.  The centre is any bin
 * within one of an observed bin, not only an observed bin.  A preamble that
 * splits across two bins two apart then still reaches a quorum. */
int lora__window_majority(const uint16_t *window, uint32_t N, int *best_bin) {
    uint16_t valid[PREAMBLE_SLOTS];
    int n_valid = 0;
    for (int j = 0; j < PREAMBLE_SLOTS; j++) {
        const uint16_t s = window[j];
        if (s != INVALID_BIN)
            valid[n_valid++] = s;
    }
    if (n_valid < PREAMBLE_MIN_AGREE)
        return 0;

    const int tol = 1;
    const int span = 1;
    int best_count = 0;
    *best_bin = (int)valid[0];
    for (int a = 0; a < n_valid; a++) {
        for (int d = -span; d <= span; d++) {
            const int c = ((int)valid[a] + d + (int)N) % (int)N;
            int count = 0;
            for (int b = 0; b < n_valid; b++)
                if (lora__bin_within_tol(c, (int)valid[b], (int)N, tol))
                    count++;
            if (count > best_count) {
                best_count = count;
                *best_bin = c;
            }
        }
    }
    return best_count;
}

/* First agreeing slot in the best window, or ``n_slots`` if no window
 * reaches the quorum.  Writes the window's centre bin. */
static size_t preamble_window_start(const uint16_t *syms, size_t n_slots,
                                    size_t from, uint32_t N, int *centre) {
    size_t i = from;
    while (i + PREAMBLE_SLOTS <= n_slots) {
        int best_bin = 0;
        if (lora__window_majority(&syms[i], N, &best_bin)
            >= PREAMBLE_MIN_AGREE) {
            for (int j = 0; j < PREAMBLE_SLOTS; j++) {
                const uint16_t s = syms[i + (size_t)j];
                if (s != INVALID_BIN && lora__bin_within_one((int)s, best_bin, (int)N)) {
                    *centre = best_bin;
                    return i + (size_t)j;
                }
            }
        }
        i++;
    }
    return n_slots;
}

/* End of a preamble run: the first slot index at which the eight-slot window
 * ending there no longer holds a quorum on ``centre``.  ``from`` is a slot
 * inside the run.  Returns ``n_slots`` if the run reaches the end. */
static size_t run_quorum_end(const uint16_t *syms, size_t n_slots, size_t from,
                             uint32_t N, int centre) {
    int count = 0;
    for (size_t k = from; k < from + PREAMBLE_SLOTS && k < n_slots; k++)
        count += syms[k] != INVALID_BIN
                 && lora__bin_within_one((int)syms[k], centre, (int)N);
    for (size_t j = from + PREAMBLE_SLOTS; j < n_slots; j++) {
        const size_t out_k = j - PREAMBLE_SLOTS;
        count += syms[j] != INVALID_BIN
                 && lora__bin_within_one((int)syms[j], centre, (int)N);
        count -= syms[out_k] != INVALID_BIN
                 && lora__bin_within_one((int)syms[out_k], centre, (int)N);
        if (count < PREAMBLE_MIN_AGREE)
            return j;
    }
    return n_slots;
}

/* Coarse preamble search: a windowed bin majority over symbol slots.
 * ``raw_out``, if given, receives every slot's peak bin before the level
 * floor; it holds ``n / (N * os)`` entries.  Each candidate records the
 * sample one past its run's last on-bin slot. */
int lora__find_preamble_coarse(const float *re, const float *im, size_t n,
                                uint32_t N, uint32_t os, lora_fft_plan *plan,
                                preamble_t *out, int out_cap,
                                uint16_t *raw_out) {
    size_t sps = 0;
    if (os == 0 || !lora__size_mul(N, os, &sps) || sps == 0)
        return 0;
    const size_t n_slots = n / sps;
    if (n_slots == 0)
        return 0;
    size_t mag_bytes = 0, sym_bytes = 0;
    if (!lora__size_mul(n_slots, sizeof(float), &mag_bytes)
        || !lora__size_mul(n_slots, sizeof(uint16_t), &sym_bytes))
        return -1;

    float *refr = malloc(N * sizeof(float));
    float *refi = malloc(N * sizeof(float));
    float *mr = lora_fft_alloc(N);
    float *mi = lora_fft_alloc(N);
    float *fr = lora_fft_alloc(N);
    float *fi = lora_fft_alloc(N);
    float *mags = malloc(mag_bytes);
    uint16_t *syms = malloc(sym_bytes);
    if (!refr || !refi || !mr || !mi || !fr || !fi || !mags || !syms) {
        free(refr); free(refi); lora_fft_free(mr); lora_fft_free(mi);
        lora_fft_free(fr); lora_fft_free(fi);
        free(mags); free(syms);
        return -1;
    }
    lora__make_upchirp(N, 1, 0, N, refr, refi);

    for (size_t i = 0; i < n_slots; i++) {
        float peak = 0.0f;
        const int sym = lora__dechirp_fold(re, im, i * sps, N, os, refr, refi, NULL,
                                     NULL, plan, mr, mi, fr, fi, &peak,
                                     NULL, 0.0, 0.0, n, 0);
        syms[i] = (uint16_t)sym;
        mags[i] = peak;
    }
    if (raw_out)
        memcpy(raw_out, syms, sym_bytes);

    /* Reject only near-empty slots.  Half the smallest slot magnitude never
     * exceeds a real slot, so a weak packet stays however loud the capture's
     * strongest packet is.  It drops exact-silence slots, whose bins are all
     * zero and would otherwise look like a perfect run. */
    float min_mag = mags[0];
    for (size_t i = 1; i < n_slots; i++)
        if (mags[i] < min_mag)
            min_mag = mags[i];
    const float floor_mag = 0.5f * min_mag;
    for (size_t i = 0; i < n_slots; i++)
        if (mags[i] <= floor_mag)
            syms[i] = INVALID_BIN;

    int n_out = 0;
    size_t scan = 0;
    while (scan + PREAMBLE_SLOTS <= n_slots && n_out < out_cap) {
        int centre = 0;
        const size_t start =
            preamble_window_start(syms, n_slots, scan, N, &centre);
        if (start >= n_slots)
            break;
        /* One packet, one candidate, at any preamble length (D11): skip
         * while a sliding window keeps a quorum on the run's bin. */
        const size_t run_end = run_quorum_end(syms, n_slots, start, N, centre);
        /* The run's last on-bin slot, the quorum-breaking slot included. */
        size_t last = start;
        for (size_t k = start; k <= run_end && k < n_slots; k++)
            if (syms[k] != INVALID_BIN && lora__bin_within_one((int)syms[k], centre,
                                                         (int)N))
                last = k;
        /* Even with the near-empty floor, a weak leading chirp can agree with
         * the preamble bin.  Start at the first agreeing slot of the run
         * within a quarter of its strongest agreeing peak, so a weak prefix
         * does not pull the coarse start ahead of the real preamble. */
        float best_peak = 0.0f;
        for (size_t k = start; k <= last; k++)
            if (syms[k] != INVALID_BIN && lora__bin_within_one((int)syms[k], centre,
                                                         (int)N)
                && mags[k] > best_peak)
                best_peak = mags[k];
        const float gate = PREAMBLE_START_PEAK_FRAC * best_peak;
        size_t gated = start;
        for (size_t k = start; k <= last; k++)
            if (syms[k] != INVALID_BIN && lora__bin_within_one((int)syms[k], centre,
                                                         (int)N)
                && mags[k] >= gate) {
                gated = k;
                break;
            }
        out[n_out].offset = gated * sps;
        out[n_out].cfo = (int)syms[gated];
        out[n_out].run_end = (last + 1) * sps;
        n_out++;
        scan = (run_end > gated + PREAMBLE_SLOTS) ? run_end
                                                  : gated + PREAMBLE_SLOTS;
    }

    free(refr); free(refi); lora_fft_free(mr); lora_fft_free(mi);
    lora_fft_free(fr); lora_fft_free(fi);
    free(mags); free(syms);

    /* Drop candidates without a full eight-symbol alignment window. */
    int kept = 0;
    for (int i = 0; i < n_out; i++)
        if (out[i].offset + 8 * sps <= n)
            out[kept++] = out[i];
    return kept;
}
/* End of the preamble run, in symbol slots from ``coarse`` (D11).  The run
 * is found as the detector found it: the first eight-slot window from
 * ``coarse`` with the 6/8 quorum, searched up to eight slots in.  A caller's
 * detection may sit a few slots ahead of the preamble.  The run lasts while
 * the sliding window keeps the quorum on its bin; ``*end`` is one past its
 * last on-bin slot.  The slots are not aligned to the packet, so it is good
 * to a symbol: it places the SFD search, not the count.  Returns 0, or 1 if
 * no window has a quorum or the window ends inside the run.  The walk is
 * bounded by the window. */
int lora__preamble_run_end(const float *re, const float *im, size_t n,
                            size_t coarse, uint32_t N, uint32_t os,
                            acq_scratch_t *sc, double eps, size_t *end) {
    size_t sps = 0;
    if (os == 0 || !lora__size_mul(N, os, &sps) || sps == 0)
        return 1;
    /* bins[k] is slot k, for the 2 * PREAMBLE_SLOTS slots of the search. */
    uint16_t bins[2 * PREAMBLE_SLOTS];
    int centre = 0;
    size_t w = 0;
    for (;; w++) {
        if (w > PREAMBLE_SLOTS)
            return 1;
        const size_t k = w + PREAMBLE_SLOTS - 1;
        const size_t lo = (w == 0) ? 0 : k;
        for (size_t j = lo; j <= k; j++) {
            const size_t a = coarse + j * sps;
            if (a + sps > n)
                return 1;
            bins[j] = (uint16_t)lora__dechirp_fold(re, im, a, N, os, sc->refr,
                                             sc->refi, NULL, NULL, sc->plan,
                                             sc->mr, sc->mi, sc->fr, sc->fi,
                                             NULL, NULL, eps, 0.0, n,
                                             0);
        }
        if (lora__window_majority(&bins[w], N, &centre)
            >= PREAMBLE_MIN_AGREE)
            break;
    }
    /* hit[k % 8] is slot k, for k in the current window [w, w + 8). */
    uint8_t hit[PREAMBLE_SLOTS];
    int count = 0;
    for (size_t k = w; k < w + PREAMBLE_SLOTS; k++) {
        hit[k % PREAMBLE_SLOTS] =
            (uint8_t)lora__bin_within_one((int)bins[k], centre, (int)N);
        count += hit[k % PREAMBLE_SLOTS];
    }
    for (;;) {
        const size_t a = coarse + (w + PREAMBLE_SLOTS) * sps;
        if (a + sps > n)
            return 1;
        const int bin = lora__dechirp_fold(re, im, a, N, os, sc->refr, sc->refi, NULL,
                                     NULL, sc->plan, sc->mr, sc->mi, sc->fr,
                                     sc->fi, NULL, NULL, eps, 0.0, n,
                                     0);
        const uint8_t h = (uint8_t)lora__bin_within_one(bin, centre, (int)N);
        const int next = count - hit[w % PREAMBLE_SLOTS] + h;
        if (next < PREAMBLE_MIN_AGREE)
            break;
        hit[w % PREAMBLE_SLOTS] = h;
        count = next;
        w++;
    }
    size_t last = w;
    for (size_t k = w; k < w + PREAMBLE_SLOTS; k++)
        if (hit[k % PREAMBLE_SLOTS])
            last = k;
    *end = last + 1;
    return 0;
}

/* A preamble symbol's dechirp peak is within a few dB of its neighbours'.
 * The count stops at a window under this fraction of the last preamble
 * symbol's peak, as the streaming detector's coarse start does. */
static const float COUNT_PEAK_FRAC = 0.25f;

/* Preamble up-chirps before the sync word, counted back from the SFD at
 * ``sfd``.  The windows sit on the packet's own symbol grid, so each holds
 * one whole symbol.  The symbol before the sync word sets the bin and the
 * level.  A window must match the bin and reach COUNT_PEAK_FRAC of the
 * level; the floor keeps silence, which dechirps to bin 0, from counting.
 * One miss is a flipped preamble symbol; two in a row are the end. */
int lora__count_preamble(const float *re, const float *im, size_t n,
                          size_t sfd,
                          uint32_t N, uint32_t os, acq_scratch_t *sc,
                          double eps) {
    size_t sps = 0;
    if (os == 0 || !lora__size_mul(N, os, &sps) || sps == 0
        || sfd < 3 * sps)
        return 0;
    const size_t sync = sfd - 2 * sps;
    float level = 0.0f;
    const int ref = lora__dechirp_fold(re, im, sync - sps, N, os, sc->refr, sc->refi,
                                 NULL, NULL, sc->plan, sc->mr, sc->mi, sc->fr,
                                 sc->fi, &level, NULL, eps, 0.0, n,
                                 0);
    int last = 1, misses = 0;
    for (size_t k = 2; misses < 2 && k <= sync / sps; k++) {
        float mag = 0.0f;
        const int b = lora__dechirp_fold(re, im, sync - k * sps, N, os, sc->refr,
                                   sc->refi, NULL, NULL, sc->plan, sc->mr,
                                   sc->mi, sc->fr, sc->fi, &mag, NULL, eps, 0.0, n, 0);
        if (lora__bin_within_one(b, ref, (int)N) && mag >= COUNT_PEAK_FRAC * level) {
            last = (int)k;
            misses = 0;
        } else {
            misses++;
        }
    }
    return last;
}
