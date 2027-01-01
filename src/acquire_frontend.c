/* acquire_frontend.c -- rate snapping, anti-alias filtering, decimation,
 * and the per-thread scratch cache. */

#include "acquire_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

/* ------------------------------------------------------------------ */
/* Top level                                                           */
/* ------------------------------------------------------------------ */

/* How far a declared rate may sit from a whole multiple of BW.  A corrected
 * radio clock reports a rate a few ppm off nominal (2,499,999 Hz after a
 * -17 ppm reference correction).  That residue is a sample-clock offset,
 * which the carrier-predicted clock ratio handles.  Anything further off is a
 * caller error. */
#define OS_TOLERANCE 1e-4

/* Snap a declared rate to the nearest whole multiple of BW.  Returns 0 and
 * updates ``*fs``, or -1 if the rate is not near any multiple or the snapped
 * rate overflows 32 bits. */
int lora__snap_rate(uint32_t *fs, uint32_t bw) {
    if (!fs || (bw != 125000u && bw != 250000u && bw != 500000u))
        return -1;
    if (*fs < bw)
        return -1;
    const double ratio = (double)*fs / (double)bw;
    const long os = lround(ratio);
    if (os < 1 || fabs(ratio - (double)os) > OS_TOLERANCE * (double)os)
        return -1;
    const uint64_t snapped = (uint64_t)os * (uint64_t)bw;
    if (snapped > UINT32_MAX)
        return -1;
    const uint32_t rate = (uint32_t)snapped;
    if (rate == 0 || rate % bw != 0)
        return -1;
    *fs = rate;
    return 0;
}

int lora__decimation_factor(uint32_t fs, uint32_t bw) {
    const int ratio = (int)lround((double)fs / (double)bw);
    if (ratio <= 8)
        return 1;
    int decim = ratio / 8;
    while (decim > 1 && ratio % decim != 0)
        decim--;
    return decim;
}

/* Streaming-detector decimation: target os <= SD_TARGET_OS.
 *
 * The batch paths (lora_detect, lora_decode_window, lora_decode_iq) use
 * lora__decimation_factor(), which targets os <= 8 and typically leaves os = 10
 * for BW125 at 2.5 MSPS.  The streaming detector stores every decimated
 * sample in a ring buffer, so high os multiplies ring capacity, window
 * extraction cost, and memory.  At SF12/BW125 (N = 4096) with os = 10
 * the ring is 268 MB and a single window copy is 16 M samples -- too
 * large for the Pluto Cortex-A9.
 *
 * This helper targets os <= SD_TARGET_OS (4) by choosing the largest
 * integer decimation factor that divides ratio = fs / bw evenly.  The
 * anti-alias FIR handles arbitrary integer decimation, and the caller
 * (lora_decode_iq) receives the lower rate via lora_stream_detect_fs(). */
enum { SD_TARGET_OS = 4 };

int lora__sd_decimation_factor(uint32_t fs, uint32_t bw) {
    const int ratio = (int)lround((double)fs / (double)bw);
    if (ratio <= SD_TARGET_OS)
        return 1;
    /* Find the smallest decimation factor >= ceil(ratio / target) that
     * divides ratio evenly.  This gives the largest os <= target.
     * Never decimate below os = 2: the decoder's timing sweep needs
     * at least two samples per chip. */
    const int max_decim = ratio / 2;  /* floor: ensures os >= 2 */
    int decim = (ratio + SD_TARGET_OS - 1) / SD_TARGET_OS; /* ceil */
    if (decim > max_decim)
        decim = max_decim;
    while (decim > 1 && decim <= max_decim && ratio % decim != 0)
        decim++;
    if (decim > max_decim || ratio % decim != 0)
        return 1;
    return decim;
}

/* ------------------------------------------------------------------ */
/* Anti-alias FIR filter (port of acquire._design_antialias)           */
/* ------------------------------------------------------------------ */

enum { AA_TAPS = 31 };              /* odd, type-I linear phase */
static const double AA_STOPBAND_DB = 50.0;

/* Kaiser-windowed sinc lowpass with cutoff at the signal band edge (BW/2).
 * A LoRa chirp fills its bandwidth, so a decimated-Nyquist cutoff lets
 * band-adjacent noise reach the chip fold; BW/2 rejects it and recovers the
 * fold's band-edge droop.  ``os_in`` is the input oversampling fs/bw, so
 * fc = 1/(2*os_in) cycles/sample.  Writes ``AA_TAPS`` coefficients to ``h``
 * (caller-owned, must hold at least AA_TAPS floats). */
void lora__design_antialias(int os_in, float *h) {
    const double fc = 1.0 / (2.0 * os_in);   /* normalised cutoff, cycles/sample */
    const double As = AA_STOPBAND_DB;
    const double beta = 0.5842 * pow(As - 21.0, 0.4) + 0.07886 * (As - 21.0);
    const int M = AA_TAPS - 1;               /* filter order */
    const double half = (double)M / 2.0;

    /* Kaiser window: I0(beta * sqrt(1 - ((n - M/2) / (M/2))^2)) / I0(beta).
     * I0 via the power-series (converges in ~20 terms for beta < 10). */
    double win[AA_TAPS];
    for (int i = 0; i < AA_TAPS; i++) {
        const double t = ((double)i - half) / half;   /* -1..+1 */
        const double arg = beta * sqrt(1.0 - t * t);
        /* I0(arg) by series: sum_k ((arg/2)^k / k!)^2 */
        double term = 1.0, sum = 1.0;
        for (int k = 1; k <= 25; k++) {
            term *= (arg / (2.0 * k));
            sum += term * term;
        }
        win[i] = sum;
    }
    /* I0(beta) is the centre element (t=0 => arg=beta). */
    const double I0b = win[AA_TAPS / 2];

    double sum = 0.0;
    for (int i = 0; i < AA_TAPS; i++) {
        const double n = (double)i - half;
        /* sinc(2*fc*n) = sin(pi*2*fc*n) / (pi*2*fc*n) */
        double sinc;
        if (fabs(n) < 1e-12)
            sinc = 1.0;
        else {
            const double x = LORA_PI * 2.0 * fc * n;
            sinc = sin(x) / x;
        }
        h[i] = (float)(sinc * win[i] / I0b);
        sum += (double)h[i];
    }
    /* Normalise for unity DC gain. */
    const float inv = (float)(1.0 / sum);
    for (int i = 0; i < AA_TAPS; i++)
        h[i] *= inv;
}

/* Per-thread cache for the anti-alias kernel.  The kernel is a pure function
 * of ``os_in`` (= fs / bw_hz), so it never changes within a detect/decode
 * sequence on the same capture.  Caching avoids redundant Bessel-function
 * work when ``lora_detect`` and ``lora_decode_window`` run back-to-back. */
static _Thread_local struct {
    int   os_in;
    float h[AA_TAPS];
} aa_cache = { .os_in = 0 };

/* Return the cached anti-alias kernel for ``os_in``, designing it on a miss.
 * Copies AA_TAPS floats into the caller's ``h``. */
static void get_antialias(int os_in, float *h) {
    if (aa_cache.os_in != os_in) {
        lora__design_antialias(os_in, aa_cache.h);
        aa_cache.os_in = os_in;
    }
    memcpy(h, aa_cache.h, sizeof(aa_cache.h));
}

/* Apply the anti-alias FIR and subsample into the output buffers.
 * ``out_re[i] = (h * re)[i * decim]`` for ``mode='same'`` (centered kernel,
 * zero-padded boundaries).  Writes ``n_out`` samples, where
 * ``n_out = ceil(n_in / decim)``.  Returns ``n_out``. */
/* One zero-padded output: the kernel overlaps an edge of the input. */
static void filter_edge(const float *re, const float *im, size_t n_in,
                        size_t center, const float *h, float *out_re,
                        float *out_im) {
    const long long half = AA_TAPS / 2;
    float sr = 0.0f, si = 0.0f;
    for (int k = 0; k < AA_TAPS; k++) {
        const long long j = (long long)center + k - half;
        if (j >= 0 && (size_t)j < n_in) {
            sr += h[k] * re[j];
            si += h[k] * im[j];
        }
    }
    *out_re = sr;
    *out_im = si;
}

static size_t filter_decimate(const float *re, const float *im, size_t n_in,
                              int decim, const float *h, float *out_re,
                              float *out_im) {
    const size_t half = AA_TAPS / 2;       /* 15 for 31 taps */
    const size_t d = (size_t)decim;
    if (d == 0)
        return 0;
    const size_t n_out = lora__div_ceil(n_in, d);
    /* Outputs whose kernel stays inside the input need no bounds check.
     * That interior is the hot loop; only the two edges zero-pad. */
    size_t lo = lora__div_ceil(half, d);   /* first interior output */
    size_t hi = (n_in > half) ? (n_in - 1 - half) / d + 1 : 0;
    if (lo > n_out)
        lo = n_out;
    if (hi < lo)
        hi = lo;
    for (size_t oi = 0; oi < lo; oi++)
        filter_edge(re, im, n_in, oi * d, h, out_re + oi, out_im + oi);
    size_t oi = lo;
#if defined(__ARM_NEON)
    /* At decim = 1, four consecutive outputs share one load per tap. */
    if (d == 1) {
        for (; oi + 4 <= hi; oi += 4) {
            const float *wr = re + oi - half;
            const float *wi = im + oi - half;
            float32x4_t sr = vdupq_n_f32(0.0f), si = sr;
            for (int k = 0; k < AA_TAPS; k++) {
                const float32x4_t hk = vdupq_n_f32(h[k]);
                sr = vmlaq_f32(sr, hk, vld1q_f32(wr + k));
                si = vmlaq_f32(si, hk, vld1q_f32(wi + k));
            }
            vst1q_f32(out_re + oi, sr);
            vst1q_f32(out_im + oi, si);
        }
    }
#endif
    for (; oi < hi; oi++) {
        const float *wr = re + oi * d - half;
        const float *wi = im + oi * d - half;
        float sr = 0.0f, si = 0.0f;
        for (int k = 0; k < AA_TAPS; k++) {
            sr += h[k] * wr[k];
            si += h[k] * wi[k];
        }
        out_re[oi] = sr;
        out_im[oi] = si;
    }
    for (; oi < n_out; oi++)
        filter_edge(re, im, n_in, oi * d, h, out_re + oi, out_im + oi);
    return n_out;
}


/* The decoder's front end: low-pass at the band edge, then subsample.
 *
 * The filter runs at every rate, decimated or not.  Noise between the band
 * edge and the sample-rate Nyquist otherwise reaches the chip fold; that
 * cost BW250/500 0.4-1.3 dB against BW125 (performance.md).  Samples that
 * are already band-limited are only subsampled: a second pass costs
 * sensitivity too.
 *
 * Points ``*out_re``/``*out_im`` at the samples to use and returns their
 * count.  ``*own_re``/``*own_im`` hold any allocation, for the caller to
 * free; both stay NULL when the input is used as is.  Returns 0 when an
 * allocation fails. */
size_t lora__front_end(const float *re, const float *im, size_t n_in,
                        uint32_t fs, uint32_t bw_hz, int decim,
                        bool band_limited, const float **out_re,
                        const float **out_im, float **own_re, float **own_im) {
    *own_re = NULL;
    *own_im = NULL;
    *out_re = re;
    *out_im = im;
    if (decim <= 0 || bw_hz == 0)
        return 0;
    /* At one sample per chip the band edge is Nyquist and the kernel is an
     * identity, so the pass would cost time and change nothing. */
    if (fs / bw_hz <= 1)
        band_limited = true;
    if (band_limited && decim <= 1)
        return n_in;
    const size_t n_out = lora__div_ceil(n_in, (size_t)decim);
    size_t bytes = 0;
    if (!lora__size_mul(n_out ? n_out : 1, sizeof(float), &bytes))
        return 0;
    float *dr = malloc(bytes);
    float *di = malloc(bytes);
    if (!dr || !di) {
        free(dr);
        free(di);
        return 0;
    }
    if (band_limited) {
        for (size_t i = 0; i < n_out; i++) {
            dr[i] = re[i * (size_t)decim];
            di[i] = im[i * (size_t)decim];
        }
    } else {
        float aa[AA_TAPS];
        get_antialias((int)(fs / bw_hz), aa);
        filter_decimate(re, im, n_in, decim, aa, dr, di);
    }
    *own_re = dr;
    *own_im = di;
    *out_re = dr;
    *out_im = di;
    return n_out;
}

static void acq_scratch_free_fields(acq_scratch_t *s) {
    lora_fft_plan_destroy(s->plan);
    lora_fft_plan_destroy(s->plan_zp);
    free(s->refr);
    free(s->refi);
    lora_fft_free(s->mr);
    lora_fft_free(s->mi);
    lora_fft_free(s->fr);
    lora_fft_free(s->fi);
    free(s->upr);
    free(s->upi);
    free(s->upci);
    lora_fft_free(s->cr);
    lora_fft_free(s->ci);
    lora_fft_free(s->zr);
    lora_fft_free(s->zi);
    lora_fft_free(s->zfr);
    lora_fft_free(s->zfi);
    free(s->gwr);
    free(s->gwi);
    free(s->gcr);
    free(s->gci);
    free(s->frac);
    free(s->ramp);
    free(s->keep);
    free(s->work);
    free(s->corr);
    free(s->snr_sig);
    free(s->snr_tot);
    free(s->sync_mag);
    free(s->head_xr);
    free(s->head_xi);
    free(s->head_peaks);
    free(s->head_down_peaks);
    free(s->head_down_prom);
    free(s->head_work);
    memset(s, 0, sizeof(*s));
}

static int acq_scratch_init_fields(acq_scratch_t *s, uint32_t N, uint32_t os) {
    size_t sps = 0;
    if (os == 0 || N == 0 || !lora__size_mul(N, os, &sps) || sps == 0)
        return -1;
    size_t sps_bytes = 0;
    if (!lora__size_mul(sps, sizeof(float), &sps_bytes))
        return -1;
    const size_t m = (size_t)N * DECHIRP_ZP;
    s->plan = lora_fft_plan_create(N);
    s->plan_zp = lora_fft_plan_create(m);
    s->refr = malloc(N * sizeof(float));
    s->refi = malloc(N * sizeof(float));
    s->mr = lora_fft_alloc(N);
    s->mi = lora_fft_alloc(N);
    s->fr = lora_fft_alloc(N);
    s->fi = lora_fft_alloc(N);
    s->upr = malloc(sps_bytes);
    s->upi = malloc(sps_bytes);
    s->upci = malloc(sps_bytes);
    s->cr = lora_fft_alloc(N);
    s->ci = lora_fft_alloc(N);
    s->zr = lora_fft_alloc(m);
    s->zi = lora_fft_alloc(m);
    s->zfr = lora_fft_alloc(m);
    s->zfi = lora_fft_alloc(m);
    s->gwr = malloc(os * sizeof(float));
    s->gwi = malloc(os * sizeof(float));
    s->gcr = malloc(N * sizeof(float));
    s->gci = malloc(N * sizeof(float));
    s->frac = malloc(MAX_SYMBOLS * sizeof(float));
    s->ramp = malloc(MAX_SYMBOLS * sizeof(float));
    s->keep = malloc(MAX_SYMBOLS * sizeof(uint8_t));
    s->work = malloc(MAX_SYMBOLS * sizeof(float));
    s->corr = malloc(MAX_SYMBOLS * sizeof(int));
    s->snr_sig = malloc(MAX_SYMBOLS * sizeof(float));
    s->snr_tot = malloc(MAX_SYMBOLS * sizeof(float));
    s->sync_mag = malloc(2 * (size_t)N * sizeof(float));
    s->head_xr = malloc((size_t)HEAD_SCRATCH * N * sizeof(float));
    s->head_xi = malloc((size_t)HEAD_SCRATCH * N * sizeof(float));
    s->head_peaks = malloc((size_t)HEAD_SCRATCH * sizeof(uint16_t));
    s->head_down_peaks = malloc((size_t)HEAD_SCRATCH * sizeof(uint16_t));
    s->head_down_prom = malloc((size_t)HEAD_SCRATCH * sizeof(float));
    s->head_work = malloc((size_t)HEAD_WORK * sizeof(head_t));
    if (!s->plan || !s->plan_zp || !s->refr || !s->refi || !s->mr || !s->mi
        || !s->fr || !s->fi || !s->upr || !s->upi || !s->upci || !s->cr
        || !s->ci || !s->zr || !s->zi || !s->zfr || !s->zfi || !s->gwr
        || !s->gwi || !s->gcr || !s->gci || !s->frac || !s->ramp || !s->keep
        || !s->work || !s->corr || !s->snr_sig || !s->snr_tot || !s->sync_mag
        || !s->head_xr || !s->head_xi || !s->head_peaks || !s->head_down_peaks
        || !s->head_down_prom || !s->head_work)
        return -1;
    /* Chip-rate reference for the symbol reads and the preamble walk, then
     * the full-rate up-chirp and its conjugate, built once per batch. */
    lora__make_upchirp(N, 1, 0, N, s->refr, s->refi);
    lora__make_upchirp(N, os, 0, (uint32_t)sps, s->upr, s->upi);
    for (size_t i = 0; i < sps; i++)
        s->upci[i] = -s->upi[i];
    return 0;
}

/* One cached scratch per thread.  The cache keeps the FFT plans and chirp
 * tables across windows with the same parameters.  The streaming receiver
 * decodes one configuration packet after packet, so rebuilding them per call
 * is wasted work.  C has no portable thread-exit hook, so the cache is not
 * freed when its thread ends.  A thread that is about to exit releases it
 * with lora_thread_cache_release().  A nested call allocates its own
 * scratch. */
typedef struct {
    bool valid;
    bool in_use;
    uint32_t N, os;
    acq_scratch_t sc;
} scratch_cache_t;

static _Thread_local scratch_cache_t g_scratch_cache;

void lora__acq_scratch_free(acq_scratch_t *s) {
    if (!s)
        return;
    if (s->borrowed) {
        if (g_scratch_cache.in_use)
            g_scratch_cache.in_use = false;
        memset(s, 0, sizeof(*s));
        return;
    }
    acq_scratch_free_fields(s);
}

void lora_thread_cache_release(void) {
    if (g_scratch_cache.in_use)
        return;
    if (g_scratch_cache.valid)
        acq_scratch_free_fields(&g_scratch_cache.sc);
    memset(&g_scratch_cache, 0, sizeof(g_scratch_cache));
}

bool lora__thread_cache_held(void) {
    return g_scratch_cache.valid;
}

int lora__acq_scratch_init(acq_scratch_t *s, uint32_t N, uint32_t os) {
    if (!s)
        return -1;
    if (!g_scratch_cache.in_use) {
        if (!g_scratch_cache.valid || g_scratch_cache.N != N
            || g_scratch_cache.os != os) {
            if (g_scratch_cache.valid) {
                acq_scratch_free_fields(&g_scratch_cache.sc);
                g_scratch_cache.valid = false;
            }
            if (acq_scratch_init_fields(&g_scratch_cache.sc, N, os) != 0) {
                acq_scratch_free_fields(&g_scratch_cache.sc);
                return -1;
            }
            g_scratch_cache.N = N;
            g_scratch_cache.os = os;
            g_scratch_cache.valid = true;
        }
        *s = g_scratch_cache.sc;
        s->borrowed = true;
        g_scratch_cache.in_use = true;
        return 0;
    }
    memset(s, 0, sizeof(*s));
    if (acq_scratch_init_fields(s, N, os) != 0) {
        acq_scratch_free_fields(s);
        return -1;
    }
    return 0;
}
