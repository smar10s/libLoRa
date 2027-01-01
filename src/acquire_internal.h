#ifndef LIBLORA_ACQUIRE_INTERNAL_H
#define LIBLORA_ACQUIRE_INTERNAL_H

/* Library-internal acquisition declarations shared across src/acquire*.c.
 * Not installed and not part of the public API.  The internal test target
 * also uses the hooks at the end to reach states the public API cannot set
 * up quickly. */

#include "liblora/acquire.h"
#include "liblora/fft.h"

#ifdef LIBLORA_PROFILE
#include "liblora/profile.h"
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define LORA_PI 3.14159265358979323846

/* Overflow-checked size arithmetic for caller-controlled sizes. */
static inline bool lora__size_add(size_t a, size_t b, size_t *out) {
    if (a > SIZE_MAX - b)
        return false;
    *out = a + b;
    return true;
}

static inline bool lora__size_mul(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a)
        return false;
    *out = a * b;
    return true;
}

static inline size_t lora__div_ceil(size_t n, size_t d) {
    return n / d + (n % d != 0);
}

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

enum {
    PREAMBLE_SLOTS = 8,     /* preamble window for both detectors */
    PREAMBLE_MIN_AGREE = 6, /* agreeing bins required in the window */
    INVALID_BIN = 0xFFFF,   /* slot below the energy floor */
    MAX_SYMBOLS = LORA_SYMBOLS_MAX,
    MAX_PREAMBLE_CAND = 8, /* batch candidates per longest-packet span */
    DECHIRP_ZP = 4,          /* zero-pad factor for the sub-bin joint dechirp */
    SFD_COARSE_DIV = 8       /* SFD sharpness scan step = sps/8 (D7)  */
};

/* Frame head (ARCHITECTURE.md 5.1, D12). */
enum {
    /* Symbols past a detection the decoder searches for the sync word.  It
     * bounds the scan to one window (D8). */
    HEAD_REACH = 16,
    /* A frame head this many symbols from a preamble run's end is that run's
     * packet.  The batch run's end is good to a symbol.  The streaming run
     * keeps the bin it locked on, so a preamble whose bin walks ends its run
     * early: 2.3 symbols on one hardware capture.  Another packet's run
     * ending this close to a sync word overlaps its frame head, which then
     * fails anyway. */
    HEAD_DEDUP = 3,
    /* The frame path runs only for a sync set with at most this many
     * distinct chirp pairs.  Its cost grows with each pair.  A wider set is
     * preamble-only, as before the frame path existed. */
    HEAD_MAX_PAIRS = 4,
    /* Distinct values one sync chirp can take: sixteen nibbles. */
    SYNC_VALUES = 16,
    /* Most symbols one frame-head scan covers: a symbol before the
     * detection, the reach, and the reach's six-symbol tail. */
    HEAD_SCRATCH = HEAD_REACH + 6,
    /* Most heads one scan can confirm before deduplication: one trigger
     * per slot per sync pair. */
    HEAD_WORK = HEAD_MAX_PAIRS * HEAD_SCRATCH,
};

/* An agreeing preamble slot below this fraction of the strongest agreeing
 * peak is a weak leading chirp, not the preamble. */
extern const float PREAMBLE_START_PEAK_FRAC;
extern const float HEAD_SCORE;
extern const float HEAD_DOWN_PROM;

#ifdef LIBLORA_PROFILE
extern lora_profile_t lora__prof;
double lora__profile_now(void);
#define PROF_T0() lora__profile_now()
#define PROF_ACC(field, t0) (lora__prof.field += lora__profile_now() - (t0))
#else
#define PROF_T0() (0.0)
#define PROF_ACC(field, t0) ((void)(t0))
#endif

typedef struct {
    uint16_t s1, s2;
} sync_pair_t;

/* The accepted set's sync chirps, as the receiver uses them.  ``n_pairs`` is
 * the count of distinct chirp pairs; only the first HEAD_MAX_PAIRS are kept,
 * and a larger count turns the frame path off.  ``v[i]`` lists the distinct
 * values sync chirp ``i`` can take. */
typedef struct {
    int n_pairs;
    sync_pair_t pairs[HEAD_MAX_PAIRS];
    int n_v[2];
    uint16_t v[2][SYNC_VALUES];
} sync_set_t;

/* Scratch for the chip-rate frame-head scan.  ``upr``/``upi`` is the
 * chip-rate up-chirp; the rest are N-point buffers. */
typedef struct {
    lora_fft_plan *plan;
    const float *upr, *upi;
    float *mr, *mi, *fr, *fi;
} head_ctx_t;

typedef struct {
    float score;
    uint64_t sync1; /* sync 1's first chip; absolute in the stream detector */
    int bin;        /* the frame's up-chirp bin */
} head_t;

typedef struct {
    size_t offset;
    int cfo;
    size_t run_end; /* one past the run's last on-bin slot, in samples */
} preamble_t;

/* Per-call FFT plans and scratch shared by a detection's candidate decodes.
 *
 * ``plan_zp`` is N*DECHIRP_ZP.  The Python oracle's full-rate dechirp uses an
 * N*os*DECHIRP_ZP FFT; both C backends require a power of two, so the port
 * multiplies at full rate, folds os->1 and zero-pads to N*DECHIRP_ZP.  That is
 * bin-equivalent -- the dechirped product is a linear-phase tone, so folding
 * decimates it without moving the peak. */
typedef struct {
    lora_fft_plan *plan;         /* size N (sharpness scan) */
    lora_fft_plan *plan_zp;      /* size N*DECHIRP_ZP (sub-bin dechirp) */
    float *refr, *refi;          /* N, chip-rate ref for extract_bins */
    float *mr, *mi, *fr, *fi;    /* N scratch */
    float *upr, *upi, *upci;     /* N*os full-rate up chirp and its conjugate */
    float *cr, *ci;              /* N folded mixed product */
    float *zr, *zi, *zfr, *zfi;  /* N*DECHIRP_ZP zero-padded dechirp scratch */
    /* Residual-CFO correction carried into the dechirp instead of rotating the
     * window: ``gw*`` is the os-length fold weight, ``gc*`` the N-length
     * reference with the chip-rate phasor folded in. */
    float *gwr, *gwi;            /* os */
    float *gcr, *gci;            /* N */
    /* Drift tracker: per-symbol residual estimates, the unwrapped ramp, its
     * robust-fit mask, and the integer corrections.  All MAX_SYMBOLS long. */
    float *frac;
    float *ramp;
    uint8_t *keep;
    float *work;
    int *corr;
    /* Per-symbol spectrum powers for the SNR estimate.  All MAX_SYMBOLS long. */
    float *snr_sig;
    float *snr_tot;
    float *sync_mag;             /* 2*N magnitude spectra for the sync tie check */
    /* The accepted sync set, set per call.  The carrier estimate and the
     * frame-head locator read it. */
    sync_set_t sync;
    /* Frame-head scan: the chip-rate window, its slot peaks, and the head
     * work list.  Sized for one window's reach, so the locator allocates
     * nothing. */
    float *head_xr, *head_xi;    /* HEAD_SCRATCH * N */
    uint16_t *head_peaks;        /* HEAD_SCRATCH */
    uint16_t *head_down_peaks;   /* HEAD_SCRATCH: down-chirp trigger peaks */
    float *head_down_prom;       /* HEAD_SCRATCH: down-chirp peak/mean power */
    head_t *head_work;           /* HEAD_WORK */
    bool borrowed;   /* owned by the thread-local cache, not this caller */
} acq_scratch_t;

/* dechirp */
void lora__make_upchirp(uint32_t N, uint32_t os, uint32_t symbol, uint32_t count,
                        float *re, float *im);
int lora__dechirp_fold(const float *re, const float *im, size_t off, uint32_t N,
                       uint32_t os, const float *refr, const float *refi,
                       const float *wr, const float *wi, lora_fft_plan *plan,
                       float *mr, float *mi, float *fr, float *fi,
                       float *peak_out, float *spec_out, double eps,
                       double shift, size_t n_avail, size_t base_off);
float lora__sharp_fold(const float *re, const float *im, size_t off, uint32_t N,
                       uint32_t os, const float *refr, const float *refi,
                       acq_scratch_t *sc, double eps, size_t n_avail);
float lora__dechirp_signed(const float *re, const float *im, size_t off,
                           uint32_t N, uint32_t os, const float *refr,
                           const float *refi, acq_scratch_t *sc, double eps,
                           size_t n_avail, double shift, bool padded);
void lora__fold_chips(const float *re, const float *im, size_t off,
                      size_t count, uint32_t os, double eps, size_t n_avail,
                      float *xr, float *xi);
float lora__fold_bin(float v, uint32_t N);

/* preamble and shared slot helpers */
int lora__bin_within_tol(int a, int b, int N, int tol);
int lora__bin_within_one(int a, int b, int N);
float lora__float_kth(float *v, size_t n, size_t k);
float lora__float_percentile25(float *v, size_t n);
int lora__preamble_cmp(const void *a, const void *b);
int lora__match_sync(const lora_params_t *params, const uint16_t sbins[2],
                     const float *mag0, const float *mag1);
bool lora__sync_set_valid(const lora_params_t *params);
int lora__window_majority(const uint16_t *window, uint32_t N, int *best_bin);
int lora__find_preamble_coarse(const float *re, const float *im, size_t n,
                               uint32_t N, uint32_t os, lora_fft_plan *plan,
                               preamble_t *out, int out_cap, uint16_t *raw_out);
int lora__preamble_run_end(const float *re, const float *im, size_t n,
                           size_t coarse, uint32_t N, uint32_t os,
                           acq_scratch_t *sc, double eps, size_t *end);
int lora__count_preamble(const float *re, const float *im, size_t n, size_t sfd,
                         uint32_t N, uint32_t os, acq_scratch_t *sc, double eps);

/* frame head */
void lora__sync_set_build(const lora_params_t *p, sync_set_t *s);
bool lora__head_in_run(uint64_t sync1, uint64_t run_end, size_t sps);
bool lora__frame_path_on(const sync_set_t *s);
int lora__head_dechirp(const head_ctx_t *h, const float *xr, const float *xi,
                       size_t off, uint32_t N, bool down, float *prom_out);
bool lora__head_confirm(const head_ctx_t *h, const float *xr, const float *xi,
                        size_t L, size_t j, const uint16_t *seeds,
                        int n_seeds, uint32_t N, sync_pair_t sp,
                        const uint16_t *down_hint, head_t *best);
int lora__scan_heads(const head_ctx_t *h, const float *xr, const float *xi,
                     size_t L, uint32_t N, const uint16_t *peaks,
                     const uint16_t *down_peaks, const float *down_prom,
                     const sync_set_t *ss, head_t *out, int cap, head_t *work,
                     size_t work_cap);

/* tracker */
size_t lora__extract_fracs(const float *re, const float *im, size_t n,
                           size_t start, size_t n_syms, uint32_t N, uint32_t os,
                           const float *refr, const float *refi, const float *wr,
                           const float *wi, lora_fft_plan *plan, float *mr,
                           float *mi, float *fr, float *fi, float *out,
                           double eps, double shift, size_t base_off);
int lora__track_corrections(const float *frac, size_t n, float *ramp,
                            uint8_t *keep, float *work, int *corr);

/* decode */
int lora__decode_one_candidate(const float *sr, const float *si, size_t n,
                               size_t coarse, uint32_t N, uint32_t os,
                               const lora_params_t *params, uint32_t fs,
                               acq_scratch_t *sc, lora_decode_result_t *out,
                               double eps, bool allow_tracker,
                               const double *known_sfd);

/* frame timing */
int lora__solve_sfd_at(const float *re, const float *im, size_t n, size_t s,
                       uint32_t N, uint32_t os, acq_scratch_t *sc, double eps,
                       bool padded, float *out_d, float *out_u,
                       float *out_off);
int lora__scan_sfd_best(const float *re, const float *im, size_t n,
                        size_t coarse, uint32_t N, uint32_t os,
                        acq_scratch_t *sc, double eps, size_t *out_s);
int lora__estimate_frame_start(const float *re, const float *im, size_t n,
                               size_t coarse, uint32_t N, uint32_t os,
                               double sfd_overhead, acq_scratch_t *sc,
                               int *out_preamble_len, size_t *out_preamble,
                               size_t *out_data, double *out_data_frac,
                               float *out_cfo_frac, double eps,
                               const double *known_sfd);
long long lora__best_alias(const float *re, const float *im, size_t n,
                           size_t data, uint32_t N, uint32_t os,
                           acq_scratch_t *sc);

/* front end and scratch */
int lora__snap_rate(uint32_t *fs, uint32_t bw);
int lora__decimation_factor(uint32_t fs, uint32_t bw);
int lora__sd_decimation_factor(uint32_t fs, uint32_t bw);
void lora__design_antialias(int os_in, float *h);
size_t lora__front_end(const float *re, const float *im, size_t n_in,
                       uint32_t fs, uint32_t bw_hz, int decim,
                       bool band_limited, const float **out_re,
                       const float **out_im, float **own_re, float **own_im);
int lora__acq_scratch_init(acq_scratch_t *s, uint32_t N, uint32_t os);
void lora__acq_scratch_free(acq_scratch_t *s);
bool lora__thread_cache_held(void);
void lora_thread_cache_release(void);

/* Start a fresh detector's stream at absolute sample ``head`` instead of 0.
 * A test uses it to cross a 32-bit sample count without pushing four
 * billion samples.  It must be called before the first push, and ``head``
 * must be a whole number of symbol slots; otherwise it does nothing. */
void lora__stream_detect_set_origin(lora_stream_detect_t *sd, uint64_t head);

#endif /* LIBLORA_ACQUIRE_INTERNAL_H */
