/* acquire_decode.c -- symbol extraction, FEC attempts, metadata, and the
 * frame decode path. */

#include "acquire_internal.h"

#include <math.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* Hypothesis search                                                   */
/* ------------------------------------------------------------------ */

static size_t extract_bins(const float *re, const float *im, size_t n, size_t start,
                           size_t n_syms, uint32_t N, uint32_t os,
                           const float *refr, const float *refi, const float *wr,
                           const float *wi, lora_fft_plan *plan,
                           float *mr, float *mi, float *fr, float *fi,
                           uint16_t *out, float *sig_out, float *tot_out,
                           double eps, double shift, size_t base_off) {
    const size_t sps = (size_t)N * os;
    const size_t avail = (start <= n) ? (n - start) / sps : 0;
    const size_t k = n_syms < avail ? n_syms : avail;
    for (size_t i = 0; i < k; i++) {
        float spec[2];
        out[i] = (uint16_t)lora__dechirp_fold(re, im, start + i * sps, N, os, refr, refi,
                                        wr, wi, plan, mr, mi, fr, fi, NULL,
                                        (sig_out || tot_out) ? spec : NULL,
                                        eps, shift, n, base_off);
        if (sig_out)
            sig_out[i] = spec[0];
        if (tot_out)
            tot_out[i] = spec[1];
    }
    return k;
}

/* Dechirp the two sync symbols and keep their magnitude spectra for the tie
 * check (acquire._extract_specs_batch).  Writes ``mags`` as two N-float
 * spectra and returns how many symbols fit. */
static size_t extract_sync_spectra(
    const float *re, const float *im, size_t n, size_t start, uint32_t N,
    uint32_t os, const float *refr, const float *refi, const float *wr,
    const float *wi, lora_fft_plan *plan, float *mr, float *mi, float *fr,
    float *fi, uint16_t out[2], float *mags, double eps, double shift, size_t base_off) {
    const size_t sps = (size_t)N * os;
    const size_t avail = (start <= n) ? (n - start) / sps : 0;
    const size_t k = 2 < avail ? 2 : avail;
    for (size_t i = 0; i < k; i++) {
        out[i] = (uint16_t)lora__dechirp_fold(re, im, start + i * sps, N, os, refr,
                                        refi, wr, wi, plan, mr, mi, fr, fi,
                                        NULL, NULL, eps, shift, n,
                                        base_off);
        float *dst = mags + i * (size_t)N;
        for (uint32_t q = 0; q < N; q++)
            dst[q] = sqrtf(fr[q] * fr[q] + fi[q] * fi[q]);
    }
    return k;
}

/* Build the two tables that carry a ``freq_bins`` carrier correction into the
 * dechirp, instead of rotating the sample window.
 *
 * ``wr``/``wi`` (os entries) is the within-chip part of the phase ramp and is
 * consumed by the fold; ``cr``/``ci`` (N entries) is the chip-to-chip part,
 * premultiplied onto the conjugate reference so the dechirp picks it up for
 * free.  The remaining factor is constant across one symbol's samples, so it
 * scales that symbol's spectrum by a unit-modulus constant and cannot move the
 * argmax -- which is why the window rotation is removable rather than merely
 * shortenable.
 *
 * Cost is ``N + os`` trig evaluations per decode, not two per sample. */
static void build_cfo_tables(double freq_bins, uint32_t N, uint32_t os,
                             uint32_t bw_hz, uint32_t fs, const float *refr,
                             const float *refi, float *wr, float *wi, float *cr,
                             float *ci) {
    /* Radians per sample; the sign de-rotates the carrier. */
    const double alpha = -2.0 * LORA_PI * freq_bins * (double)bw_hz / (double)N
                       / (double)fs;
    for (uint32_t j = 0; j < os; j++) {
        wr[j] = (float)cos(alpha * (double)j);
        wi[j] = (float)sin(alpha * (double)j);
    }
    for (uint32_t k = 0; k < N; k++) {
        const double ph = alpha * (double)os * (double)k;
        const float c = (float)cos(ph), s = (float)sin(ph);
        /* lora__dechirp_fold multiplies by conj(ref), so fold the phasor in
         * conjugated to keep that contract. */
        cr[k] = refr[k] * c + refi[k] * s;
        ci[k] = refi[k] * c - refr[k] * s;
    }
}
/* Try each LDRO payload model, in order, on a bin stream.  Returns 0 on a
 * CRC-clean (or allowed CRC-off) decode. */
static int decode_models(const uint16_t *bins, size_t n_bins, uint8_t sf,
                         uint8_t cr, const bool *models, int n_models,
                         const lora_header_t *hdr, bool allow_crc_off,
                         lora_decode_result_t *out) {
    for (int m = 0; m < n_models; m++) {
        const bool ldro = models[m];
        const size_t n_total = lora_total_symbol_count(
            sf, cr, hdr->payload_len, hdr->has_crc, ldro);
        if (n_total == 0 || n_bins < n_total)
            continue;
        lora_decode_result_t r;
        if (lora_decode_symbols(bins, n_total, sf, cr, ldro, &r) == 0
            && (r.crc_ok || (!r.has_crc && allow_crc_off))) {
            *out = r;
            return 0;
        }
    }
    return 1;
}

/* Five bins around the dechirped tone hold the signal; the rest of the
 * spectrum is the noise reference. */
enum { SNR_SIGNAL_BINS = 5 };

/* In-band SNR from the per-symbol spectrum powers: sum the tone's five-bin
 * neighbourhood, subtract the noise expected there, and divide by the per-bin
 * noise power and N.  The result is averaged in linear power.  It saturates
 * near 20 dB where residual tone leakage sets the floor. */
static float estimate_snr_db(const float *sig, const float *tot, size_t n_syms,
                             uint32_t N) {
    if (!sig || !tot || n_syms == 0 || N <= SNR_SIGNAL_BINS)
        return 0.0f;
    double sum = 0.0;
    const double noise_bins = (double)(N - SNR_SIGNAL_BINS);
    for (size_t i = 0; i < n_syms; i++) {
        const double total = (double)tot[i];
        const double signal = (double)sig[i];
        const double npb = (total - signal) / noise_bins;
        if (npb <= 1e-30)
            continue;
        const double est = (signal - (double)SNR_SIGNAL_BINS * npb) / npb
                           / (double)N;
        if (est > 0.0)
            sum += est;
    }
    return (float)(10.0 * log10(sum / (double)n_syms + 1e-30));
}

static void fill_decode_metadata(lora_decode_result_t *out,
                                 const acq_scratch_t *sc, uint8_t sf,
                                 uint32_t N, size_t n_all, double cfo_bins,
                                 uint32_t bw_hz) {
    const size_t n_total = lora_total_symbol_count(
        sf, out->cr, (uint8_t)out->payload_len, out->has_crc, out->ldro);
    const size_t n_use = (n_total > 0 && n_total <= n_all) ? n_total : n_all;
    out->snr_db = estimate_snr_db(sc->snr_sig, sc->snr_tot, n_use, N);
    out->freq_offset_hz = (float)(cfo_bins * (double)bw_hz / (double)N);
}

/* LDRO payload models to try, in order (D10).  The SX1262's (sf, bw) rule
 * comes first.  At SF11 and SF12 the other model follows, for a transmitter
 * that does not follow the rule.  Trying the wrong model first spends a CRC
 * test and can accept a wrong-model collision before the correct decode.
 * Returns the model count. */
static int ldro_models(uint8_t sf, uint32_t bw_hz, uint8_t cr, bool models[2]) {
    const lora_params_t probe = lora_params(sf, bw_hz, cr);
    models[0] = lora_ldro(&probe);
    models[1] = !models[0];
    return (sf >= 11) ? 2 : 1;
}

/* Decode the frame from its fixed timing and carrier.  ``raw_re/raw_im`` is
 * the packet from the anchor, ``n_cap`` samples, which sit ``base_off``
 * samples into the decoded window.
 *
 * The carrier correction ``cfo_frac`` is carried by two small tables the
 * dechirp consumes (build_cfo_tables), so the samples are read in place: no
 * window buffer, no rotation pass, and the preamble before ``ds_rel`` is
 * never touched.  That costs ``N + os`` trig evaluations instead of two per
 * sample across the packet.
 *
 * The sync word and the 8-symbol header are read first; the payload follows
 * only for a valid header.
 * Returns 0 and fills ``*out`` on a CRC-clean decode, 1 otherwise. */
int lora__decode_frame(
    const float *raw_re, const float *raw_im, size_t n_cap, size_t ds_rel,
    size_t preamble_len, float cfo_frac, uint32_t N, uint32_t os,
    acq_scratch_t *sc, uint32_t fs, lora_decode_result_t *out, double eps,
    double shift, size_t base_off, const lora_params_t *params,
    bool allow_tracker) {
    const uint8_t sf = params->sf, cr = params->cr;
    const uint32_t bw_hz = params->bw_hz;
    const size_t sps = (size_t)N * os;
    bool models[2];
    const int n_models = ldro_models(sf, bw_hz, cr, models);
    uint16_t hbins[8];
    uint16_t all_bins[MAX_SYMBOLS];

    size_t header_span = 0;
    if (!lora__size_mul(8, sps, &header_span) || ds_rel > n_cap
        || header_span >= n_cap - ds_rel)
        return 1;

#ifdef LIBLORA_PROFILE
    lora__prof.n_grid_entries++;
#endif
    const double t_tab = PROF_T0();
    build_cfo_tables((double)cfo_frac, N, os, bw_hz, fs, sc->refr, sc->refi,
                     sc->gwr, sc->gwi, sc->gcr, sc->gci);
    PROF_ACC(cfo_table_s, t_tab);

    const double t_ext = PROF_T0();
    uint16_t sbins[2];
    const size_t n_sb =
        extract_sync_spectra(raw_re, raw_im, n_cap, preamble_len * sps, N, os,
                             sc->gcr, sc->gci, sc->gwr, sc->gwi, sc->plan,
                             sc->mr, sc->mi, sc->fr, sc->fi, sbins,
                             sc->sync_mag, eps, shift, base_off);
    if (n_sb < 2)
        return 1;
#ifdef LIBLORA_PROFILE
    lora__prof.n_sync_checked++;
#endif
    const int sync_word =
        lora__match_sync(params, sbins, sc->sync_mag, sc->sync_mag + N);
    if (sync_word < 0)
        return 1;
#ifdef LIBLORA_PROFILE
    lora__prof.n_sync_pass++;
#endif

    const size_t n_hbins =
        extract_bins(raw_re, raw_im, n_cap, ds_rel, 8, N, os, sc->gcr, sc->gci,
                     sc->gwr, sc->gwi, sc->plan, sc->mr, sc->mi, sc->fr,
                     sc->fi, hbins, NULL, NULL, eps, shift, base_off);
    PROF_ACC(extract_s, t_ext);
    if (n_hbins < 8)
        return 1;

    lora_header_t hdr;
    if (lora_decode_header(hbins, 8, sf, &hdr) != 0)
        return 1;
#ifdef LIBLORA_PROFILE
    lora__prof.n_header_pass++;
    if (!hdr.has_crc)
        lora__prof.n_header_no_crc++;
#endif

    size_t n_total_max = 0;
    size_t n_total_min = SIZE_MAX;
    for (int m = 0; m < n_models; m++) {
        const size_t t = lora_total_symbol_count(sf, cr, hdr.payload_len,
                                                 hdr.has_crc, models[m]);
        if (t > n_total_max)
            n_total_max = t;
        if (t < n_total_min)
            n_total_min = t;
    }
    if (n_total_max > MAX_SYMBOLS)
        return 1;

    const double t_ext2 = PROF_T0();
    const size_t n_all =
        extract_bins(raw_re, raw_im, n_cap, ds_rel, n_total_max, N, os,
                     sc->gcr, sc->gci, sc->gwr, sc->gwi, sc->plan, sc->mr,
                     sc->mi, sc->fr, sc->fi, all_bins, sc->snr_sig,
                     sc->snr_tot, eps, shift, base_off);
    PROF_ACC(extract_s, t_ext2);
    if (n_all < n_total_min)
        return 1;

    const double t_fec = PROF_T0();
    const int drc = decode_models(all_bins, n_all, sf, cr, models, n_models,
                                  &hdr, params->allow_crc_off, out);
    PROF_ACC(fec_s, t_fec);
    if (drc == 0) {
        out->sync_word = (uint8_t)sync_word;
        fill_decode_metadata(out, sc, sf, N, n_all, (double)cfo_frac, bw_hz);
        return 0;
    }

    /* The ordinary decode failed.  A drifting carrier can cross payload-bin
     * boundaries that the one-shot preamble estimate leaves behind; read the
     * residual slope and retry the payload with its bins corrected. */
    if (!allow_tracker || sf < 11)
        return 1;
    const size_t n_trk =
        lora__extract_fracs(raw_re, raw_im, n_cap, ds_rel, n_all, N, os, sc->gcr,
                      sc->gci, sc->gwr, sc->gwi, sc->plan, sc->mr, sc->mi,
                      sc->fr, sc->fi, sc->frac, eps, shift, base_off);
    if (n_trk < n_total_min
        || !lora__track_corrections(sc->frac, n_trk, sc->ramp, sc->keep, sc->work,
                              sc->corr))
        return 1;
    /* Check the correction across the longest LDRO payload range, not only
     * the shorter model's symbols. */
    const size_t n_corr = n_trk < n_total_max ? n_trk : n_total_max;
    int changed = 0;
    for (size_t i = 8; i < n_corr; i++)
        if (sc->corr[i] != 0)
            changed = 1;
    if (!changed)
        return 1;
    const size_t end = n_trk < n_all ? n_trk : n_all;
    for (size_t i = 8; i < end; i++) {
        int v = ((int)all_bins[i] - sc->corr[i]) % (int)N;
        if (v < 0)
            v += (int)N;
        all_bins[i] = (uint16_t)v;
    }
    if (decode_models(all_bins, n_all, sf, cr, models, n_models, &hdr,
                      params->allow_crc_off, out) != 0)
        return 1;
    const size_t n_total = lora_total_symbol_count(
        sf, out->cr, (uint8_t)out->payload_len, out->has_crc, out->ldro);
    const size_t last = (n_total > 0 && n_total <= n_trk) ? n_total - 1
                                                          : n_trk - 1;
    out->tracked = true;
    out->drift_bins = sc->corr[last];
    out->sync_word = (uint8_t)sync_word;
    fill_decode_metadata(out, sc, sf, N, n_all, (double)cfo_frac, bw_hz);
    return 0;
}
/* Decode one preamble candidate on a decimated signal: the joint SFD frame
 * timing, the fractional-CFO/timing correction, then the symbol chain.
 * No ladder and no vote.  Returns 0 and fills *out on a CRC-clean decode, 1
 * otherwise. */
int lora__decode_one_candidate(const float *sr, const float *si, size_t n,
                                size_t coarse, uint32_t N, uint32_t os,
                                const lora_params_t *params, uint32_t fs,
                                acq_scratch_t *sc, lora_decode_result_t *out,
                                double eps, bool allow_tracker,
                                const double *known_sfd) {
    const size_t sps = (size_t)N * os;
#ifdef LIBLORA_PROFILE
    lora__prof.n_candidates++;
#endif
    size_t preamble = 0;
    size_t data_start = 0;
    double data_frac = 0.0;
    float cfo_frac = 0.0f;
    int pre_len = 0;
    const double sfd_over = (params->sf <= 6) ? 4.25 : 2.25;
    if (lora__estimate_frame_start(sr, si, n, coarse, N, os, sfd_over, sc, &pre_len,
                             &preamble, &data_start, &data_frac, &cfo_frac, eps,
                             known_sfd) != 0)
        return 1;

    /* The joint solve knows the SFD offset only to half a symbol, and the
     * two down-chirps can tie under interference.  Resolve the alias from
     * the eight-symbol header block, measured with no CRC, before any
     * payload decode.  This is a frame-timing fact, not a search over CRC
     * (D7), so it does not change the CRC-test count. */
    const long long move = lora__best_alias(sr, si, n, data_start, N, os, sc);
    if (move != 0) {
        const long long p2 = (long long)preamble + move;
        const long long d2 = (long long)data_start + move;
        if (p2 >= 0 && d2 >= 0) {
            preamble = (size_t)p2;
            data_start = (size_t)d2;
            cfo_frac = lora__fold_bin(cfo_frac - (float)move * (float)N / (float)sps,
                                N);
        }
    }

    const size_t ds_rel = data_start - preamble;
    const size_t n_cap = (preamble < n) ? (n - preamble) : 0;
    size_t header_span = 0;
    if (!lora__size_mul(8, sps, &header_span) || ds_rel > n_cap
        || header_span >= n_cap - ds_rel)
        return 1;

    lora_decode_result_t r;
    const double t_grid = PROF_T0();
    const int rc = lora__decode_frame(sr + preamble, si + preamble, n_cap, ds_rel,
                                (size_t)pre_len, cfo_frac, N, os, sc, fs, &r,
                                eps, data_frac, preamble, params,
                                allow_tracker);
    PROF_ACC(grid_s, t_grid);
    /* The frame decode allocates nothing, so it cannot fail: 0 decoded, 1
     * did not. */
    if (rc == 0) {
        *out = r;
        /* Frame positions in this decoded window.  The caller maps them to
         * the input; a fused clock read stretches them by (1 + eps). */
        const size_t n_total = lora_total_symbol_count(
            params->sf, r.cr, (uint8_t)r.payload_len, r.has_crc, r.ldro);
        /* The symbol boundary, not the read position: the read sits the
         * fold's phase centre, (os - 1) / 2 samples, early. */
        const double data = (double)data_start + data_frac
                          + (double)(os - 1) / 2.0;
        const double scale = 1.0 + eps;
        out->preamble_len = pre_len;
        out->data_start = (size_t)llround(data * scale);
        out->end = (size_t)llround(
            (data + (double)n_total * (double)sps) * scale);
        out->freq_offset_hz = (float)((double)out->freq_offset_hz / scale);
        return 0;
    }
    return 1;
}
