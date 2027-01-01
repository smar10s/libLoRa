/* phy_opt.h -- the tools' PHY command-line options.
 *
 * Header-only so the tools share one parser without a new library entry point.
 * Bandwidth is given in kHz on the command line and converted to Hz.
 */

#ifndef LIBLORA_TOOLS_PHY_OPT_H
#define LIBLORA_TOOLS_PHY_OPT_H

#include "liblora/liblora.h"

#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    TOOL_PHY_NONE = 0,
    TOOL_PHY_SF,
    TOOL_PHY_BW,
    TOOL_PHY_CR,
    TOOL_PHY_FS,
    TOOL_PHY_FREQ,
    TOOL_PHY_BAD = -1,
} tool_phy_opt_t;

typedef struct {
    uint8_t sf;
    uint32_t bw_hz;
    uint8_t cr;
    uint32_t fs;
    uint64_t freq;
} tool_phy_value_t;

static inline bool tool_phy_parse_u64(const char *s, uint64_t max,
                                      uint64_t *out) {
    if (!s || s[0] < '0' || s[0] > '9')
        return false;
    errno = 0;
    char *end = NULL;
    const unsigned long long v = strtoull(s, &end, 10);
    if (errno == ERANGE || end == s || *end || v > max)
        return false;
    *out = (uint64_t)v;
    return true;
}

/* Parse one --sf, --bw (kHz), --cr, --fs, or --freq option. */
static inline tool_phy_opt_t tool_parse_phy_opt(const char *arg,
                                                const char *val,
                                                tool_phy_value_t *out) {
    uint64_t v = 0;
    if (!strcmp(arg, "--sf")) {
        if (!tool_phy_parse_u64(val, 255, &v))
            return TOOL_PHY_BAD;
        out->sf = (uint8_t)v;
        return TOOL_PHY_SF;
    }
    if (!strcmp(arg, "--bw")) {
        if (!val || !*val)
            return TOOL_PHY_BAD;
        errno = 0;
        char *end = NULL;
        const double khz = strtod(val, &end);
        if (errno == ERANGE || end == val || *end || !(khz > 0.0))
            return TOOL_PHY_BAD;
        const double hz = khz * 1000.0;
        if (!(hz >= 1.0) || hz > (double)UINT32_MAX)
            return TOOL_PHY_BAD;
        out->bw_hz = (uint32_t)hz;
        return TOOL_PHY_BW;
    }
    if (!strcmp(arg, "--cr")) {
        if (!tool_phy_parse_u64(val, 255, &v))
            return TOOL_PHY_BAD;
        out->cr = (uint8_t)v;
        return TOOL_PHY_CR;
    }
    if (!strcmp(arg, "--fs")) {
        if (!tool_phy_parse_u64(val, UINT32_MAX, &v))
            return TOOL_PHY_BAD;
        out->fs = (uint32_t)v;
        return TOOL_PHY_FS;
    }
    if (!strcmp(arg, "--freq")) {
        if (!tool_phy_parse_u64(val, UINT64_MAX, &v))
            return TOOL_PHY_BAD;
        out->freq = v;
        return TOOL_PHY_FREQ;
    }
    return TOOL_PHY_NONE;
}

/* Apply a PHY option directly to a params struct and optional fs/freq
 * targets.  A NULL target leaves that option unrecognized.  Returns 1 when
 * consumed, 0 when unrecognized, and -1 for a bad PHY value. */
static inline int tool_apply_phy_opt(const char *arg, const char *val,
                                     lora_params_t *params, uint32_t *fs,
                                     uint64_t *freq) {
    tool_phy_value_t v;
    const tool_phy_opt_t opt = tool_parse_phy_opt(arg, val, &v);
    if (opt == TOOL_PHY_BAD)
        return -1;
    if (opt == TOOL_PHY_NONE)
        return 0;
    switch (opt) {
    case TOOL_PHY_SF:
        if (!params)
            return 0;
        params->sf = v.sf;
        return 1;
    case TOOL_PHY_BW:
        if (!params)
            return 0;
        params->bw_hz = v.bw_hz;
        return 1;
    case TOOL_PHY_CR:
        if (!params)
            return 0;
        params->cr = v.cr;
        return 1;
    case TOOL_PHY_FS:
        if (!fs)
            return 0;
        *fs = v.fs;
        return 1;
    case TOOL_PHY_FREQ:
        if (!freq)
            return 0;
        *freq = v.freq;
        return 1;
    default:
        return 0;
    }
}

#endif
