/* sync_opt.h -- the receivers' --sync option.
 *
 * The value is a comma-separated list of sync bytes, or "any".  The list
 * replaces the default set (the private byte 0x12).  "any" accepts every
 * byte; the decode still reports the one it matched.
 *
 * Header-only so the tools share one copy without a new library entry point.
 */

#ifndef LIBLORA_TOOLS_SYNC_OPT_H
#define LIBLORA_TOOLS_SYNC_OPT_H

#include "liblora/liblora.h"

#include <stdlib.h>
#include <string.h>

/* Parse a --sync value into the receiver's accept set.  Returns 0, or -1 on
 * an empty list or a value outside 0..255.  On error the set is unchanged. */
static inline int tool_parse_sync(const char *val, lora_params_t *p) {
    if (!strcmp(val, "any")) {
        lora_sync_accept_all(p);
        return 0;
    }
    uint8_t set[sizeof(p->sync_accept)];
    memset(set, 0, sizeof(set));
    const char *s = val;
    int n = 0;
    while (*s) {
        char *end = NULL;
        const long w = strtol(s, &end, 0);
        if (end == s || w < 0 || w > 0xFF || (*end && *end != ','))
            return -1;
        set[w >> 3] |= (uint8_t)(1u << (w & 7));
        n++;
        if (*end == ',' && !end[1])
            return -1; /* a trailing comma names no byte */
        s = *end ? end + 1 : end;
    }
    if (n == 0)
        return -1;
    memcpy(p->sync_accept, set, sizeof(set));
    return 0;
}

/* Parse a single sync byte to send.  Returns 0, or -1 if out of range. */
static inline int tool_parse_sync_tx(const char *val, lora_params_t *p) {
    char *end = NULL;
    const long w = strtol(val, &end, 0);
    if (end == val || *end || w < 0 || w > 0xFF)
        return -1;
    p->sync_word = (uint8_t)w;
    return 0;
}

#endif
