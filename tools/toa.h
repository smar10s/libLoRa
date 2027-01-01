/* toa.h -- LoRa time on air, for the benchmark tools.
 *
 * SX1261/2 datasheet Rev 1.2, section 6.1.4, explicit header with CRC.  The
 * preamble length comes from the configuration.  The datasheet adds 4.25
 * symbols at SF7-12 and 6.25 at SF5/6.  That covers the two sync symbols and
 * the SFD, and at SF5/6 the two extra symbols that follow it.  Do not add the
 * sync symbols again.
 *
 * Header-only so the tools share one copy without a new library entry point.
 */

#ifndef LIBLORA_TOOLS_TOA_H
#define LIBLORA_TOOLS_TOA_H

#include "liblora/liblora.h"

static inline double tool_time_on_air_s(const lora_params_t *p, size_t plen) {
    const size_t nsym = lora_total_symbol_count(p->sf, p->cr, (uint8_t)plen,
                                                true, lora_ldro(p));
    const double pre = (double)p->preamble_len + ((p->sf <= 6) ? 6.25 : 4.25);
    return (pre + (double)nsym) * (double)(1u << p->sf) / (double)p->bw_hz;
}

#endif
