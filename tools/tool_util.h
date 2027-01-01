/* tool_util.h -- small helpers shared by the host diagnostic tools.
 *
 * Header-only so the tools share one copy without a new library entry point.
 */

#ifndef LIBLORA_TOOLS_TOOL_UTIL_H
#define LIBLORA_TOOLS_TOOL_UTIL_H

#include <time.h>

/* Monotonic wall-clock seconds. */
static inline double tool_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#endif
