#ifndef LIBLORA_H
#define LIBLORA_H

#define LIBLORA_VERSION_MAJOR 0
#define LIBLORA_VERSION_MINOR 1
#define LIBLORA_VERSION_PATCH 0

/* Threading and ownership contract.
 *
 * Pure functions (common, modulation, demodulation) hold no mutable state and
 * are safe to call from any thread.  Caller-owned buffers and handles are
 * never shared unless the caller shares them.
 *
 * Acquisition reuses per-thread scratch and filter caches for the life of the
 * calling thread.  A thread runs one acquisition at a time against that cache;
 * a nested call allocates its own scratch instead of borrowing it.  Different
 * threads do not share mutable state.  This lets independent radio channels
 * run on separate threads without a lock.
 *
 * Opaque handles (FFT plans, streaming detectors) are caller-owned and
 * single-threaded.  A handle must not be used from two threads at once, and
 * independent handles share nothing.  Freeing a handle releases everything it
 * allocated.  The per-thread acquisition cache is not freed at thread exit:
 * a thread that decoded calls lora_thread_cache_release() before it ends.
 *
 * LIBLORA_PROFILE builds add process-global counters.  They are a
 * measurement aid and are not thread-safe: concurrent decode threads race on
 * them.  A single decode worker thread, as on the Pluto, is safe to profile.
 */

#include "liblora/acquire.h"
#include "liblora/common.h"
#include "liblora/demod.h"
#include "liblora/fft.h"
#include "liblora/mod.h"

#endif /* LIBLORA_H */
