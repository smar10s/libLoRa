/* rng.h -- deterministic PRNG for the sweep tools.
 *
 * xoroshiro128+ seeded with SplitMix64.  Header-only so the tools share one
 * sequence definition without a new library entry point.
 */

#ifndef LIBLORA_TOOLS_RNG_H
#define LIBLORA_TOOLS_RNG_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define TOOL_RNG_PI 3.14159265358979323846

typedef struct {
    uint64_t s[2]; /* xoroshiro128+ state */
} tool_rng_t;

static inline uint32_t tool_rng_next(tool_rng_t *r) {
    const uint64_t s0 = r->s[0];
    uint64_t s1 = r->s[1];
    const uint32_t result = (uint32_t)((s0 + s1) >> 32);
    s1 ^= s0;
    r->s[0] = ((s0 << 55) | (s0 >> 9)) ^ s1 ^ (s1 << 14);
    r->s[1] = (s1 << 36) | (s1 >> 28);
    return result;
}

static inline void tool_rng_seed(tool_rng_t *r, uint64_t seed) {
    /* SplitMix64 to initialise from a single seed. */
    seed += 0x9E3779B97F4A7C15ull;
    seed = (seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9ull;
    seed = (seed ^ (seed >> 27)) * 0x94D049BB133111EBull;
    r->s[0] = seed ^ (seed >> 31);
    seed += 0x9E3779B97F4A7C15ull;
    seed = (seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9ull;
    seed = (seed ^ (seed >> 27)) * 0x94D049BB133111EBull;
    r->s[1] = seed ^ (seed >> 31);
    if (r->s[0] == 0 && r->s[1] == 0)
        r->s[0] = 1;
}

/* Box-Muller: two independent N(0,1) per call. */
static inline void tool_rng_gaussian_pair(tool_rng_t *r, float *g0, float *g1) {
    const float u1 = ((float)(tool_rng_next(r) >> 8) + 0.5f) / 16777216.0f;
    const float u2 = (float)(tool_rng_next(r) >> 8) / 16777216.0f;
    const float radius = sqrtf(-2.0f * logf(u1));
    const float theta = 2.0f * (float)TOOL_RNG_PI * u2;
    *g0 = radius * cosf(theta);
    *g1 = radius * sinf(theta);
}

static inline void tool_rng_bytes(tool_rng_t *r, uint8_t *buf, size_t n) {
    for (size_t i = 0; i < n; i++)
        buf[i] = (uint8_t)(tool_rng_next(r) & 0xFF);
}

#endif
