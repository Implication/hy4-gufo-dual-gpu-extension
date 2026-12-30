/* Row i's Gumbel noise for a draw, the same on the host and the device:
 * -log(E) of an exponential E from 32 hashed bits. log1p keeps small E, the
 * likely winners, at full precision. The largest logit + temperature * noise is
 * a draw from softmax(logits / temperature), fixed by `seed`. */
#ifndef HY4FLASH_HY4_GUMBEL_H_
#define HY4FLASH_HY4_GUMBEL_H_

#include <math.h>
#include <stdint.h>

#if defined(__HIP__)
#define HY4_GUMBEL_FN __host__ __device__ inline
#else
#define HY4_GUMBEL_FN inline
#endif

HY4_GUMBEL_FN float Hy4Gumbel(uint64_t seed, uint32_t i) {
  uint64_t h = seed + ((uint64_t)i + 1) * 0x9E3779B97F4A7C15ull;
  h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
  h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
  h ^= h >> 31;
  const float v = ((float)(uint32_t)(h >> 32) + 0.5f) * 0x1p-32f;
  return -logf(-log1pf(-fminf(v, 0.99999994f)));
}

#endif  // HY4FLASH_HY4_GUMBEL_H_
