#pragma once

#include <cmath>
#include <cstddef>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#elif defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

// Low-level distance kernels.
//
// Each kernel has a portable scalar reference (`*_scalar`) used as the
// correctness oracle in tests, and a dispatched entry point (`l2sq`, `dot`)
// that selects a SIMD implementation when the target architecture supports
// one (ARM NEON on AArch64, AVX2+FMA on x86-64). The scalar tail handles any
// leftover dimensions that do not fill a vector register.
namespace vdb::distance {

// ---------------------------------------------------------------------------
// Scalar reference implementations
// ---------------------------------------------------------------------------

inline float l2sq_scalar(const float* a, const float* b, std::size_t d) {
  float acc = 0.0f;
  for (std::size_t i = 0; i < d; ++i) {
    const float diff = a[i] - b[i];
    acc += diff * diff;
  }
  return acc;
}

inline float dot_scalar(const float* a, const float* b, std::size_t d) {
  float acc = 0.0f;
  for (std::size_t i = 0; i < d; ++i) {
    acc += a[i] * b[i];
  }
  return acc;
}

// ---------------------------------------------------------------------------
// ARM NEON (AArch64)
// ---------------------------------------------------------------------------
#if defined(__aarch64__) || defined(_M_ARM64)

inline float l2sq_simd(const float* a, const float* b, std::size_t d) {
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 8 <= d; i += 8) {
    const float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
    const float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    s0 = vfmaq_f32(s0, d0, d0);
    s1 = vfmaq_f32(s1, d1, d1);
  }
  // Horizontal sum of all 8 lanes. vpadd_f32 adds pairs *within* each
  // argument, so first fold s0+s1 element-wise, then reduce pairwise twice.
  const float32x4_t sum = vaddq_f32(s0, s1);
  float32x2_t pairwise = vpadd_f32(vget_low_f32(sum), vget_high_f32(sum));
  pairwise = vpadd_f32(pairwise, pairwise);
  float acc = vget_lane_f32(pairwise, 0);
  for (; i < d; ++i) {
    const float diff = a[i] - b[i];
    acc += diff * diff;
  }
  return acc;
}

inline float dot_simd(const float* a, const float* b, std::size_t d) {
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 8 <= d; i += 8) {
    const float32x4_t a0 = vld1q_f32(a + i);
    const float32x4_t a1 = vld1q_f32(a + i + 4);
    const float32x4_t b0 = vld1q_f32(b + i);
    const float32x4_t b1 = vld1q_f32(b + i + 4);
    s0 = vfmaq_f32(s0, a0, b0);
    s1 = vfmaq_f32(s1, a1, b1);
  }
  // Horizontal sum of all 8 lanes. vpadd_f32 adds pairs *within* each
  // argument, so first fold s0+s1 element-wise, then reduce pairwise twice.
  const float32x4_t sum = vaddq_f32(s0, s1);
  float32x2_t pairwise = vpadd_f32(vget_low_f32(sum), vget_high_f32(sum));
  pairwise = vpadd_f32(pairwise, pairwise);
  float acc = vget_lane_f32(pairwise, 0);
  for (; i < d; ++i) {
    acc += a[i] * b[i];
  }
  return acc;
}

// ---------------------------------------------------------------------------
// x86-64 with AVX2 + FMA
// ---------------------------------------------------------------------------
#elif defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))

inline float l2sq_simd(const float* a, const float* b, std::size_t d) {
  __m256 s0 = _mm256_setzero_ps();
  __m256 s1 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 8 <= d; i += 8) {
    const __m256 a0 = _mm256_loadu_ps(a + i);
    const __m256 b0 = _mm256_loadu_ps(b + i);
    const __m256 a1 = _mm256_loadu_ps(a + i + 4);
    const __m256 b1 = _mm256_loadu_ps(b + i + 4);
    const __m256 d0 = _mm256_sub_ps(a0, b0);
    const __m256 d1 = _mm256_sub_ps(a1, b1);
    s0 = _mm256_fmadd_ps(d0, d0, s0);
    s1 = _mm256_fmadd_ps(d1, d1, s1);
  }
  const __m256 sum = _mm256_add_ps(s0, s1);
  __m128 h = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
  h = _mm_add_ps(h, _mm_movehl_ps(h, h));
  h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
  float acc = _mm_cvtss_f32(h);
  for (; i < d; ++i) {
    const float diff = a[i] - b[i];
    acc += diff * diff;
  }
  return acc;
}

inline float dot_simd(const float* a, const float* b, std::size_t d) {
  __m256 s0 = _mm256_setzero_ps();
  __m256 s1 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 8 <= d; i += 8) {
    const __m256 a0 = _mm256_loadu_ps(a + i);
    const __m256 b0 = _mm256_loadu_ps(b + i);
    const __m256 a1 = _mm256_loadu_ps(a + i + 4);
    const __m256 b1 = _mm256_loadu_ps(b + i + 4);
    s0 = _mm256_fmadd_ps(a0, b0, s0);
    s1 = _mm256_fmadd_ps(a1, b1, s1);
  }
  const __m256 sum = _mm256_add_ps(s0, s1);
  __m128 h = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
  h = _mm_add_ps(h, _mm_movehl_ps(h, h));
  h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
  float acc = _mm_cvtss_f32(h);
  for (; i < d; ++i) {
    acc += a[i] * b[i];
  }
  return acc;
}

#endif  // SIMD selection

// ---------------------------------------------------------------------------
// Dispatched entry points
// ---------------------------------------------------------------------------

inline float l2sq(const float* a, const float* b, std::size_t d) {
#if defined(__aarch64__) || defined(_M_ARM64)
  return l2sq_simd(a, b, d);
#elif defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
  return l2sq_simd(a, b, d);
#else
  return l2sq_scalar(a, b, d);
#endif
}

inline float dot(const float* a, const float* b, std::size_t d) {
#if defined(__aarch64__) || defined(_M_ARM64)
  return dot_simd(a, b, d);
#elif defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
  return dot_simd(a, b, d);
#else
  return dot_scalar(a, b, d);
#endif
}

inline float l2(const float* a, const float* b, std::size_t d) {
  return std::sqrt(l2sq(a, b, d));
}

// Cosine similarity of two vectors; 0.0 if either has zero norm.
inline float cosine_similarity(const float* a, const float* b, std::size_t d) {
  const float dot_ab = dot(a, b, d);
  const float norm_a = std::sqrt(dot(a, a, d));
  const float norm_b = std::sqrt(dot(b, b, d));
  if (norm_a == 0.0f || norm_b == 0.0f) return 0.0f;
  return dot_ab / (norm_a * norm_b);
}

// Cosine distance = 1 - similarity, in the range [0, 2].
inline float cosine_distance(const float* a, const float* b, std::size_t d) {
  return 1.0f - cosine_similarity(a, b, d);
}

}  // namespace vdb::distance