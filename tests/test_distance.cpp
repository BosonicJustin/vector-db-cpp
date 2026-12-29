#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "vdb/distance.h"

namespace {

using vdb::distance::cosine_distance;
using vdb::distance::cosine_similarity;
using vdb::distance::dot;
using vdb::distance::dot_scalar;
using vdb::distance::l2sq;
using vdb::distance::l2sq_scalar;

TEST(Distance, L2SqHandComputed) {
  const float a[] = {1, 2, 3};
  const float b[] = {4, 5, 6};
  EXPECT_FLOAT_EQ(l2sq(a, b, 3), 27.0f);
  EXPECT_FLOAT_EQ(l2sq_scalar(a, b, 3), 27.0f);
}

TEST(Distance, DotHandComputed) {
  const float a[] = {1, 2, 3};
  const float b[] = {4, 5, 6};
  EXPECT_FLOAT_EQ(dot(a, b, 3), 32.0f);
  EXPECT_FLOAT_EQ(dot_scalar(a, b, 3), 32.0f);
}

TEST(Distance, CosineKnownAngle) {
  const float a[] = {1, 0};
  const float b[] = {1, 1};
  const float expected = 1.0f / std::sqrt(2.0f);
  EXPECT_NEAR(cosine_similarity(a, b, 2), expected, 1e-6f);
  EXPECT_NEAR(cosine_distance(a, b, 2), 1.0f - expected, 1e-6f);
}

TEST(Distance, CosineParallelAndAntiparallel) {
  const float a[] = {2, 0, 0};
  const float b[] = {5, 0, 0};
  EXPECT_NEAR(cosine_similarity(a, b, 3), 1.0f, 1e-6f);
  const float c[] = {-5, 0, 0};
  EXPECT_NEAR(cosine_similarity(a, c, 3), -1.0f, 1e-6f);
}

TEST(Distance, CosineZeroVectorIsZeroSimilarity) {
  const float a[] = {0, 0};
  const float b[] = {1, 1};
  EXPECT_FLOAT_EQ(cosine_similarity(a, b, 2), 0.0f);
  EXPECT_FLOAT_EQ(cosine_distance(a, b, 2), 1.0f);
}

TEST(Distance, ZeroDimension) {
  const float a[] = {1.0f};
  EXPECT_FLOAT_EQ(l2sq(a, a, 0), 0.0f);
  EXPECT_FLOAT_EQ(dot(a, a, 0), 0.0f);
}

// The dispatched (possibly SIMD) kernels must agree with the scalar reference
// across many dimensions -- including sizes that do not fill a vector register
// -- and across many random inputs.
TEST(Distance, SimdMatchesScalarAcrossDims) {
  std::mt19937 rng(123);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const std::vector<std::size_t> dims = {
      1,   2,    3,    4,    5,    7,    8,    9,    15,   16,   17,
      31,  32,   33,   63,   64,   65,   100,  127,  128,  129,  255,
      256, 511,  512,  513};

  for (std::size_t d : dims) {
    std::vector<float> a(d), b(d);
    for (std::size_t i = 0; i < d; ++i) {
      a[i] = nd(rng);
      b[i] = nd(rng);
    }

    const float expected_l2 = l2sq_scalar(a.data(), b.data(), d);
    const float expected_dot = dot_scalar(a.data(), b.data(), d);
    const float got_l2 = l2sq(a.data(), b.data(), d);
    const float got_dot = dot(a.data(), b.data(), d);

    // Tolerance accounts for floating-point reassociation in the SIMD paths.
    const float tol_l2 = 1e-3f * (std::abs(expected_l2) + static_cast<float>(d));
    const float tol_dot = 1e-3f * (std::abs(expected_dot) + static_cast<float>(d));

    EXPECT_NEAR(got_l2, expected_l2, tol_l2) << "dim=" << d;
    EXPECT_NEAR(got_dot, expected_dot, tol_dot) << "dim=" << d;
  }
}

// Spot-check a few large dimensions where SIMD unrolling matters most.
TEST(Distance, SimdMatchesScalarLargeDims) {
  std::mt19937 rng(999);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (std::size_t d : {1024, 2048, 4096}) {
    std::vector<float> a(d), b(d);
    for (std::size_t i = 0; i < d; ++i) {
      a[i] = nd(rng);
      b[i] = nd(rng);
    }
    const float expected_l2 = l2sq_scalar(a.data(), b.data(), d);
    const float expected_dot = dot_scalar(a.data(), b.data(), d);
    const float tol = 1e-3f * (std::abs(expected_l2) + static_cast<float>(d));
    EXPECT_NEAR(l2sq(a.data(), b.data(), d), expected_l2, tol) << "dim=" << d;
    EXPECT_NEAR(dot(a.data(), b.data(), d), expected_dot, tol) << "dim=" << d;
  }
}

}  // namespace