#pragma once

#include <cstddef>
#include <cstdint>

namespace vdb {

// Identifier used by callers to label vectors. Reserved values are rejected.
using vector_id_t = std::uint64_t;
inline constexpr vector_id_t kInvalidId = ~std::uint64_t{0};

// Similarity metric.
//
// Regardless of the metric chosen, every search result is reported as a
// `distance` for which a SMALLER value means a closer / better match. This
// keeps result ordering consistent across metrics:
//
//   kL2            -> squared Euclidean distance, sum((a_i - b_i)^2)
//   kInnerProduct  -> distance = -dot(a, b)   (larger dot product => smaller distance)
//   kCosine        -> distance = 1 - cosine_similarity(a, b), in [0, 2]
enum class Metric {
  kL2,
  kInnerProduct,
  kCosine,
};

inline const char* to_string(Metric metric) {
  switch (metric) {
    case Metric::kL2:
      return "l2";
    case Metric::kInnerProduct:
      return "inner_product";
    case Metric::kCosine:
      return "cosine";
  }
  return "unknown";
}

// Available index implementations.
enum class IndexType {
  kFlat,  // Exact brute-force search (also the correctness oracle).
  kHnsw,  // Approximate graph-based search (HNSW).
};

inline const char* to_string(IndexType type) {
  switch (type) {
    case IndexType::kFlat:
      return "flat";
    case IndexType::kHnsw:
      return "hnsw";
  }
  return "unknown";
}

// A single search result.
struct SearchHit {
  vector_id_t id = kInvalidId;
  float distance = 0.0f;  // Smaller is better (see Metric).
};

}  // namespace vdb