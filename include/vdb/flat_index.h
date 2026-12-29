#pragma once

#include <unordered_map>
#include <vector>

#include "vdb/index.h"
#include "vdb/result.h"
#include "vdb/types.h"

namespace vdb {

// Exact brute-force index.
//
// Stores vectors in a single contiguous row-major buffer and scans every live
// vector per query. It is O(n * d) per query but is always exact, which makes
// it both a fast path for small collections and the ground-truth oracle used
// to validate the approximate indexes.
//
// Memory model: vectors occupy fixed-size "slots". Removal marks a slot dead
// and pushes it onto a free list so subsequent inserts can reuse it.
class FlatIndex final : public Index {
 public:
  // Throws std::invalid_argument if dim == 0.
  FlatIndex(std::size_t dim, Metric metric);

  Result<void> insert(vector_id_t id, const float* vector) override;
  Result<void> remove(vector_id_t id) override;
  bool contains(vector_id_t id) const override;
  std::vector<SearchHit> search(const float* query, std::size_t k) const override;

  std::size_t size() const override { return live_count_; }
  std::size_t dim() const override { return dim_; }
  Metric metric() const override { return metric_; }

  // Reserves capacity for approximately `n` vectors (avoids reallocation).
  void reserve(std::size_t n);

 private:
  // Metric distance from an (already normalized, for cosine) query to a slot.
  float distance_to_slot(const float* query, std::size_t slot) const;

  const std::size_t dim_;
  const Metric metric_;

  std::vector<float> data_;  // slot_count_ * dim_ floats, row-major
  std::vector<vector_id_t> ids_;
  std::vector<char> alive_;
  std::unordered_map<vector_id_t, std::size_t> id_to_slot_;
  std::vector<std::size_t> free_slots_;

  std::size_t slot_count_ = 0;
  std::size_t live_count_ = 0;
};

}  // namespace vdb