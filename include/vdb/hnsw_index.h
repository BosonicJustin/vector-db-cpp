#pragma once

#include <cstdint>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

#include "vdb/index.h"
#include "vdb/result.h"
#include "vdb/types.h"

namespace vdb {

// Tunable parameters for the HNSW index.
struct HnswParams {
  std::size_t m = 16;                 // max neighbors per node (upper layers)
  std::size_t ef_construction = 200;  // build-time beam width
  std::size_t ef_search = 64;         // default search beam width (clamped to >= k)
  std::uint64_t seed = 42;            // RNG seed for level assignment
};

// Hierarchical Navigable Small World graph index.
// Reference: Malkov & Yashunin, "Efficient and robust approximate nearest
// neighbor search using Hierarchical Navigable Small World graphs" (2016).
//
// Provides high-recall approximate nearest neighbors with logarithmic-ish
// query time. Layer 0 holds every node and uses up to 2*m connections; upper
// layers are sparse express lanes used to navigate quickly to the right area.
//
// Threading: inserts mutate the graph and must be serialized by the caller.
// Searches are read-only and use per-thread scratch buffers, so concurrent
// searches on an unchanging graph are safe.
class HnswIndex final : public Index {
 public:
  // Throws std::invalid_argument for dim == 0 or non-positive parameters.
  HnswIndex(std::size_t dim, Metric metric, HnswParams params = {});

  Result<void> insert(vector_id_t id, const float* vector) override;
  Result<void> remove(vector_id_t id) override;
  bool contains(vector_id_t id) const override;
  std::vector<SearchHit> search(const float* query, std::size_t k) const override;

  std::size_t size() const override { return live_count_; }
  std::size_t dim() const override { return dim_; }
  Metric metric() const override { return metric_; }

  // Overrides the search beam width for subsequent searches (clamped to >= k).
  void set_ef_search(std::size_t ef) { params_.ef_search = ef; }

  // Introspection helpers (used by tests and the eval tool).
  std::size_t max_level() const {
    return entry_level_ < 0 ? 0 : static_cast<std::size_t>(entry_level_);
  }
  std::size_t num_slots() const { return slot_count_; }

 private:
  using slot_t = std::uint32_t;
  static constexpr slot_t kNoSlot = ~slot_t{0};

  // Metric distance between two dim-dimensional float vectors. For cosine,
  // both sides are expected to be pre-normalized (see insert/search).
  float raw_distance(const float* a, const float* b) const;
  float distance_to_slot(const float* query, slot_t slot) const;

  slot_t random_level();
  std::size_t max_connections(int level) const;

  // Best-first beam search within a single layer. Returns up to `ef` nearest
  // slots as (distance, slot) pairs sorted by ascending distance.
  std::vector<std::pair<float, slot_t>> search_layer(
      const float* query, const std::vector<slot_t>& entry_points, int level,
      std::size_t ef) const;

  // Neighbor-selection heuristic (paper algorithm 4): prune `candidates`
  // down to at most `m`, preferring close neighbors that are mutually
  // diverse rather than mutually redundant.
  std::vector<slot_t> select_neighbors(
      const float* query, const std::vector<slot_t>& candidates,
      std::size_t m) const;

  const std::size_t dim_;
  const Metric metric_;
  HnswParams params_;
  double level_multiplier_;  // 1 / ln(m), controls level distribution

  std::vector<float> data_;              // slot_count_ * dim_ floats, row-major
  std::vector<vector_id_t> slot_ids_;    // slot -> caller id
  std::vector<char> alive_;              // slot -> liveness flag
  std::unordered_map<vector_id_t, slot_t> id_to_slot_;

  // graph_[slot][level] = neighbor slots at that level. A slot's outer vector
  // has length (top_level + 1); levels are nested (a node present at level L
  // is present at every level <= L).
  std::vector<std::vector<std::vector<slot_t>>> graph_;

  slot_t entry_point_ = kNoSlot;
  int entry_level_ = -1;
  std::size_t slot_count_ = 0;
  std::size_t live_count_ = 0;

  std::mt19937_64 rng_;
};

}  // namespace vdb