#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include "vdb/hnsw_index.h"
#include "vdb/index.h"
#include "vdb/result.h"
#include "vdb/types.h"

namespace vdb {

// Configuration for building a Collection.
struct CollectionConfig {
  std::size_t dim = 0;                              // vector dimensionality (> 0)
  Metric metric = Metric::kL2;                      // similarity metric
  IndexType index_type = IndexType::kHnsw;          // which index to use
  HnswParams hnsw;                                  // used when index_type == kHnsw
};

// High-level, ergonomic facade over an Index.
//
//   vdb::CollectionConfig cfg;
//   cfg.dim = 128;
//   cfg.metric = vdb::Metric::kCosine;
//   auto collection = vdb::Collection::create(cfg).value();
//   collection->insert(1, vector);
//   auto hits = collection->search(query, 10);
//
// Not internally synchronized: serialize inserts; concurrent searches on a
// stable graph are safe for the HNSW and Flat indexes.
class Collection {
 public:
  // Builds an index according to `config`. Returns an error (rather than
  // throwing) for invalid configurations such as dim == 0.
  static Result<std::unique_ptr<Collection>> create(const CollectionConfig& config);

  Collection(const Collection&) = delete;
  Collection& operator=(const Collection&) = delete;
  Collection(Collection&&) noexcept = default;
  Collection& operator=(Collection&&) noexcept = default;

  Result<void> insert(vector_id_t id, const float* vector);
  Result<void> insert(vector_id_t id, std::span<const float> vector);

  Result<void> remove(vector_id_t id);
  bool contains(vector_id_t id) const;

  std::vector<SearchHit> search(const float* query, std::size_t k) const;
  std::vector<SearchHit> search(std::span<const float> query, std::size_t k) const;

  std::size_t size() const;
  bool empty() const { return size() == 0; }
  std::size_t dim() const;
  Metric metric() const;
  IndexType index_type() const;

  // Tunes the HNSW search beam width. No-op for the flat index.
  void set_ef_search(std::size_t ef);

 private:
  explicit Collection(std::unique_ptr<Index> index) : index_(std::move(index)) {}

  std::unique_ptr<Index> index_;
  IndexType index_type_ = IndexType::kFlat;
};

}  // namespace vdb