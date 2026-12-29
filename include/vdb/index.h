#pragma once

#include <cstddef>
#include <vector>

#include "vdb/result.h"
#include "vdb/types.h"

namespace vdb {

// Common interface implemented by every index. `Collection` programs against
// this so callers can switch between exact and approximate indexes freely.
class Index {
 public:
  virtual ~Index() = default;

  // Inserts (or replaces nothing -- duplicate ids are rejected) a vector.
  virtual Result<void> insert(vector_id_t id, const float* vector) = 0;

  // Marks a vector as removed. The id can be re-inserted afterwards.
  virtual Result<void> remove(vector_id_t id) = 0;

  // True if `id` is currently present and not removed.
  virtual bool contains(vector_id_t id) const = 0;

  // Returns up to `k` nearest vectors, sorted by ascending distance.
  virtual std::vector<SearchHit> search(const float* query, std::size_t k) const = 0;

  // Number of live (non-removed) vectors.
  virtual std::size_t size() const = 0;

  virtual std::size_t dim() const = 0;
  virtual Metric metric() const = 0;

  Index(const Index&) = delete;
  Index& operator=(const Index&) = delete;

 protected:
  Index() = default;
};

}  // namespace vdb