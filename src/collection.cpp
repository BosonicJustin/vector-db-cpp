#include "vdb/collection.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "vdb/flat_index.h"
#include "vdb/hnsw_index.h"

namespace vdb {

Result<std::unique_ptr<Collection>> Collection::create(const CollectionConfig& config) {
  if (config.dim == 0) {
    return Result<std::unique_ptr<Collection>>::error(
        "CollectionConfig: dim must be > 0");
  }

  std::unique_ptr<Index> index;
  try {
    switch (config.index_type) {
      case IndexType::kFlat:
        index = std::make_unique<FlatIndex>(config.dim, config.metric);
        break;
      case IndexType::kHnsw:
        index = std::make_unique<HnswIndex>(config.dim, config.metric, config.hnsw);
        break;
    }
  } catch (const std::exception& e) {
    return Result<std::unique_ptr<Collection>>::error(
        std::string("Collection::create failed: ") + e.what());
  }

  auto collection = std::unique_ptr<Collection>(new Collection(std::move(index)));
  collection->index_type_ = config.index_type;
  return Result<std::unique_ptr<Collection>>::ok(std::move(collection));
}

Result<void> Collection::insert(vector_id_t id, const float* vector) {
  return index_->insert(id, vector);
}

Result<void> Collection::insert(vector_id_t id, std::span<const float> vector) {
  return index_->insert(id, vector.data());
}

Result<void> Collection::remove(vector_id_t id) {
  return index_->remove(id);
}

bool Collection::contains(vector_id_t id) const {
  return index_->contains(id);
}

std::vector<SearchHit> Collection::search(const float* query, std::size_t k) const {
  return index_->search(query, k);
}

std::vector<SearchHit> Collection::search(std::span<const float> query, std::size_t k) const {
  return index_->search(query.data(), k);
}

std::size_t Collection::size() const {
  return index_->size();
}

std::size_t Collection::dim() const {
  return index_->dim();
}

Metric Collection::metric() const {
  return index_->metric();
}

IndexType Collection::index_type() const {
  return index_type_;
}

void Collection::set_ef_search(std::size_t ef) {
  if (index_type_ == IndexType::kHnsw) {
    static_cast<HnswIndex*>(index_.get())->set_ef_search(ef);
  }
}

}  // namespace vdb