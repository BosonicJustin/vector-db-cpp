#include "vdb/flat_index.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "vdb/distance.h"

namespace vdb {

FlatIndex::FlatIndex(std::size_t dim, Metric metric) : dim_(dim), metric_(metric) {
  if (dim == 0) {
    throw std::invalid_argument("FlatIndex: dim must be > 0");
  }
}

void FlatIndex::reserve(std::size_t n) {
  data_.reserve(n * dim_);
  ids_.reserve(n);
  alive_.reserve(n);
  id_to_slot_.reserve(n * 2);  // above the load factor to avoid early rehash
}

float FlatIndex::distance_to_slot(const float* query, std::size_t slot) const {
  const float* v = data_.data() + slot * dim_;
  switch (metric_) {
    case Metric::kL2:
      return distance::l2sq(query, v, dim_);
    case Metric::kInnerProduct:
      return -distance::dot(query, v, dim_);
    case Metric::kCosine:
      // Stored vectors are L2-normalized on insert and the query is normalized
      // by the caller, so cosine similarity reduces to a plain inner product.
      return 1.0f - distance::dot(query, v, dim_);
  }
  return 0.0f;
}

Result<void> FlatIndex::insert(vector_id_t id, const float* vector) {
  if (vector == nullptr) {
    return Result<void>::error("insert: null vector");
  }
  if (id_to_slot_.contains(id)) {
    return Result<void>::error("insert: duplicate id " + std::to_string(id));
  }

  std::size_t slot;
  if (!free_slots_.empty()) {
    slot = free_slots_.back();
    free_slots_.pop_back();
    ids_[slot] = id;  // slot is reused: refresh the stored id
  } else {
    slot = slot_count_++;
    ids_.push_back(id);
    alive_.push_back(0);
    data_.resize(slot_count_ * dim_);
  }

  id_to_slot_[id] = slot;
  alive_[slot] = 1;
  ++live_count_;

  float* dst = data_.data() + slot * dim_;
  if (metric_ == Metric::kCosine) {
    float norm = 0.0f;
    for (std::size_t i = 0; i < dim_; ++i) norm += vector[i] * vector[i];
    norm = std::sqrt(norm);
    if (norm > 0.0f) {
      const float inv = 1.0f / norm;
      for (std::size_t i = 0; i < dim_; ++i) dst[i] = vector[i] * inv;
    } else {
      std::copy(vector, vector + dim_, dst);  // zero vector stays zero
    }
  } else {
    std::copy(vector, vector + dim_, dst);
  }
  return Result<void>::ok();
}

Result<void> FlatIndex::remove(vector_id_t id) {
  auto it = id_to_slot_.find(id);
  if (it == id_to_slot_.end()) {
    return Result<void>::error("remove: unknown id " + std::to_string(id));
  }
  const std::size_t slot = it->second;
  id_to_slot_.erase(it);
  if (alive_[slot]) {
    alive_[slot] = 0;
    --live_count_;
    free_slots_.push_back(slot);
  }
  return Result<void>::ok();
}

bool FlatIndex::contains(vector_id_t id) const {
  auto it = id_to_slot_.find(id);
  return it != id_to_slot_.end() && alive_[it->second] != 0;
}

std::vector<SearchHit> FlatIndex::search(const float* query, std::size_t k) const {
  std::vector<SearchHit> out;
  if (query == nullptr || k == 0 || live_count_ == 0) {
    return out;
  }

  // Normalize the query once for cosine.
  std::vector<float> query_buf;
  const float* q = query;
  if (metric_ == Metric::kCosine) {
    query_buf.assign(query, query + dim_);
    float norm = 0.0f;
    for (std::size_t i = 0; i < dim_; ++i) norm += query_buf[i] * query_buf[i];
    norm = std::sqrt(norm);
    if (norm > 0.0f) {
      const float inv = 1.0f / norm;
      for (std::size_t i = 0; i < dim_; ++i) query_buf[i] *= inv;
    }
    q = query_buf.data();
  }

  // Gather (distance, slot) for every live vector, then partial-sort the top k.
  std::vector<std::pair<float, std::size_t>> dists;
  dists.reserve(live_count_);
  for (std::size_t slot = 0; slot < slot_count_; ++slot) {
    if (!alive_[slot]) continue;
    dists.emplace_back(distance_to_slot(q, slot), slot);
  }

  const std::size_t kk = std::min(k, dists.size());
  if (kk < dists.size()) {
    std::nth_element(dists.begin(), dists.begin() + (kk - 1), dists.end());
  }
  std::sort(dists.begin(), dists.begin() + static_cast<std::ptrdiff_t>(kk));

  out.reserve(kk);
  for (std::size_t i = 0; i < kk; ++i) {
    out.push_back(SearchHit{ids_[dists[i].second], dists[i].first});
  }
  return out;
}

}  // namespace vdb