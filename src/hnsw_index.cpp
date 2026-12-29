#include "vdb/hnsw_index.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>

#include "vdb/distance.h"

namespace vdb {

HnswIndex::HnswIndex(std::size_t dim, Metric metric, HnswParams params)
    : dim_(dim), metric_(metric), params_(params), rng_(params.seed) {
  if (dim == 0) {
    throw std::invalid_argument("HnswIndex: dim must be > 0");
  }
  if (params.m == 0) {
    throw std::invalid_argument("HnswIndex: m must be > 0");
  }
  if (params.ef_construction == 0) {
    throw std::invalid_argument("HnswIndex: ef_construction must be > 0");
  }
  if (params.ef_search == 0) {
    throw std::invalid_argument("HnswIndex: ef_search must be > 0");
  }
  level_multiplier_ = 1.0 / std::log(static_cast<double>(params.m));
}

float HnswIndex::raw_distance(const float* a, const float* b) const {
  switch (metric_) {
    case Metric::kL2:
      return distance::l2sq(a, b, dim_);
    case Metric::kInnerProduct:
      return -distance::dot(a, b, dim_);
    case Metric::kCosine:
      // Both operands are pre-normalized (stored on insert, query on search),
      // so cosine similarity is just the inner product.
      return 1.0f - distance::dot(a, b, dim_);
  }
  return 0.0f;
}

float HnswIndex::distance_to_slot(const float* query, slot_t slot) const {
  return raw_distance(query, data_.data() + static_cast<std::size_t>(slot) * dim_);
}

HnswIndex::slot_t HnswIndex::random_level() {
  // Level ~ floor(-ln(U) * multiplier), U uniform in (0, 1]. This yields a
  // geometric distribution: most nodes at level 0, exponentially fewer higher.
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  double u = dist(rng_);
  if (u <= 0.0) u = std::numeric_limits<double>::min();
  const int level = static_cast<int>(std::floor(-std::log(u) * level_multiplier_));
  return static_cast<slot_t>(level);
}

std::size_t HnswIndex::max_connections(int level) const {
  return level == 0 ? params_.m * 2 : params_.m;
}

std::vector<HnswIndex::slot_t> HnswIndex::select_neighbors(
    const float* query, const std::vector<slot_t>& candidates, std::size_t m) const {
  std::vector<slot_t> result;
  if (candidates.empty() || m == 0) {
    return result;
  }

  // Sort candidates by distance to the query, closest first.
  std::vector<std::pair<float, slot_t>> dists;
  dists.reserve(candidates.size());
  for (slot_t c : candidates) {
    dists.emplace_back(raw_distance(query, data_.data() + static_cast<std::size_t>(c) * dim_), c);
  }
  std::sort(dists.begin(), dists.end());

  result.reserve(m);
  for (const auto& [d, c] : dists) {
    if (result.size() >= m) break;
    // Keep `c` only if no already-selected neighbor `r` is closer to `c` than
    // the query is. This prunes redundant edges and keeps the graph navigable.
    bool keep = true;
    const float* cv = data_.data() + static_cast<std::size_t>(c) * dim_;
    for (slot_t r : result) {
      const float d_cr = raw_distance(
          cv, data_.data() + static_cast<std::size_t>(r) * dim_);
      if (d_cr < d) {
        keep = false;
        break;
      }
    }
    if (keep) result.push_back(c);
  }
  return result;
}

std::vector<std::pair<float, HnswIndex::slot_t>> HnswIndex::search_layer(
    const float* query, const std::vector<slot_t>& entry_points, int level,
    std::size_t ef) const {
  const std::size_t ll = static_cast<std::size_t>(level);

  // Per-thread scratch so concurrent searches do not race on the visited set.
  thread_local std::vector<std::uint32_t> stamp_buf;
  thread_local std::uint32_t stamp_counter = 0;
  if (stamp_buf.size() < slot_count_) {
    stamp_buf.resize(slot_count_, 0);
  }
  if (++stamp_counter == 0) {  // wrapped: reset all marks
    std::fill(stamp_buf.begin(), stamp_buf.end(), 0);
    stamp_counter = 1;
  }
  const std::uint32_t cur_stamp = stamp_counter;
  // NOTE: a lambda's operator() is const by default; C++ has no explicit
  // `const` lambda-specifier (only `mutable`), so none is written here.
  auto seen = [&](slot_t s) {
    return stamp_buf[static_cast<std::size_t>(s)] == cur_stamp;
  };
  auto mark = [&](slot_t s) {
    stamp_buf[static_cast<std::size_t>(s)] = cur_stamp;
  };

  using Candidate = std::pair<float, slot_t>;
  // Min-heap of nodes still to explore (closest on top).
  auto cand_cmp = [](const Candidate& a, const Candidate& b) {
    return a.first > b.first;
  };
  std::priority_queue<Candidate, std::vector<Candidate>, decltype(cand_cmp)> cands(cand_cmp);
  // Max-heap of the current top-ef results (worst on top).
  auto res_cmp = [](const Candidate& a, const Candidate& b) {
    return a.first < b.first;
  };
  std::priority_queue<Candidate, std::vector<Candidate>, decltype(res_cmp)> results(res_cmp);

  auto consider = [&](slot_t s) {
    if (seen(s)) return;
    mark(s);
    const float d = raw_distance(query, data_.data() + static_cast<std::size_t>(s) * dim_);
    cands.emplace(d, s);
    if (results.size() < ef || d < results.top().first) {
      results.emplace(d, s);
      if (results.size() > ef) results.pop();
    }
  };

  for (slot_t e : entry_points) {
    consider(e);
  }

  while (!cands.empty()) {
    const auto [cd, cs] = cands.top();
    if (results.size() >= ef && cd > results.top().first) {
      break;  // no remaining candidate can improve the result set
    }
    cands.pop();
    for (slot_t n : graph_[cs][ll]) {
      consider(n);
    }
  }

  std::vector<Candidate> out;
  out.reserve(results.size());
  while (!results.empty()) {
    out.push_back(results.top());
    results.pop();
  }
  std::sort(out.begin(), out.end());  // ascending by distance
  return out;
}

Result<void> HnswIndex::insert(vector_id_t id, const float* vector) {
  if (vector == nullptr) {
    return Result<void>::error("insert: null vector");
  }
  if (id_to_slot_.contains(id)) {
    return Result<void>::error("insert: duplicate id " + std::to_string(id));
  }

  // Allocate a slot and store the vector (normalized for cosine).
  const slot_t slot = static_cast<slot_t>(slot_count_++);
  data_.resize(data_.size() + dim_);
  slot_ids_.push_back(id);
  alive_.push_back(0);
  id_to_slot_[id] = slot;

  float* dst = data_.data() + static_cast<std::size_t>(slot) * dim_;
  if (metric_ == Metric::kCosine) {
    float norm = 0.0f;
    for (std::size_t i = 0; i < dim_; ++i) norm += vector[i] * vector[i];
    norm = std::sqrt(norm);
    if (norm > 0.0f) {
      const float inv = 1.0f / norm;
      for (std::size_t i = 0; i < dim_; ++i) dst[i] = vector[i] * inv;
    } else {
      std::copy(vector, vector + dim_, dst);
    }
  } else {
    std::copy(vector, vector + dim_, dst);
  }

  // Assign a level and create empty neighbor lists for it.
  const int level = static_cast<int>(random_level());
  graph_.emplace_back();
  graph_.back().resize(static_cast<std::size_t>(level) + 1);

  // The very first node becomes the entry point.
  if (entry_point_ == kNoSlot) {
    entry_point_ = slot;
    entry_level_ = level;
    alive_[slot] = 1;
    ++live_count_;
    return Result<void>::ok();
  }

  // Prepare the (possibly normalized) query used for graph construction.
  std::vector<float> query_buf;
  const float* q = vector;
  if (metric_ == Metric::kCosine) {
    query_buf.assign(vector, vector + dim_);
    float norm = 0.0f;
    for (std::size_t i = 0; i < dim_; ++i) norm += query_buf[i] * query_buf[i];
    norm = std::sqrt(norm);
    if (norm > 0.0f) {
      const float inv = 1.0f / norm;
      for (std::size_t i = 0; i < dim_; ++i) query_buf[i] *= inv;
    }
    q = query_buf.data();
  }

  // Greedy descent from the top layer down to (level + 1), ef = 1.
  slot_t curr = entry_point_;
  float curr_dist = raw_distance(q, data_.data() + static_cast<std::size_t>(curr) * dim_);
  for (int l = entry_level_; l > level; --l) {
    const std::size_t ll = static_cast<std::size_t>(l);
    bool improved = true;
    while (improved) {
      improved = false;
      for (slot_t n : graph_[curr][ll]) {
        const float d = raw_distance(q, data_.data() + static_cast<std::size_t>(n) * dim_);
        if (d < curr_dist) {
          curr = n;
          curr_dist = d;
          improved = true;
        }
      }
    }
  }

  // Connect the new node at each layer from min(level, entry_level_) down to 0.
  const int start = std::min(level, entry_level_);
  for (int l = start; l >= 0; --l) {
    const std::size_t ll = static_cast<std::size_t>(l);

    std::vector<slot_t> entry{curr};
    auto candidates = search_layer(q, entry, l, params_.ef_construction);

    std::vector<slot_t> cand_slots;
    cand_slots.reserve(candidates.size());
    for (const auto& [d, s] : candidates) cand_slots.push_back(s);

    const std::size_t m = max_connections(l);
    auto selected = select_neighbors(q, cand_slots, m);

    // Link new node -> selected neighbors.
    graph_[slot][ll] = selected;

    // Link selected -> new node (bidirectional), pruning if over capacity.
    for (slot_t n : selected) {
      graph_[n][ll].push_back(slot);
      if (graph_[n][ll].size() > m) {
        graph_[n][ll] = select_neighbors(
            data_.data() + static_cast<std::size_t>(n) * dim_, graph_[n][ll], m);
      }
    }

    // Best candidate becomes the entry point for the next (lower) layer.
    if (!candidates.empty()) {
      curr = candidates.front().second;
      curr_dist = candidates.front().first;
    }
  }

  // Promote this node as the global entry point if it sits higher.
  if (level > entry_level_) {
    entry_point_ = slot;
    entry_level_ = level;
  }

  alive_[slot] = 1;
  ++live_count_;
  return Result<void>::ok();
}

Result<void> HnswIndex::remove(vector_id_t id) {
  auto it = id_to_slot_.find(id);
  if (it == id_to_slot_.end()) {
    return Result<void>::error("remove: unknown id " + std::to_string(id));
  }
  const slot_t slot = it->second;
  id_to_slot_.erase(it);
  if (alive_[static_cast<std::size_t>(slot)]) {
    alive_[static_cast<std::size_t>(slot)] = 0;
    --live_count_;
  }
  return Result<void>::ok();
}

bool HnswIndex::contains(vector_id_t id) const {
  auto it = id_to_slot_.find(id);
  return it != id_to_slot_.end() &&
         alive_[static_cast<std::size_t>(it->second)] != 0;
}

std::vector<SearchHit> HnswIndex::search(const float* query, std::size_t k) const {
  std::vector<SearchHit> out;
  if (query == nullptr || k == 0 || entry_point_ == kNoSlot || live_count_ == 0) {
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

  const std::size_t ef = std::max(params_.ef_search, k);

  // Greedy descent through the upper layers to find the best layer-0 entry.
  slot_t curr = entry_point_;
  float curr_dist = raw_distance(q, data_.data() + static_cast<std::size_t>(curr) * dim_);
  for (int l = entry_level_; l > 0; --l) {
    const std::size_t ll = static_cast<std::size_t>(l);
    bool improved = true;
    while (improved) {
      improved = false;
      for (slot_t n : graph_[curr][ll]) {
        const float d = raw_distance(q, data_.data() + static_cast<std::size_t>(n) * dim_);
        if (d < curr_dist) {
          curr = n;
          curr_dist = d;
          improved = true;
        }
      }
    }
  }

  // Beam search at layer 0.
  std::vector<slot_t> entry{curr};
  auto results = search_layer(q, entry, 0, ef);

  // Emit the top-k live results (removed nodes stay in the graph but are
  // skipped here; a future compaction pass would reclaim their slots).
  for (const auto& [d, s] : results) {
    if (!alive_[static_cast<std::size_t>(s)]) continue;
    out.push_back(SearchHit{slot_ids_[static_cast<std::size_t>(s)], d});
    if (out.size() >= k) break;
  }
  return out;
}

}  // namespace vdb