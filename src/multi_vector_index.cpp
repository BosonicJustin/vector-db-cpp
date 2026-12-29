#include "vdb/multi_vector_index.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace vdb {

MultiVectorIndex::MultiVectorIndex(std::size_t dim) : dim_(dim) {
  if (dim == 0) throw std::runtime_error("MultiVectorIndex: dim must be > 0");
}

std::size_t MultiVectorIndex::add_document(
    const std::vector<std::vector<float>>& token_vectors) {
  for (const auto& v : token_vectors) {
    if (v.size() != dim_)
      throw std::runtime_error("MultiVectorIndex: token vector dim mismatch");
  }
  const std::size_t doc = doc_offsets_.size();
  doc_offsets_.push_back(token_count_);
  doc_counts_.push_back(token_vectors.size());
  for (const auto& v : token_vectors) {
    data_.insert(data_.end(), v.begin(), v.end());
    ++token_count_;
  }
  return doc;
}

std::size_t MultiVectorIndex::add_document_flat(const float* vectors, std::size_t count) {
  const std::size_t doc = doc_offsets_.size();
  doc_offsets_.push_back(token_count_);
  doc_counts_.push_back(count);
  data_.insert(data_.end(), vectors, vectors + count * dim_);
  token_count_ += count;
  return doc;
}

void MultiVectorIndex::get_document(std::size_t doc, const float** data,
                                    std::size_t* count) const {
  if (doc >= doc_offsets_.size()) {
    if (data) *data = nullptr;
    if (count) *count = 0;
    return;
  }
  if (data) *data = data_.data() + doc_offsets_[doc] * dim_;
  if (count) *count = doc_counts_[doc];
}

std::vector<MvHit> MultiVectorIndex::search(
    const std::vector<std::vector<float>>& query, std::size_t k) const {
  std::vector<MvHit> hits;
  if (query.empty() || k == 0 || num_docs() == 0) return hits;

  const float neg_inf = -std::numeric_limits<float>::infinity();
  hits.reserve(num_docs());

  // Per-document scoring is independent — the loop body is the unit a threaded
  // or pruned (HNSW-over-tokens) implementation would parallelize / skip.
  for (std::size_t doc = 0; doc < num_docs(); ++doc) {
    const float* dstart = data_.data() + doc_offsets_[doc] * dim_;
    const std::size_t dcount = doc_counts_[doc];
    if (dcount == 0) {
      hits.push_back(MvHit{doc, neg_inf});
      continue;
    }
    float score = 0.0f;
    for (const auto& qv : query) {
      float best = neg_inf;
      for (std::size_t j = 0; j < dcount; ++j) {
        const float* dv = dstart + j * dim_;
        float dot = 0.0f;
        for (std::size_t t = 0; t < dim_; ++t) dot += qv[t] * dv[t];
        if (dot > best) best = dot;
      }
      score += best;
    }
    hits.push_back(MvHit{doc, score});
  }

  const std::size_t kk = std::min(k, hits.size());
  auto by_score_desc = [](const MvHit& a, const MvHit& b) { return a.score > b.score; };
  if (kk < hits.size()) {
    std::nth_element(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(kk - 1),
                     hits.end(), by_score_desc);
  }
  std::sort(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(kk), by_score_desc);
  hits.resize(kk);
  return hits;
}

void MultiVectorIndex::save(const std::string& path) const {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("MultiVectorIndex::save: cannot open " + path);
  const char magic[8] = {'V', 'D', 'B', 'M', 'V', 'X', '1', '\0'};
  const std::uint64_t dim = dim_;
  const std::uint64_t nd = doc_offsets_.size();
  const std::uint64_t tc = token_count_;
  out.write(magic, 8);
  out.write(reinterpret_cast<const char*>(&dim), 8);
  out.write(reinterpret_cast<const char*>(&nd), 8);
  out.write(reinterpret_cast<const char*>(&tc), 8);
  out.write(reinterpret_cast<const char*>(doc_offsets_.data()),
            static_cast<std::streamsize>(nd * sizeof(std::uint64_t)));
  out.write(reinterpret_cast<const char*>(doc_counts_.data()),
            static_cast<std::streamsize>(nd * sizeof(std::uint64_t)));
  out.write(reinterpret_cast<const char*>(data_.data()),
            static_cast<std::streamsize>(data_.size() * sizeof(float)));
  if (!out) throw std::runtime_error("MultiVectorIndex::save: write failed");
}

MultiVectorIndex MultiVectorIndex::load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("MultiVectorIndex::load: cannot open " + path);
  char magic[8] = {0};
  in.read(magic, 8);
  if (!in || std::memcmp(magic, "VDBMVX1", 7) != 0)
    throw std::runtime_error("MultiVectorIndex::load: bad magic (not a vdb index?)");
  std::uint64_t dim = 0, nd = 0, tc = 0;
  in.read(reinterpret_cast<char*>(&dim), 8);
  in.read(reinterpret_cast<char*>(&nd), 8);
  in.read(reinterpret_cast<char*>(&tc), 8);
  if (!in || dim == 0) throw std::runtime_error("MultiVectorIndex::load: bad header");
  MultiVectorIndex idx(static_cast<std::size_t>(dim));
  idx.doc_offsets_.resize(static_cast<std::size_t>(nd));
  idx.doc_counts_.resize(static_cast<std::size_t>(nd));
  in.read(reinterpret_cast<char*>(idx.doc_offsets_.data()),
          static_cast<std::streamsize>(nd * sizeof(std::uint64_t)));
  in.read(reinterpret_cast<char*>(idx.doc_counts_.data()),
          static_cast<std::streamsize>(nd * sizeof(std::uint64_t)));
  idx.data_.resize(static_cast<std::size_t>(tc) * static_cast<std::size_t>(dim));
  idx.token_count_ = static_cast<std::size_t>(tc);
  in.read(reinterpret_cast<char*>(idx.data_.data()),
          static_cast<std::streamsize>(idx.data_.size() * sizeof(float)));
  if (!in) throw std::runtime_error("MultiVectorIndex::load: truncated file");
  return idx;
}

}  // namespace vdb