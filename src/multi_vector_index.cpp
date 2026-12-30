#include "vdb/multi_vector_index.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>

#include "vdb/distance.h"

namespace vdb {

namespace {

// MaxSim score of a single document's token-vector block. Uses the dispatched
// SIMD dot kernel (NEON / AVX2 / scalar).
float score_doc(const std::vector<std::vector<float>>& query, const float* dstart,
                std::size_t dcount, std::size_t dim) {
  if (dcount == 0) return -std::numeric_limits<float>::infinity();
  float score = 0.0f;
  for (const auto& qv : query) {
    float best = -std::numeric_limits<float>::infinity();
    for (std::size_t j = 0; j < dcount; ++j) {
      const float d = distance::dot(qv.data(), dstart + j * dim, dim);
      if (d > best) best = d;
    }
    score += best;
  }
  return score;
}

// Deterministic top-k: score desc, then doc id asc for ties.
std::vector<MvHit> top_k(std::vector<MvHit> hits, std::size_t k) {
  const std::size_t kk = std::min(k, hits.size());
  auto cmp = [](const MvHit& a, const MvHit& b) {
    if (a.score != b.score) return a.score > b.score;
    return a.doc < b.doc;
  };
  if (kk < hits.size()) {
    std::nth_element(hits.begin(),
                     hits.begin() + static_cast<std::ptrdiff_t>(kk - 1), hits.end(), cmp);
  }
  std::sort(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(kk), cmp);
  hits.resize(kk);
  return hits;
}

// Numeric compare helper for kGte/kLte clauses. Unparseable input = no match.
bool numeric_compare(const std::string& have, const std::string& want,
                     MvFilter::Op op) {
  double a = 0.0, b = 0.0;
  if (std::from_chars(have.data(), have.data() + have.size(), a).ec !=
      std::errc{})
    return false;
  if (std::from_chars(want.data(), want.data() + want.size(), b).ec !=
      std::errc{})
    return false;
  return op == MvFilter::Op::kGte ? (a >= b) : (a <= b);
}

}  // namespace

bool mv_matches(const MvMeta& meta, const MvFilter& f) {
  for (const auto& c : f.clauses) {
    const auto it = meta.find(c.key);
    switch (c.op) {
      case MvFilter::Op::kEq:
        if (it == meta.end() || it->second != c.value) return false;
        break;
      case MvFilter::Op::kNe:
        if (it != meta.end() && it->second == c.value) return false;
        break;
      case MvFilter::Op::kExists:
        if (it == meta.end()) return false;
        break;
      case MvFilter::Op::kMissing:
        if (it != meta.end()) return false;
        break;
      case MvFilter::Op::kGte:
      case MvFilter::Op::kLte:
        if (it == meta.end() || !numeric_compare(it->second, c.value, c.op))
          return false;
        break;
    }
  }
  return true;
}

MultiVectorIndex::MultiVectorIndex(std::size_t dim) : dim_(dim) {
  if (dim == 0) throw std::runtime_error("MultiVectorIndex: dim must be > 0");
}

std::size_t MultiVectorIndex::add_document(
    const std::vector<std::vector<float>>& token_vectors, const MvMeta& meta) {
  for (const auto& v : token_vectors) {
    if (v.size() != dim_)
      throw std::runtime_error("MultiVectorIndex: token vector dim mismatch");
  }
  const std::size_t doc = doc_offsets_.size();
  doc_offsets_.push_back(token_count_);
  doc_counts_.push_back(token_vectors.size());
  alive_.push_back(1);
  meta_.push_back(meta);
  for (const auto& v : token_vectors) {
    data_.insert(data_.end(), v.begin(), v.end());
    ++token_count_;
  }
  return doc;
}

std::size_t MultiVectorIndex::add_document_flat(const float* vectors,
                                                std::size_t count) {
  const std::size_t doc = doc_offsets_.size();
  doc_offsets_.push_back(token_count_);
  doc_counts_.push_back(count);
  alive_.push_back(1);
  meta_.emplace_back();
  data_.insert(data_.end(), vectors, vectors + count * dim_);
  token_count_ += count;
  return doc;
}

void MultiVectorIndex::remove(std::size_t doc) {
  if (doc < alive_.size()) alive_[doc] = 0;
}

bool MultiVectorIndex::alive(std::size_t doc) const {
  return doc < alive_.size() && alive_[doc] != 0;
}

std::size_t MultiVectorIndex::num_alive() const {
  std::size_t n = 0;
  for (char a : alive_)
    if (a) ++n;
  return n;
}

void MultiVectorIndex::set_meta(std::size_t doc, const std::string& key,
                                const std::string& value) {
  if (doc < meta_.size()) meta_[doc][key] = value;
}

const MvMeta& MultiVectorIndex::get_meta(std::size_t doc) const {
  static const MvMeta kEmpty;
  if (doc >= meta_.size()) return kEmpty;
  return meta_[doc];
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
  return search(query, k, 0, MvFilter{});
}

std::vector<MvHit> MultiVectorIndex::search(
    const std::vector<std::vector<float>>& query, std::size_t k,
    std::size_t threads) const {
  return search(query, k, threads, MvFilter{});
}

std::vector<MvHit> MultiVectorIndex::search(
    const std::vector<std::vector<float>>& query, std::size_t k,
    std::size_t threads, const MvFilter& filter) const {
  std::vector<MvHit> hits;
  if (query.empty() || k == 0 || num_docs() == 0) return hits;

  const std::size_t nd = num_docs();
  unsigned hw = std::thread::hardware_concurrency();
  std::size_t T = threads > 0 ? threads : (hw ? hw : 1u);
  if (T > nd) T = nd;

  auto eligible = [&](std::size_t doc) {
    return alive_[doc] != 0 && (filter.empty() || mv_matches(meta_[doc], filter));
  };

  if (T <= 1) {
    // Sequential reference path.
    hits.reserve(nd);
    for (std::size_t doc = 0; doc < nd; ++doc) {
      if (!eligible(doc)) continue;
      const float* dstart = data_.data() + doc_offsets_[doc] * dim_;
      hits.push_back(
          MvHit{doc, score_doc(query, dstart, doc_counts_[doc], dim_)});
    }
    return top_k(std::move(hits), k);
  }

  // Parallel: workers pull contiguous blocks of documents off a shared
  // counter and score them; the per-doc hits are merged exactly afterwards.
  // (Per-document scores are deterministic, so the merge is reproducible.)
  std::vector<std::vector<MvHit>> local(T);
  std::atomic<std::size_t> next_doc(0);
  const std::size_t block = std::max<std::size_t>(1, nd / (T * 4));

  std::vector<std::thread> pool;
  pool.reserve(T);
  for (std::size_t t = 0; t < T; ++t) {
    pool.emplace_back([&, t]() {
      std::vector<MvHit>& mine = local[t];
      for (std::size_t b = next_doc.fetch_add(block); b < nd;
           b = next_doc.fetch_add(block)) {
        const std::size_t end = std::min(b + block, nd);
        for (std::size_t doc = b; doc < end; ++doc) {
          if (!eligible(doc)) continue;
          const float* dstart = data_.data() + doc_offsets_[doc] * dim_;
          mine.push_back(
              MvHit{doc, score_doc(query, dstart, doc_counts_[doc], dim_)});
        }
      }
    });
  }
  for (auto& th : pool) th.join();

  hits.reserve(nd);
  for (auto& v : local) hits.insert(hits.end(), v.begin(), v.end());
  return top_k(std::move(hits), k);
}

// --- persistence -----------------------------------------------------------
// V2 layout: magic | dim | nd | tc | alive[nd] | meta (nd × count×(klen,k,vlen,v))
//            | offsets[nd] | counts[nd] | data[tc*dim]
// V1 layout (legacy): magic | dim | nd | tc | offsets[nd] | counts[nd] | data
//   → loaded as all-alive, empty metadata.

void MultiVectorIndex::save(const std::string& path) const {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("MultiVectorIndex::save: cannot open " + path);
  const char magic[8] = {'V', 'D', 'B', 'M', 'V', 'X', '2', '\0'};
  const std::uint64_t dim = dim_;
  const std::uint64_t nd = doc_offsets_.size();
  const std::uint64_t tc = token_count_;
  out.write(magic, 8);
  out.write(reinterpret_cast<const char*>(&dim), 8);
  out.write(reinterpret_cast<const char*>(&nd), 8);
  out.write(reinterpret_cast<const char*>(&tc), 8);
  out.write(alive_.data(), static_cast<std::streamsize>(alive_.size()));
  for (std::size_t d = 0; d < meta_.size(); ++d) {
    const std::uint64_t n = meta_[d].size();
    out.write(reinterpret_cast<const char*>(&n), 8);
    for (const auto& [k, v] : meta_[d]) {
      const std::uint64_t kl = k.size(), vl = v.size();
      out.write(reinterpret_cast<const char*>(&kl), 8);
      out.write(k.data(), static_cast<std::streamsize>(kl));
      out.write(reinterpret_cast<const char*>(&vl), 8);
      out.write(v.data(), static_cast<std::streamsize>(vl));
    }
  }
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
  const bool v2 = in && std::memcmp(magic, "VDBMVX2", 7) == 0;
  const bool v1 = in && std::memcmp(magic, "VDBMVX1", 7) == 0;
  if (!v1 && !v2)
    throw std::runtime_error("MultiVectorIndex::load: bad magic (not a vdb index?)");

  std::uint64_t dim = 0, nd = 0, tc = 0;
  in.read(reinterpret_cast<char*>(&dim), 8);
  in.read(reinterpret_cast<char*>(&nd), 8);
  in.read(reinterpret_cast<char*>(&tc), 8);
  if (!in || dim == 0) throw std::runtime_error("MultiVectorIndex::load: bad header");
  MultiVectorIndex idx(static_cast<std::size_t>(dim));
  idx.doc_offsets_.resize(static_cast<std::size_t>(nd));
  idx.doc_counts_.resize(static_cast<std::size_t>(nd));
  idx.alive_.assign(static_cast<std::size_t>(nd), 1);
  idx.meta_.resize(static_cast<std::size_t>(nd));

  if (v2) {
    in.read(idx.alive_.data(), static_cast<std::streamsize>(nd));
    for (std::size_t d = 0; d < nd && in; ++d) {
      std::uint64_t n = 0;
      in.read(reinterpret_cast<char*>(&n), 8);
      for (std::uint64_t i = 0; i < n && in; ++i) {
        std::uint64_t kl = 0, vl = 0;
        in.read(reinterpret_cast<char*>(&kl), 8);
        std::string k(static_cast<std::size_t>(kl), '\0');
        in.read(k.data(), static_cast<std::streamsize>(kl));
        in.read(reinterpret_cast<char*>(&vl), 8);
        std::string v(static_cast<std::size_t>(vl), '\0');
        in.read(v.data(), static_cast<std::streamsize>(vl));
        if (!in) break;
        idx.meta_[d][std::move(k)] = std::move(v);
      }
    }
  }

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