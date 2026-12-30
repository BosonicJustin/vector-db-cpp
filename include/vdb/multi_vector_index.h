#pragma once

// Multi-vector (ColBERT-style) index.
//
// A ColBERT document is a SET of token vectors, and relevance is scored with
// late interaction (MaxSim):
//     score(Q, D) = sum_{i in Q} max_{j in D} (q_i . d_j)
//
// This index stores every token vector of every document in ONE flat,
// contiguous float buffer, with each document recorded as a (offset, count)
// range. Search is exact brute-force MaxSim — parallel (per-document
// scoring is independent), SIMD (dispatched dot kernels) and deterministic
// (ties break by doc id).
//
// Throughput-headroom design (so later optimization is a swap, not a rewrite):
//   - Flat buffer + ranges: cache-friendly scans, no per-vector allocation.
//   - Per-document scoring is independent => embarrassingly parallel (the loop
//     is structured so a threaded version drops in without interface changes).
//   - `search()` is implementation-agnostic: an ANN/pruned path (e.g. an HNSW
//     index over token vectors, then MaxSim re-rank of survivors) can replace
//     the brute-force scan behind this same signature.
//   - Vectors are addressed purely by (offset, dimension); a quantized store
//     (int8 + per-vector scales) can replace the float buffer later without
//     touching document ranges or the public interface.

#include <cstddef>
#include <string>
#include <vector>

namespace vdb {

struct MvHit {
  std::size_t doc = 0;
  float score = 0.0f;  // MaxSim dot-product score (higher = better)
};

class MultiVectorIndex {
 public:
  explicit MultiVectorIndex(std::size_t dim);

  std::size_t dimension() const { return dim_; }
  std::size_t num_docs() const { return doc_offsets_.size(); }
  std::size_t num_token_vectors() const { return token_count_; }
  bool empty() const { return num_docs() == 0; }

  // Append a document from its ordered token vectors (each length `dim_`).
  // Returns the assigned doc id. Throws if a vector has the wrong dimension.
  std::size_t add_document(const std::vector<std::vector<float>>& token_vectors);

  // Append a document from a flat block of `count` vectors of length dim_.
  // (Avoids re-flattening when the caller already has contiguous storage.)
  std::size_t add_document_flat(const float* vectors, std::size_t count);

  // Brute-force MaxSim top-k. `query` is a set of dim_-dim token vectors.
  // Runs on hardware_concurrency worker threads (per-document scoring is
  // independent). Results are deterministic: equal scores break by doc id.
  std::vector<MvHit> search(const std::vector<std::vector<float>>& query,
                            std::size_t k) const;

  // Same, with an explicit worker-thread count (0 = hardware concurrency).
  // threads=1 is the sequential reference path; both give identical results.
  std::vector<MvHit> search(const std::vector<std::vector<float>>& query,
                            std::size_t k, std::size_t threads) const;

  // Read-only access to a document's token vectors (for re-rank / debugging).
  // Returns a pointer to the first vector + the count.
  void get_document(std::size_t doc, const float** data, std::size_t* count) const;

  // --- persistence ---
  // Writes the index (dimension, per-doc ranges, and the flat token-vector
  // buffer) to a binary file; load() reconstructs it. Throws std::runtime_error
  // on I/O or format problems.
  void save(const std::string& path) const;
  static MultiVectorIndex load(const std::string& path);

 private:
  std::size_t dim_;
  std::vector<float> data_;               // all token vectors, row-major
  std::vector<std::size_t> doc_offsets_;  // doc -> starting token index
  std::vector<std::size_t> doc_counts_;   // doc -> token count
  std::size_t token_count_ = 0;
};

}  // namespace vdb