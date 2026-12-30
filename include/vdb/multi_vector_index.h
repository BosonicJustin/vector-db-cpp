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
// Production features: per-document tombstone deletes, per-document
// metadata attributes, and filtered search (conjunction of equality /
// existence / numeric-range clauses evaluated before scoring).
//
// Throughput-headroom design (so later optimization is a swap, not a rewrite):
//   - Flat buffer + ranges: cache-friendly scans, no per-vector allocation.
//   - Per-document scoring is independent => embarrassingly parallel.
//   - `search()` is implementation-agnostic: an ANN/pruned path (e.g. an HNSW
//     index over token vectors, then MaxSim re-rank of survivors) can replace
//     the brute-force scan behind this same signature.
//   - Vectors are addressed purely by (offset, dimension); a quantized store
//     (int8 + per-vector scales) can replace the float buffer later without
//     touching document ranges or the public interface.

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace vdb {

struct MvHit {
  std::size_t doc = 0;
  float score = 0.0f;  // MaxSim dot-product score (higher = better)
};

// Per-document metadata attributes (string -> string), used for filtered
// search. Keep values small; the whole map is persisted with the index.
using MvMeta = std::map<std::string, std::string>;

// A filter is a conjunction of clauses; a document must satisfy every clause
// to be scored. Numeric clauses compare parsed doubles (unparseable values
// never match).
struct MvFilter {
  enum class Op { kEq, kNe, kExists, kMissing, kGte, kLte };
  struct Clause {
    std::string key;
    std::string value;
    Op op = Op::kEq;
  };
  std::vector<Clause> clauses;
  bool empty() const { return clauses.empty(); }
};

// True iff `meta` satisfies every clause of `f` (empty filter = match all).
bool mv_matches(const MvMeta& meta, const MvFilter& f);

class MultiVectorIndex {
 public:
  explicit MultiVectorIndex(std::size_t dim);

  std::size_t dimension() const { return dim_; }
  std::size_t num_docs() const { return doc_offsets_.size(); }   // incl. dead
  std::size_t num_alive() const;
  std::size_t num_token_vectors() const { return token_count_; }
  bool empty() const { return num_docs() == 0; }

  // Append a document from its ordered token vectors (each length `dim_`)
  // and optional metadata. Returns the assigned doc id. Throws if a vector
  // has the wrong dimension.
  std::size_t add_document(const std::vector<std::vector<float>>& token_vectors,
                           const MvMeta& meta = {});

  // Append a document from a flat block of `count` vectors of length dim_.
  // (Avoids re-flattening when the caller already has contiguous storage.)
  std::size_t add_document_flat(const float* vectors, std::size_t count);

  // Tombstone delete: marks the document dead (ids stay stable; search skips
  // dead docs). No-op for out-of-range ids. Space is reclaimed only by
  // compaction (not yet implemented — see docs/production-readiness.md).
  void remove(std::size_t doc);
  bool alive(std::size_t doc) const;

  // Metadata access. Out-of-range ids yield an empty map.
  void set_meta(std::size_t doc, const std::string& key, const std::string& value);
  const MvMeta& get_meta(std::size_t doc) const;

  // Brute-force MaxSim top-k over live documents matching `filter`.
  // `query` is a set of dim_-dim token vectors. Runs on hardware_concurrency
  // worker threads (per-document scoring is independent). Results are
  // deterministic: equal scores break by doc id.
  std::vector<MvHit> search(const std::vector<std::vector<float>>& query,
                            std::size_t k) const;

  // Same, with an explicit worker-thread count (0 = hardware concurrency).
  // threads=1 is the sequential reference path; both give identical results.
  std::vector<MvHit> search(const std::vector<std::vector<float>>& query,
                            std::size_t k, std::size_t threads) const;

  // Same, restricted to documents matching `filter`.
  std::vector<MvHit> search(const std::vector<std::vector<float>>& query,
                            std::size_t k, std::size_t threads,
                            const MvFilter& filter) const;

  // Read-only access to a document's token vectors (for re-rank / debugging).
  // Returns a pointer to the first vector + the count.
  void get_document(std::size_t doc, const float** data, std::size_t* count) const;

  // --- persistence ---
  // Writes the index (dimension, per-doc ranges, liveness, metadata, and the
  // flat token-vector buffer) to a binary file; load() reconstructs it and
  // also reads version-1 files (no liveness/metadata). Throws
  // std::runtime_error on I/O or format problems.
  void save(const std::string& path) const;
  static MultiVectorIndex load(const std::string& path);

 private:
  std::size_t dim_;
  std::vector<float> data_;               // all token vectors, row-major
  std::vector<std::size_t> doc_offsets_;  // doc -> starting token index
  std::vector<std::size_t> doc_counts_;   // doc -> token count
  std::vector<char> alive_;               // doc -> live?
  std::vector<MvMeta> meta_;              // doc -> metadata
  std::size_t token_count_ = 0;
};

}  // namespace vdb