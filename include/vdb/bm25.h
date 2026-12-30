#pragma once

// BM25 lexical ranking (the lexical half of hybrid search).
//
// A small, dependency-free Okapi BM25 over word tokens: add documents, then
// score a query against the inverted index. Used alongside the multi-vector
// MaxSim search; the two ranked lists are combined with reciprocal-rank
// fusion (rrf_fuse below), the standard hybrid-search recipe.
//
// Tokenization is deliberately simple: lowercase, split on non-alphanumerics.
// No stemming / stopword removal — BM25's IDF already downweights common
// terms, and keeping the token stream predictable keeps results testable.

#include <cstddef>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vdb {

class Bm25Index {
 public:
  struct Options {
    float k1 = 1.2f;  // term-frequency saturation
    float b = 0.75f;  // length normalization
  };

  // Appends `text` as document `doc` — ids are assigned in order, so `doc`
  // must equal num_docs(). There is no delete: hybrid callers drop removed
  // docs from fused results using the vector index's liveness flags.
  void add_document(std::size_t doc, const std::string& text);

  std::size_t num_docs() const { return doc_len_.size(); }

  // Top-k documents for `query`, (doc, score) sorted by score desc (ties by
  // doc asc). Empty when no query term appears in the index.
  std::vector<std::pair<std::size_t, float>> search(const std::string& query,
                                                    std::size_t k) const;

  // Reciprocal-rank fusion of two ranked lists:
  //   rrf(d) = sum_over_lists 1 / (k0 + rank_in_list(d))   (rank from 1)
  // Returns up to `k` docs, score desc, ties by doc asc. Lists may have
  // different lengths and disjoint doc sets; docs missing from a list simply
  // get no contribution from it.
  static std::vector<std::pair<std::size_t, float>> rrf_fuse(
      const std::vector<std::pair<std::size_t, float>>& a,
      const std::vector<std::pair<std::size_t, float>>& b, std::size_t k,
      float k0 = 60.0f);

  static std::vector<std::string> tokenize(const std::string& text);

 private:
  Options opts_;
  // term -> (doc, term frequency), docs ascending
  std::unordered_map<std::string, std::vector<std::pair<std::size_t, unsigned int>>> post_;
  std::vector<float> doc_len_;  // doc -> token count (index == doc id)
  double avg_len_ = 0.0;
};

}  // namespace vdb