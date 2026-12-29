#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace vdb {

// Configuration for the TF-IDF embedder.
struct TfIdfOptions {
  std::size_t dim = 1024;     // hashed vector dimension (fixed at construction)
  std::size_t min_ngram = 2;  // shortest character n-gram length
  std::size_t max_ngram = 3;  // longest character n-gram length
};

// A custom, dependency-free TF-IDF text embedder.
//
// Words are turned into fixed-length vectors from character n-grams that are
// hashed into `dim` buckets (the "hashing trick"), then weighted with TF-IDF:
//
//   idf(term)      = ln((1 + N) / (1 + df(term))) + 1     (smoothed, >= 1)
//   weight(term,d) = tf(term, d) * idf(term)
//   vector         = L2-normalized bag of weights
//
// Because IDF depends on corpus statistics (N and per-term document
// frequency), vectors are recomputed for the whole corpus whenever it changes
// (see embed_all). Words that share character n-grams ("run"/"running") end
// up close under cosine similarity, while unrelated words drift apart.
//
// Hashing keeps the dimension fixed so vectors plug directly into FlatIndex /
// HnswIndex, and makes embedding incremental and allocation-friendly.
class TfIdfEmbedder {
 public:
  // Throws std::invalid_argument for dim == 0, min_ngram == 0, or
  // max_ngram < min_ngram.
  explicit TfIdfEmbedder(TfIdfOptions options = {});

  // Adds a document. The text is cleaned (lowercased, [a-z0-9] only) first;
  // documents that clean to empty or that duplicate an existing one are
  // rejected. Returns false in those cases.
  bool add_document(const std::string& text);

  bool empty() const { return docs_.empty(); }
  std::size_t size() const { return docs_.size(); }
  std::size_t dimension() const { return opts_.dim; }

  // The cleaned text of document `i` (insertion order).
  const std::string& document(std::size_t i) const { return docs_.at(i); }

  // Recomputes TF-IDF vectors for every document under the current corpus
  // statistics. Returns one row-major vector of length dimension() per
  // document, in insertion order.
  std::vector<std::vector<float>> embed_all() const;

  // Embeds a query string using the current corpus statistics. The query is
  // NOT added to the corpus. Returns a vector of length dimension().
  std::vector<float> embed_query(const std::string& text) const;

  // The `count` highest-weighted n-grams of document `i`, most significant
  // first. Intended for display/diagnostics.
  std::vector<std::string> top_terms(std::size_t doc_index, std::size_t count) const;

  // Lowercases and keeps only [a-z0-9]; everything else is dropped. Shared so
  // callers can compute the same dedup key the embedder uses.
  static std::string clean(std::string text);

 private:
  std::vector<std::string> extract_ngrams(const std::string& cleaned) const;
  static std::uint64_t hash_ngram(const std::string& ngram);

  // Un-normalized -> L2-normalized weight vector for one cleaned document.
  std::vector<float> weight_vector(const std::string& cleaned) const;

  TfIdfOptions opts_;
  std::vector<std::string> docs_;                    // cleaned docs, insertion order
  std::unordered_map<std::string, std::size_t> df_;  // n-gram -> #docs containing it
  std::unordered_set<std::string> seen_;             // cleaned docs already added
};

}  // namespace vdb