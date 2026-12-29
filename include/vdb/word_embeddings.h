#pragma once

#include <cstddef>
#include <istream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "vdb/hnsw_index.h"

namespace vdb {

struct WordEmbeddingsConfig {
  // 0 = load the entire vocabulary; otherwise stop after this many words.
  // Useful for quick experiments (or tests) on very large files.
  std::size_t max_words = 0;
};

// Static word embeddings (GloVe / word2vec text format) with inference.
//
// The model file is plain text. Each line is "word v1 v2 ... vD" (GloVe), or —
// for word2vec files — an optional header line "VOCAB DIM" followed by that
// same format. The header, if present, is detected and skipped automatically.
//
// Vectors are stored in one flat float buffer (row = word) for cache-friendly
// nearest-neighbor scans, with per-word L2 norms precomputed at load time.
//
// Inference entry points:
//   embed_word(w)     -> the word's vector (empty if out of vocabulary)
//   embed_sentence(s) -> mean of the vectors of the tokens of `s` that are in
//                        the vocabulary (the standard word2vec/GloVe sentence
//                        embedding); a zero vector if none are known
//   nearest_neighbors -> classic k-NN over the vocabulary by cosine similarity
//
// Words are matched case-insensitively and tokenization keeps [a-z0-9] runs.
class WordEmbeddings {
 public:
  // Throws std::runtime_error if the file cannot be opened or contains no
  // parseable words.
  static WordEmbeddings load_from_file(const std::string& path,
                                       const WordEmbeddingsConfig& config = {});
  static WordEmbeddings load_from_stream(std::istream& in,
                                         const WordEmbeddingsConfig& config = {});

  std::size_t dimension() const { return dim_; }
  std::size_t size() const { return words_.size(); }
  bool empty() const { return words_.size() == 0; }

  bool has_word(const std::string& word) const;

  // Pointer to the word's vector (length dimension()), or nullptr if OOV.
  const float* get_word(const std::string& word) const;

  // The word's vector, or an empty vector if out of vocabulary.
  std::vector<float> embed_word(const std::string& word) const;

  // Mean of the in-vocabulary token vectors of `text` (see class comment).
  std::vector<float> embed_sentence(const std::string& text) const;

  // Cosine similarity of two equal-length vectors; 0.0 if shapes differ or
  // either vector is zero.
  static float cosine_similarity(const std::vector<float>& a,
                                 const std::vector<float>& b);

  // The `k` vocabulary words most similar to `word` by cosine similarity,
  // descending. Excludes the query word itself. Empty if `word` is OOV.
  std::vector<std::pair<std::string, float>> nearest_neighbors(
      const std::string& word, std::size_t k) const;

  // Splits text into lowercased alphanumeric tokens.
  static std::vector<std::string> tokenize(const std::string& text);

 private:
  WordEmbeddings() = default;

  std::size_t dim_ = 0;
  std::vector<std::string> words_;               // index -> word
  std::vector<float> data_;                      // size() * dimension(), flat
  std::vector<float> norms_;                     // L2 norm per word
  std::unordered_map<std::string, std::size_t> index_;  // word -> index
};

}  // namespace vdb