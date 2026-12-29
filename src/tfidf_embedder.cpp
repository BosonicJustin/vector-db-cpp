#include "vdb/tfidf_embedder.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace vdb {

TfIdfEmbedder::TfIdfEmbedder(TfIdfOptions options) : opts_(options) {
  if (opts_.dim == 0) {
    throw std::invalid_argument("TfIdfOptions: dim must be > 0");
  }
  if (opts_.min_ngram == 0) {
    throw std::invalid_argument("TfIdfOptions: min_ngram must be >= 1");
  }
  if (opts_.max_ngram < opts_.min_ngram) {
    throw std::invalid_argument("TfIdfOptions: max_ngram must be >= min_ngram");
  }
}

std::string TfIdfEmbedder::clean(std::string text) {
  std::string out;
  out.reserve(text.size());
  for (char ch : text) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (std::isalnum(c)) {
      out.push_back(static_cast<char>(std::tolower(c)));
    }
    // Everything else (spaces, punctuation, symbols) is dropped.
  }
  return out;
}

std::uint64_t TfIdfEmbedder::hash_ngram(const std::string& ngram) {
  // FNV-1a 64-bit: stable, portable, dependency-free.
  std::uint64_t hash = 1469598103934665603ULL;
  for (char ch : ngram) {
    hash ^= static_cast<unsigned char>(ch);
    hash *= 1099511628211ULL;
  }
  return hash;
}

std::vector<std::string> TfIdfEmbedder::extract_ngrams(const std::string& cleaned) const {
  std::vector<std::string> ngrams;
  const std::size_t n = cleaned.size();
  for (std::size_t len = opts_.min_ngram; len <= opts_.max_ngram; ++len) {
    if (len > n) break;
    for (std::size_t i = 0; i + len <= n; ++i) {
      ngrams.push_back(cleaned.substr(i, len));
    }
  }
  return ngrams;
}

bool TfIdfEmbedder::add_document(const std::string& text) {
  const std::string cleaned = clean(text);
  if (cleaned.empty()) {
    return false;  // nothing embeddable
  }
  if (seen_.count(cleaned) != 0) {
    return false;  // duplicate
  }
  seen_.insert(cleaned);
  docs_.push_back(cleaned);

  // Update document frequency for each distinct n-gram in the new document.
  const auto ngrams = extract_ngrams(cleaned);
  std::unordered_set<std::string> distinct(ngrams.begin(), ngrams.end());
  for (const auto& gram : distinct) {
    df_[gram] += 1;
  }
  return true;
}

std::vector<float> TfIdfEmbedder::weight_vector(const std::string& cleaned) const {
  std::vector<float> vec(opts_.dim, 0.0f);
  const auto ngrams = extract_ngrams(cleaned);
  if (ngrams.empty()) {
    return vec;  // word too short to yield any n-gram
  }

  // Term frequency per distinct n-gram.
  std::unordered_map<std::string, std::size_t> tf;
  for (const auto& gram : ngrams) {
    tf[gram] += 1;
  }

  const double n_docs = static_cast<double>(docs_.size());
  for (const auto& [gram, count] : tf) {
    auto df_it = df_.find(gram);
    const double df = (df_it != df_.end()) ? static_cast<double>(df_it->second) : 0.0;
    // Smoothed IDF, always >= 1 (sklearn convention).
    const double idf = std::log((1.0 + n_docs) / (1.0 + df)) + 1.0;
    const std::size_t bucket = static_cast<std::size_t>(hash_ngram(gram) % opts_.dim);
    vec[bucket] += static_cast<float>(static_cast<double>(count) * idf);
  }

  // L2-normalize so cosine similarity is scale-invariant.
  double norm = 0.0;
  for (float v : vec) {
    norm += static_cast<double>(v) * static_cast<double>(v);
  }
  norm = std::sqrt(norm);
  if (norm > 0.0) {
    const float inv = static_cast<float>(1.0 / norm);
    for (float& v : vec) {
      v *= inv;
    }
  }
  return vec;
}

std::vector<std::vector<float>> TfIdfEmbedder::embed_all() const {
  std::vector<std::vector<float>> out;
  out.reserve(docs_.size());
  for (const auto& doc : docs_) {
    out.push_back(weight_vector(doc));
  }
  return out;
}

std::vector<float> TfIdfEmbedder::embed_query(const std::string& text) const {
  return weight_vector(clean(text));
}

std::vector<std::string> TfIdfEmbedder::top_terms(std::size_t doc_index,
                                                  std::size_t count) const {
  std::vector<std::string> result;
  if (doc_index >= docs_.size() || count == 0) {
    return result;
  }
  const auto ngrams = extract_ngrams(docs_[doc_index]);
  if (ngrams.empty()) {
    return result;
  }

  std::unordered_map<std::string, std::size_t> tf;
  for (const auto& gram : ngrams) {
    tf[gram] += 1;
  }

  const double n_docs = static_cast<double>(docs_.size());
  std::vector<std::pair<float, std::string>> weighted;
  weighted.reserve(tf.size());
  for (const auto& [gram, cnt] : tf) {
    auto df_it = df_.find(gram);
    const double df = (df_it != df_.end()) ? static_cast<double>(df_it->second) : 0.0;
    const double idf = std::log((1.0 + n_docs) / (1.0 + df)) + 1.0;
    weighted.emplace_back(static_cast<float>(static_cast<double>(cnt) * idf), gram);
  }
  // Weight descending; n-gram ascending for deterministic ties.
  std::sort(weighted.begin(), weighted.end(),
            [](const auto& a, const auto& b) {
              if (a.first != b.first) return a.first > b.first;
              return a.second < b.second;
            });

  for (std::size_t i = 0; i < std::min(count, weighted.size()); ++i) {
    result.push_back(weighted[i].second);
  }
  return result;
}

}  // namespace vdb