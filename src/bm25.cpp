#include "vdb/bm25.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace vdb {

std::vector<std::string> Bm25Index::tokenize(const std::string& text) {
  std::vector<std::string> out;
  std::string cur;
  for (char ch : text) {
    if (std::isalnum(static_cast<unsigned char>(ch))) {
      cur += static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    } else if (!cur.empty()) {
      out.push_back(cur);
      cur.clear();
    }
  }
  if (!cur.empty()) out.push_back(cur);
  return out;
}

void Bm25Index::add_document(std::size_t doc, const std::string& text) {
  if (doc != doc_len_.size())
    throw std::runtime_error("Bm25Index::add_document: ids must be appended in order");
  const auto tokens = tokenize(text);
  doc_len_.push_back(static_cast<float>(tokens.size()));
  const double total = std::accumulate(doc_len_.begin(), doc_len_.end(), 0.0);
  avg_len_ = total / static_cast<double>(doc_len_.size());

  // Term frequencies for this document (sorted by term for stable postings).
  std::unordered_map<std::string, unsigned int> tf;
  for (const auto& t : tokens) ++tf[t];
  for (const auto& [term, freq] : tf) {
    auto& plist = post_[term];
    // plist is kept doc-ascending; appends are doc-ascending by construction.
    plist.emplace_back(doc, freq);
  }
}

std::vector<std::pair<std::size_t, float>> Bm25Index::search(
    const std::string& query, std::size_t k) const {
  std::vector<std::pair<std::size_t, float>> out;
  if (k == 0 || doc_len_.empty()) return out;

  const std::size_t N = doc_len_.size();
  std::unordered_map<std::size_t, float> acc;
  for (const auto& term : tokenize(query)) {
    const auto pit = post_.find(term);
    if (pit == post_.end()) continue;
    const double df = static_cast<double>(pit->second.size());
    const double idf = std::log(1.0 + (static_cast<double>(N) - df + 0.5) /
                                         (df + 0.5));
    for (const auto& [doc, freq] : pit->second) {
      const double len = doc_len_[doc];
      const double norm = 1.0 - opts_.b + opts_.b * (len / avg_len_);
      const double tf = freq;
      acc[doc] += static_cast<float>(
          idf * (tf * (opts_.k1 + 1.0)) / (tf + opts_.k1 * norm));
    }
  }

  out.reserve(acc.size());
  for (const auto& [doc, score] : acc) out.emplace_back(doc, score);
  std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
    if (a.second != b.second) return a.second > b.second;
    return a.first < b.first;
  });
  if (out.size() > k) out.resize(k);
  return out;
}

std::vector<std::pair<std::size_t, float>> Bm25Index::rrf_fuse(
    const std::vector<std::pair<std::size_t, float>>& a,
    const std::vector<std::pair<std::size_t, float>>& b, std::size_t k,
    float k0) {
  std::unordered_map<std::size_t, float> acc;
  auto contribute = [&](const std::vector<std::pair<std::size_t, float>>& list) {
    for (std::size_t rank = 0; rank < list.size(); ++rank)
      acc[list[rank].first] += 1.0f / (k0 + static_cast<float>(rank + 1));
  };
  contribute(a);
  contribute(b);

  std::vector<std::pair<std::size_t, float>> out;
  out.reserve(acc.size());
  for (const auto& [doc, score] : acc) out.emplace_back(doc, score);
  std::sort(out.begin(), out.end(), [](const auto& x, const auto& y) {
    if (x.second != y.second) return x.second > y.second;
    return x.first < y.first;
  });
  if (out.size() > k) out.resize(k);
  return out;
}

}  // namespace vdb