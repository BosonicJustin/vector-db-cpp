#include "vdb/word_embeddings.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <utility>

namespace vdb {

namespace {

std::string to_lower(const std::string& s) {
  std::string out = s;
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

float l2_norm(const float* v, std::size_t d) {
  double sum = 0.0;
  for (std::size_t i = 0; i < d; ++i) {
    sum += static_cast<double>(v[i]) * static_cast<double>(v[i]);
  }
  return static_cast<float>(std::sqrt(sum));
}

// Parses whitespace-separated floats from [p, end), appending to `out`.
std::size_t parse_floats(const char* p, const char* end, std::vector<float>& out) {
  std::size_t count = 0;
  while (p < end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
    if (p >= end) break;
    char* next = nullptr;
    const float val = std::strtof(p, &next);
    if (next == p) break;  // not a number -> stop
    out.push_back(val);
    ++count;
    p = next;
  }
  return count;
}

bool all_digits(const std::string& s) {
  if (s.empty()) return false;
  for (char c : s) {
    if (!std::isdigit(static_cast<unsigned char>(c))) return false;
  }
  return true;
}

// A word2vec header line is exactly two integer tokens ("VOCAB DIM").
bool looks_like_header(const std::string& line) {
  const std::size_t sp = line.find_first_of(" \t");
  if (sp == std::string::npos) return false;
  const std::string head = line.substr(0, sp);
  const std::string rest = line.substr(sp + 1);
  if (!all_digits(head)) return false;
  // rest must be a single integer (allow surrounding whitespace).
  std::size_t i = 0;
  while (i < rest.size() && (rest[i] == ' ' || rest[i] == '\t')) ++i;
  std::size_t j = i;
  while (j < rest.size() && std::isdigit(static_cast<unsigned char>(rest[j]))) ++j;
  if (j == i) return false;  // no digits
  while (j < rest.size() && (rest[j] == ' ' || rest[j] == '\t' || rest[j] == '\r')) ++j;
  return j == rest.size();
}

}  // namespace

bool WordEmbeddings::has_word(const std::string& word) const {
  return index_.find(to_lower(word)) != index_.end();
}

const float* WordEmbeddings::get_word(const std::string& word) const {
  auto it = index_.find(to_lower(word));
  if (it == index_.end()) return nullptr;
  return data_.data() + it->second * dim_;
}

std::vector<float> WordEmbeddings::embed_word(const std::string& word) const {
  const float* v = get_word(word);
  if (v == nullptr) return {};
  return std::vector<float>(v, v + dim_);
}

std::vector<std::string> WordEmbeddings::tokenize(const std::string& text) {
  std::vector<std::string> tokens;
  std::string current;
  for (char ch : text) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (std::isalnum(c)) {
      current += static_cast<char>(std::tolower(c));
    } else if (!current.empty()) {
      tokens.push_back(current);
      current.clear();
    }
  }
  if (!current.empty()) tokens.push_back(current);
  return tokens;
}

std::vector<float> WordEmbeddings::embed_sentence(const std::string& text) const {
  std::vector<float> sum(dim_, 0.0f);
  std::size_t count = 0;
  for (const auto& token : tokenize(text)) {
    auto it = index_.find(token);
    if (it == index_.end()) continue;
    const float* v = data_.data() + it->second * dim_;
    for (std::size_t j = 0; j < dim_; ++j) sum[j] += v[j];
    ++count;
  }
  if (count == 0) return std::vector<float>(dim_, 0.0f);
  const float inv = 1.0f / static_cast<float>(count);
  for (float& x : sum) x *= inv;
  return sum;
}

float WordEmbeddings::cosine_similarity(const std::vector<float>& a,
                                        const std::vector<float>& b) {
  if (a.size() != b.size() || a.empty()) return 0.0f;
  double dot = 0.0, norm_a = 0.0, norm_b = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    norm_a += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    norm_b += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (norm_a == 0.0 || norm_b == 0.0) return 0.0f;
  return static_cast<float>(dot / (std::sqrt(norm_a) * std::sqrt(norm_b)));
}

std::vector<std::pair<std::string, float>> WordEmbeddings::nearest_neighbors(
    const std::string& word, std::size_t k) const {
  std::vector<std::pair<std::string, float>> result;
  if (k == 0 || dim_ == 0) return result;

  auto it = index_.find(to_lower(word));
  if (it == index_.end()) return result;

  const std::size_t query_idx = it->second;
  const float* q = data_.data() + query_idx * dim_;
  const double qnorm = static_cast<double>(norms_[query_idx]);

  // Min-heap of the best k candidates so far (weakest similarity on top).
  using Item = std::pair<std::string, float>;
  auto cmp = [](const Item& a, const Item& b) { return a.second > b.second; };
  std::priority_queue<Item, std::vector<Item>, decltype(cmp)> heap(cmp);

  for (std::size_t i = 0; i < words_.size(); ++i) {
    if (i == query_idx) continue;  // never return the query word itself
    const float* v = data_.data() + i * dim_;
    double dot = 0.0;
    for (std::size_t j = 0; j < dim_; ++j) {
      dot += static_cast<double>(q[j]) * static_cast<double>(v[j]);
    }
    const double vnorm = static_cast<double>(norms_[i]);
    const float sim = (vnorm > 0.0 && qnorm > 0.0)
                          ? static_cast<float>(dot / (qnorm * vnorm))
                          : 0.0f;
    if (heap.size() < k) {
      heap.emplace(words_[i], sim);
    } else if (sim > heap.top().second) {
      heap.pop();
      heap.emplace(words_[i], sim);
    }
  }

  result.reserve(heap.size());
  while (!heap.empty()) {
    result.push_back(heap.top());
    heap.pop();
  }
  std::sort(result.begin(), result.end(),
            [](const Item& a, const Item& b) { return a.second > b.second; });
  return result;
}

WordEmbeddings WordEmbeddings::load_from_stream(std::istream& in,
                                                const WordEmbeddingsConfig& config) {
  WordEmbeddings model;
  std::string line;
  std::vector<float> buf;  // reused across lines to avoid per-line allocation
  bool first_line = true;

  while (std::getline(in, line)) {
    if (line.empty()) continue;

    if (first_line) {
      first_line = false;
      if (looks_like_header(line)) continue;  // skip word2vec "VOCAB DIM"
    }

    const std::size_t sp = line.find_first_of(" \t");
    if (sp == std::string::npos) continue;  // no vector on this line
    const std::string word = line.substr(0, sp);
    if (word.empty()) continue;

    buf.clear();
    parse_floats(line.data() + sp + 1, line.data() + line.size(), buf);
    if (buf.empty()) continue;

    if (model.dim_ == 0) {
      model.dim_ = buf.size();
      if (config.max_words > 0) {
        model.data_.reserve(config.max_words * model.dim_);
        model.words_.reserve(config.max_words);
        model.norms_.reserve(config.max_words);
        model.index_.reserve(config.max_words * 2);
      }
    } else if (buf.size() != model.dim_) {
      continue;  // inconsistent dimensionality -> skip malformed line
    }

    model.index_[word] = model.words_.size();
    model.words_.push_back(word);
    model.data_.insert(model.data_.end(), buf.begin(), buf.end());
    model.norms_.push_back(l2_norm(buf.data(), buf.size()));

    if (config.max_words > 0 && model.words_.size() >= config.max_words) break;
  }

  if (model.words_.empty()) {
    throw std::runtime_error("WordEmbeddings: no words parsed (bad or empty file?)");
  }
  return model;
}

WordEmbeddings WordEmbeddings::load_from_file(const std::string& path,
                                              const WordEmbeddingsConfig& config) {
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("WordEmbeddings: cannot open file: " + path);
  }
  return load_from_stream(file, config);
}

}  // namespace vdb