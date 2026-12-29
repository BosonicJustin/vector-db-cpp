// vdb-colbert-encode — validates the custom ColBERT inference engine
// end-to-end: loads colbertv2.0, encodes text into multi-vectors, sanity-checks
// them, and runs a tiny brute-force MaxSim retrieval to confirm the embeddings
// are usable.
//
// Usage:
//   vdb-colbert-encode [--model PATH] [--vocab PATH]

#include <vdb/colbert.h>

#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

namespace {

// Brute-force ColBERT MaxSim: sum over query tokens of the max dot product
// against any document token. (Prototype for the multi-vector search we'll add.)
float maxsim(const std::vector<std::vector<float>>& q,
             const std::vector<std::vector<float>>& d) {
  if (q.empty() || d.empty()) return -1e30f;
  float score = 0.0f;
  for (const auto& qv : q) {
    float best = -1e30f;
    for (const auto& dv : d) {
      float dot = 0.0f;
      for (std::size_t i = 0; i < qv.size(); ++i) dot += qv[i] * dv[i];
      if (dot > best) best = dot;
    }
    score += best;
  }
  return score;
}

bool sane(const std::vector<std::vector<float>>& v, std::size_t dim, std::string& why) {
  if (v.empty()) {
    why = "no token vectors";
    return false;
  }
  for (const auto& row : v) {
    if (row.size() != dim) {
      why = "wrong dim";
      return false;
    }
    float norm = 0.0f;
    for (float x : row) {
      if (!std::isfinite(x)) {
        why = "non-finite value";
        return false;
      }
      norm += x * x;
    }
    if (norm <= 1e-12f) {
      why = "zero vector";
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model = "models/colbertv2/model.safetensors";
  std::string vocab = "models/colbertv2/vocab.txt";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--model") model = next();
    else if (a == "--vocab") vocab = next();
  }

  vdb::ColBert colbert(model, vocab);
  const auto& c = colbert.config();
  std::cout << "Loaded ColBERT: hidden=" << c.hidden_size << " layers=" << c.num_layers
            << " heads=" << c.num_heads << " intermediate=" << c.intermediate_size
            << " projection=" << c.projection_dim << " vocab=" << c.vocab_size << "\n\n";

  const std::vector<std::string> docs = {
      "the ocean current shapes the coral reef ecosystem",
      "a deep learning algorithm trains on large datasets",
      "fresh bread is baked in a wood fired oven every morning",
      "the stock market rallied on strong quarterly earnings",
      "mountain rivers carve through the ancient forest",
  };

  std::vector<std::vector<std::vector<float>>> doc_vecs;
  std::cout << "Encoded documents:\n";
  for (std::size_t i = 0; i < docs.size(); ++i) {
    auto v = colbert.encode(docs[i]);
    std::string why;
    bool ok = sane(v, static_cast<std::size_t>(c.projection_dim), why);
    float mean_norm = 0.0f;
    for (const auto& row : v) {
      float n = 0;
      for (float x : row) n += x * x;
      mean_norm += std::sqrt(n);
    }
    if (!v.empty()) mean_norm /= static_cast<float>(v.size());
    std::printf("  [%zu] %2zu tokens, dim=%zu, mean|v|=%.3f  %s  \"%s\"\n", i, v.size(),
                static_cast<std::size_t>(c.projection_dim), mean_norm,
                ok ? "OK " : ("BAD:" + why).c_str(), docs[i].c_str());
    doc_vecs.push_back(std::move(v));
  }

  // Tiny retrieval check.
  const std::vector<std::pair<std::string, int>> queries = {
      {"marine life in the sea", 0},        // expect doc 0 (ocean/coral)
      {"neural network training", 1},       // expect doc 1 (deep learning)
      {"bakery fresh rolls", 2},            // expect doc 2 (bread)
  };
  std::cout << "\nMaxSim retrieval (query -> ranked docs, * = expected):\n";
  for (const auto& [q, expected] : queries) {
    auto qv = colbert.encode(q);
    std::vector<std::pair<float, std::size_t>> ranked;
    for (std::size_t i = 0; i < doc_vecs.size(); ++i)
      ranked.emplace_back(maxsim(qv, doc_vecs[i]), i);
    std::sort(ranked.begin(), ranked.end(),
              [](auto& a, auto& b) { return a.first > b.first; });
    std::printf("  \"%s\":", q.c_str());
    for (std::size_t r = 0; r < ranked.size() && r < 3; ++r) {
      char mark = (static_cast<int>(ranked[r].second) == expected) ? '*' : ' ';
      std::printf("  %c#%zu(%.2f)", mark, ranked[r].second, ranked[r].first);
    }
    std::printf("\n");
  }

  return 0;
}