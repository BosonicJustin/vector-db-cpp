// vdb-search — load a pre-built ColBERT multi-vector index and query it with
// late-interaction MaxSim. This is the "run the database" side: it does NOT
// rebuild anything, it just loads the index produced by vdb-build-index.
//
// The index stores document ids in corpus order, so the same --corpus file is
// used to map ids back to their text for display.
//
// Usage:
//   vdb-search --index data/colbert.idx --corpus data/text_100k.txt
//              [--model P] [--vocab P] [--topk K]

#include <vdb/colbert.h>
#include <vdb/multi_vector_index.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {
std::string trim(const std::string& s) {
  const std::size_t b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  const std::size_t e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}
}  // namespace

int main(int argc, char** argv) {
  std::string index_path, corpus, model = "models/colbertv2/model.safetensors";
  std::string vocab = "models/colbertv2/vocab.txt";
  std::size_t topk = 10;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--index") {
      index_path = next();
    } else if (a == "--corpus") {
      corpus = next();
    } else if (a == "--model") {
      model = next();
    } else if (a == "--vocab") {
      vocab = next();
    } else if (a == "--topk") {
      topk = static_cast<std::size_t>(std::strtoul(next(), nullptr, 10));
    } else if (a == "--help" || a == "-h") {
      std::cout << "Usage: vdb-search --index PATH --corpus PATH [--model P]\n"
                   "                  [--vocab P] [--topk K]\n";
      return 0;
    }
  }
  if (index_path.empty()) {
    std::cerr << "error: --index is required (build one with vdb-build-index)\n";
    return 1;
  }

  // Load index.
  std::optional<vdb::MultiVectorIndex> index_opt;
  try {
    index_opt = vdb::MultiVectorIndex::load(index_path);
  } catch (const std::exception& e) {
    std::cerr << "error loading index: " << e.what() << "\n";
    return 1;
  }
  const vdb::MultiVectorIndex& index = *index_opt;

  // Load corpus (id -> text).
  std::vector<std::string> texts;
  if (!corpus.empty()) {
    std::ifstream in(corpus);
    if (!in) std::cerr << "warning: cannot open corpus '" << corpus
                       << "' (results will show ids only)\n";
    else {
      std::string line;
      while (std::getline(in, line)) texts.push_back(line);
    }
  }

  // Load ColBERT encoder for queries.
  vdb::ColBert colbert(model, vocab);

  std::cout << "Loaded index: " << index.num_docs() << " docs, dim "
            << index.dimension() << ", " << index.num_token_vectors()
            << " token vectors.\n";
  std::cout << "ColBERT search (MaxSim). Type a query and press Enter; /quit to exit.\n";

  std::string line;
  while (true) {
    std::cout << "\nquery> " << std::flush;
    if (!std::getline(std::cin, line)) break;
    const std::string q = trim(line);
    if (q.empty()) continue;
    if (q == "/quit" || q == "/exit" || q == "/q") break;

    const auto qv = colbert.encode(q);  // multi-vector query
    const auto t_search = std::chrono::steady_clock::now();
    const auto hits = index.search(qv, topk);  // parallel MaxSim
    const double search_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                  t_search)
            .count();
    std::cout << "Top " << hits.size() << " matches for \"" << q
              << "\"  (" << search_ms << " ms over " << index.num_docs()
              << " docs):\n";
    for (std::size_t i = 0; i < hits.size(); ++i) {
      const auto& h = hits[i];
      const std::string text =
          (h.doc < texts.size()) ? texts[h.doc] : std::string("(no corpus)");
      char buf[512];
      std::snprintf(buf, sizeof(buf), "  %2zu. [doc %5zu]  score %8.3f   %s", i + 1,
                    h.doc, h.score, text.c_str());
      std::cout << buf << "\n";
    }
  }
  std::cout << "Bye.\n";
  return 0;
}