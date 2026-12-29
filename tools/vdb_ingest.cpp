// vdb-ingest — bulk-load a phrase corpus into the vector database and search it.
//
// Embeds each phrase with either the GloVe word-embedding model (semantic,
// default) or the TF-IDF embedder, stores the vectors in the vector DB using
// the HNSW index for fast approximate search (or the exact flat index with
// --no-hnsw), then offers interactive search.
//
// Usage:
//   vdb-ingest [--input FILE] [--embedder glove|tfidf] [--model PATH]
//              [--hnsw | --no-hnsw] [--topk K] [--dim N]
//              [--hnsw-m M] [--hnsw-efc N] [--hnsw-ef N]
//              [--query "text"]
//
// With --query, runs a single search and exits (handy for scripts). Otherwise
// drops into an interactive search REPL once ingestion completes.

#include <vdb/collection.h>
#include <vdb/tfidf_embedder.h>
#include <vdb/word_embeddings.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

struct Options {
  std::string input = "data/phrases_1k.txt";
  std::string embedder = "glove";  // glove | tfidf
  std::string model = "models/glove.6B.50d.txt";
  bool use_hnsw = true;
  std::size_t tfidf_dim = 1024;
  std::size_t topk = 5;
  std::size_t hnsw_m = 16;
  std::size_t hnsw_efc = 200;
  std::size_t hnsw_ef = 64;
  std::string query;
  bool has_query = false;
};

using clock = std::chrono::steady_clock;

double ms_since(clock::time_point start) {
  return std::chrono::duration<double, std::milli>(clock::now() - start).count();
}

std::string trim(const std::string& s) {
  const std::size_t b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  const std::size_t e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

std::vector<std::string> read_phrases(const std::string& path) {
  std::vector<std::string> phrases;
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open input file: " + path);
  }
  std::string line;
  while (std::getline(in, line)) {
    const std::string t = trim(line);
    if (!t.empty()) phrases.push_back(t);
  }
  return phrases;
}

std::string similarity_bar(double similarity, std::size_t width = 16) {
  if (similarity < 0.0) similarity = 0.0;
  if (similarity > 1.0) similarity = 1.0;
  const std::size_t filled =
      static_cast<std::size_t>(std::llround(similarity * static_cast<double>(width)));
  return std::string(filled, '#') + std::string(width - filled, '.');
}

void print_results(const std::string& query,
                   const std::vector<vdb::SearchHit>& hits,
                   const std::vector<std::string>& phrases) {
  std::cout << "\nTop " << hits.size() << " matches for \"" << query << "\":\n";
  if (hits.empty()) {
    std::cout << "  (no results)\n";
    return;
  }
  for (std::size_t i = 0; i < hits.size(); ++i) {
    // kCosine reports distance = 1 - similarity.
    const double sim = 1.0 - static_cast<double>(hits[i].distance);
    const std::string phrase =
        (hits[i].id < phrases.size()) ? phrases[hits[i].id] : std::string("?");
    char sim_buf[16];
    std::snprintf(sim_buf, sizeof(sim_buf), "%6.3f", sim);
    std::cout << "  " << (i + 1) << ". " << sim_buf << "  " << similarity_bar(sim)
              << "  \"" << phrase << "\"\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
    if (arg == "--input") {
      opt.input = next();
    } else if (arg == "--embedder") {
      opt.embedder = next();
    } else if (arg == "--model") {
      opt.model = next();
    } else if (arg == "--hnsw") {
      opt.use_hnsw = true;
    } else if (arg == "--no-hnsw") {
      opt.use_hnsw = false;
    } else if (arg == "--topk") {
      opt.topk = static_cast<std::size_t>(std::strtoul(next(), nullptr, 10));
    } else if (arg == "--dim") {
      opt.tfidf_dim = static_cast<std::size_t>(std::strtoul(next(), nullptr, 10));
    } else if (arg == "--hnsw-m") {
      opt.hnsw_m = static_cast<std::size_t>(std::strtoul(next(), nullptr, 10));
    } else if (arg == "--hnsw-efc") {
      opt.hnsw_efc = static_cast<std::size_t>(std::strtoul(next(), nullptr, 10));
    } else if (arg == "--hnsw-ef") {
      opt.hnsw_ef = static_cast<std::size_t>(std::strtoul(next(), nullptr, 10));
    } else if (arg == "--query") {
      opt.query = next();
      opt.has_query = true;
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "See the header comment in tools/vdb_ingest.cpp for usage.\n";
      return 0;
    } else {
      std::cerr << "Ignoring unknown argument: " << arg << "\n";
    }
  }

  if (opt.embedder != "glove" && opt.embedder != "tfidf") {
    std::cerr << "error: --embedder must be 'glove' or 'tfidf'\n";
    return 1;
  }

  // --- Load phrases --------------------------------------------------------
  std::vector<std::string> phrases;
  try {
    phrases = read_phrases(opt.input);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  if (phrases.empty()) {
    std::cerr << "error: no phrases found in " << opt.input << "\n";
    return 1;
  }

  // --- Embed ---------------------------------------------------------------
  // The embedder objects live for the whole of main() so the query lambda
  // (which captures them by reference) stays valid.
  std::unique_ptr<vdb::WordEmbeddings> glove;
  std::unique_ptr<vdb::TfIdfEmbedder> tfidf;
  std::function<std::vector<float>(const std::string&)> embed_query;
  std::vector<std::vector<float>> vectors;
  std::size_t dim = 0;
  std::size_t nonzero = 0;

  auto t_embed = clock::now();
  try {
    if (opt.embedder == "glove") {
      glove = std::make_unique<vdb::WordEmbeddings>(
          vdb::WordEmbeddings::load_from_file(opt.model));
      dim = glove->dimension();
      vectors.reserve(phrases.size());
      for (const auto& p : phrases) {
        auto v = glove->embed_sentence(p);
        bool any = false;
        for (float x : v) {
          if (x != 0.0f) { any = true; break; }
        }
        if (any) ++nonzero;
        vectors.push_back(std::move(v));
      }
      embed_query = [&glove](const std::string& q) {
        return glove->embed_sentence(q);
      };
      std::cerr << "Loaded GloVe model: " << glove->size() << " words, " << dim
                << " dims (" << opt.model << ")\n";
    } else {
      vdb::TfIdfOptions topts;
      topts.dim = opt.tfidf_dim;
      tfidf = std::make_unique<vdb::TfIdfEmbedder>(topts);
      for (const auto& p : phrases) tfidf->add_document(p);
      vectors = tfidf->embed_all();
      dim = tfidf->dimension();
      for (const auto& v : vectors) {
        bool any = false;
        for (float x : v) { if (x != 0.0f) { any = true; break; } }
        if (any) ++nonzero;
      }
      embed_query = [&tfidf](const std::string& q) {
        return tfidf->embed_query(q);
      };
      std::cerr << "Using TF-IDF embedder (" << dim << " dims)\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  const double embed_ms = ms_since(t_embed);

  // --- Build the index -----------------------------------------------------
  vdb::CollectionConfig cfg;
  cfg.dim = dim;
  cfg.metric = vdb::Metric::kCosine;
  cfg.index_type = opt.use_hnsw ? vdb::IndexType::kHnsw : vdb::IndexType::kFlat;
  if (opt.use_hnsw) {
    cfg.hnsw.m = opt.hnsw_m;
    cfg.hnsw.ef_construction = opt.hnsw_efc;
    cfg.hnsw.ef_search = opt.hnsw_ef;
  }
  auto collection_result = vdb::Collection::create(cfg);
  if (!collection_result.has_value()) {
    std::cerr << "error: " << collection_result.error_message() << "\n";
    return 1;
  }
  auto collection = std::move(collection_result).value();

  auto t_index = clock::now();
  for (std::size_t i = 0; i < vectors.size(); ++i) {
    auto res = collection->insert(static_cast<vdb::vector_id_t>(i), vectors[i].data());
    if (!res.has_value()) {
      std::cerr << "error: insert failed for phrase " << i << ": "
                << res.error_message() << "\n";
      return 1;
    }
  }
  const double index_ms = ms_since(t_index);

  // --- Report --------------------------------------------------------------
  std::cout << "\n=== Ingestion complete ===\n";
  std::cout << "  phrases : " << phrases.size() << " (from " << opt.input << ")\n";
  std::cout << "  embedder: " << opt.embedder << " (" << dim << " dims, "
            << nonzero << " non-zero vectors)\n";
  std::cout << "  embed   : " << embed_ms << " ms\n";
  if (opt.use_hnsw) {
    std::cout << "  index   : HNSW (m=" << opt.hnsw_m << ", ef_construction="
              << opt.hnsw_efc << ", ef_search=" << opt.hnsw_ef << ")\n";
  } else {
    std::cout << "  index   : Flat (exact brute force)\n";
  }
  std::cout << "  build   : " << index_ms << " ms\n";

  // --- Search --------------------------------------------------------------
  if (opt.has_query) {
    auto qv = embed_query(opt.query);
    auto hits = collection->search(qv.data(), opt.topk);
    print_results(opt.query, hits, phrases);
    return 0;
  }

  std::cout << "\nInteractive search — type a query and press Enter (/quit to exit).\n";
  std::string line;
  while (true) {
    std::cout << "\nquery> " << std::flush;
    if (!std::getline(std::cin, line)) break;
    const std::string q = trim(line);
    if (q.empty()) continue;
    if (q == "/quit" || q == "/exit" || q == "/q") break;
    if (q == "/help") {
      std::cout << "  Type any text to search. /quit to exit.\n";
      continue;
    }
    auto qv = embed_query(q);
    auto hits = collection->search(qv.data(), opt.topk);
    print_results(q, hits, phrases);
  }
  std::cout << " Bye.\n";
  return 0;
}