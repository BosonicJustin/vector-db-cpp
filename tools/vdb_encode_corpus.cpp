// vdb-encode-corpus — encoding-throughput harness: sweeps batch size, thread
// count and bucketing against the padded-batch path (ColBert::encode_batch).
// For production index builds use vdb-build-index, whose defaults add
// sequence packing (the current throughput peak).
//
// Optimization levers (measured against each other):
//   --batch B    docs per batched forward (big GEMMs amortize the weights)
//   --threads T  worker threads pulling batches off a shared counter
//   --bucket 0/1 length bucketing (default 1): sort docs by length so each
//                batch pads to a near-uniform length instead of the batch max.
//                With random batching most GEMM rows are padding (~70% here);
//                bucketing reclaims that compute.
//
// Encoding is batched (ColBert::encode_batch); results are scattered back to
// original document order, then appended to the index sequentially.
//
// Usage:
//   vdb-encode-corpus [--corpus F] [--model P] [--vocab P] [--limit N]
//                     [--batch B] [--threads T] [--bucket 0|1]

#include <vdb/colbert.h>
#include <vdb/multi_vector_index.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace {
std::size_t word_count(const std::string& s) {
  std::size_t c = 0;
  bool in = false;
  for (char ch : s) {
    if (std::isspace(static_cast<unsigned char>(ch))) {
      in = false;
    } else if (!in) {
      ++c;
      in = true;
    }
  }
  return c;
}
}  // namespace

int main(int argc, char** argv) {
  std::string corpus = "data/text_100k.txt";
  std::string model = "models/colbertv2/model.safetensors";
  std::string vocab = "models/colbertv2/vocab.txt";
  std::size_t limit = 0;
  std::size_t batch = 256;
  int threads_opt = 0;
  bool bucket = true;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--corpus") {
      corpus = next();
    } else if (a == "--model") {
      model = next();
    } else if (a == "--vocab") {
      vocab = next();
    } else if (a == "--limit") {
      limit = static_cast<std::size_t>(std::strtoul(next(), nullptr, 10));
    } else if (a == "--batch") {
      batch = static_cast<std::size_t>(std::strtoul(next(), nullptr, 10));
      if (batch == 0) batch = 1;
    } else if (a == "--threads") {
      threads_opt = std::atoi(next());
    } else if (a == "--bucket") {
      bucket = (std::atoi(next()) != 0);
    } else if (a == "--help" || a == "-h") {
      std::cout << "Usage: vdb-encode-corpus [--corpus F] [--model P] [--vocab P]\n"
                   "                         [--limit N] [--batch B] [--threads T]\n"
                   "                         [--bucket 0|1]\n";
      return 0;
    }
  }

  std::vector<std::string> texts;
  {
    std::ifstream in(corpus);
    if (!in) {
      std::cerr << "error: cannot open corpus: " << corpus << "\n";
      return 1;
    }
    std::string line;
    while (std::getline(in, line)) {
      if (!line.empty()) texts.push_back(line);
      if (limit && texts.size() >= limit) break;
    }
  }
  const std::size_t N = texts.size();
  if (N == 0) {
    std::cerr << "error: corpus is empty\n";
    return 1;
  }

  // Build batches as lists of ORIGINAL indices. With bucketing, sort by length
  // so each batch is near-uniform (minimal padding); otherwise original order.
  std::vector<std::size_t> order(N);
  std::iota(order.begin(), order.end(), 0);
  if (bucket) {
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return word_count(texts[a]) < word_count(texts[b]); });
  }
  std::vector<std::vector<std::size_t>> batches;
  for (std::size_t i = 0; i < N; i += batch) {
    std::vector<std::size_t> bidx(order.begin() + static_cast<std::ptrdiff_t>(i),
                                  order.begin() + static_cast<std::ptrdiff_t>(std::min(i + batch, N)));
    batches.push_back(std::move(bidx));
  }

  unsigned hw = std::thread::hardware_concurrency();
  std::size_t nthreads = threads_opt > 0 ? static_cast<std::size_t>(threads_opt)
                                         : (hw ? hw : 4u);
  if (nthreads > batches.size()) nthreads = batches.size();

  vdb::ColBert colbert(model, vocab);
  vdb::MultiVectorIndex index(colbert.config().projection_dim);

  using clock = std::chrono::steady_clock;

  // --- parallel batched encode (results scattered back to original order) ---
  std::vector<std::vector<std::vector<float>>> encoded(N);
  const auto t0 = clock::now();
  {
    std::atomic<std::size_t> next_batch(0);
    auto worker = [&]() {
      for (std::size_t bi = next_batch.fetch_add(1); bi < batches.size();
           bi = next_batch.fetch_add(1)) {
        const auto& bidx = batches[bi];
        std::vector<std::string> chunk;
        chunk.reserve(bidx.size());
        for (std::size_t oi : bidx) chunk.push_back(texts[oi]);
        auto mvs = colbert.encode_batch(chunk);
        for (std::size_t j = 0; j < mvs.size(); ++j)
          encoded[bidx[j]] = std::move(mvs[j]);
      }
    };
    std::vector<std::thread> pool;
    pool.reserve(nthreads);
    for (std::size_t t = 0; t < nthreads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
  }
  const double encode_secs =
      std::chrono::duration<double>(clock::now() - t0).count();

  // --- build index (original order) ---
  const auto t1 = clock::now();
  std::size_t token_vecs = 0;
  for (const auto& mv : encoded) {
    index.add_document(mv);
    token_vecs += mv.size();
  }
  const double index_secs = std::chrono::duration<double>(clock::now() - t1).count();

  const double docs_per_sec = N / encode_secs;
  std::cout << "\n=== ColBERT encoding throughput ===\n"
            << "  docs           : " << N << "\n"
            << "  batch / threads: " << batch << " / " << nthreads
            << "   bucketing: " << (bucket ? "ON" : "off") << "\n"
            << "  encode time    : " << encode_secs << " s\n"
            << "  throughput     : " << docs_per_sec << " docs/sec  ("
            << (encode_secs / N) * 1000.0 << " ms/doc)\n"
            << "  index build    : " << index_secs << " s  (" << index.num_docs()
            << " docs, " << token_vecs << " token vectors)\n";
  if (N < 100000) {
    std::cout << "  extrapolated   : ~" << (100000.0 / docs_per_sec) / 60.0
              << " min for 100k docs\n";
  }
  std::cout << "  index memory   : ~" << (token_vecs * index.dimension() * 4 / 1e6)
            << " MB (float32)\n";
  return 0;
}