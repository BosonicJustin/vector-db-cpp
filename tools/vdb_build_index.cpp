// vdb-build-index — build and persist a ColBERT multi-vector index from a text
// corpus. Shows live progress + throughput. No UI, no search — just build &
// save, so a running database can load the index afterwards.
//
// Pipeline (defaults = measured peak, see docs/colbert-indexing.md):
//   sequence packing (FFD bin-pack docs into full-length sequences with
//   block-diagonal attention; bucketing auto-off) -> packed/batched encoder
//   across a thread pool -> append to MultiVectorIndex -> save to disk.
//   --pack 0 falls back to the padded-batch path with length bucketing.
//
// Usage:
//   vdb-build-index [--corpus F] [--model P] [--vocab P] [--out INDEX]
//                   [--batch B] [--threads T] [--bucket 0|1]

#include <vdb/colbert.h>
#include <vdb/multi_vector_index.h>

#include <atomic>
#include <chrono>
#include <cstdio>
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

std::string eta_string(double secs) {
  if (secs < 0 || secs > 1e9) return "--:--";
  int s = static_cast<int>(secs);
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%d:%02d", s / 60, s % 60);
  return buf;
}
}  // namespace

int main(int argc, char** argv) {
  std::string corpus = "data/text_100k.txt";
  std::string model = "models/colbertv2/model.safetensors";
  std::string vocab = "models/colbertv2/vocab.txt";
  std::string out = "data/colbert.idx";
  std::size_t limit = 0;  // 0 = encode the whole corpus
  std::size_t batch = 256;
  int threads_opt = 0;
  int bucket_opt = -1;  // -1 = auto: off when packing (FFD handles lengths), on otherwise
  int pack_len = 180;   // sequence-packing length; 0 = padded batch path

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--corpus") {
      corpus = next();
    } else if (a == "--model") {
      model = next();
    } else if (a == "--vocab") {
      vocab = next();
    } else if (a == "--out") {
      out = next();
    } else if (a == "--limit") {
      limit = static_cast<std::size_t>(std::strtoul(next(), nullptr, 10));
    } else if (a == "--batch") {
      batch = std::max<std::size_t>(1, std::strtoul(next(), nullptr, 10));
    } else if (a == "--threads") {
      threads_opt = std::atoi(next());
    } else if (a == "--bucket") {
      bucket_opt = std::atoi(next());
    } else if (a == "--pack") {
      pack_len = std::atoi(next());
    } else if (a == "--help" || a == "-h") {
      std::cout << "Usage: vdb-build-index [--corpus F] [--model P] [--vocab P]\n"
                   "                        [--out INDEX] [--limit N] [--batch B]\n"
                   "                        [--threads T] [--bucket 0|1] [--pack L]\n"
                   "Defaults: --pack 180 (sequence packing; bucketing auto-off),\n"
                   "          --batch 256, --threads = hw concurrency.\n"
                   "--pack 0 falls back to the padded-batch path (bucketing on).\n";
      return 0;
    }
  }

  // Bucketing is only useful for the padded path: with FFD sequence packing
  // the sort would feed uniform-length blocks to the packer, leaving a
  // ~7-row tail per pack (measured slower). Auto-off when packing.
  const bool bucket = bucket_opt >= 0 ? (bucket_opt != 0) : (pack_len <= 0);

  // --- read corpus ---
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

  // --- batches (bucketed by length to minimize padding) ---
  std::vector<std::size_t> order(N);
  std::iota(order.begin(), order.end(), 0);
  if (bucket) {
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return word_count(texts[a]) < word_count(texts[b]);
    });
  }
  std::vector<std::vector<std::size_t>> batches;
  for (std::size_t i = 0; i < N; i += batch) {
    batches.emplace_back(order.begin() + static_cast<std::ptrdiff_t>(i),
                         order.begin() + static_cast<std::ptrdiff_t>(std::min(i + batch, N)));
  }
  unsigned hw = std::thread::hardware_concurrency();
  std::size_t nthreads = threads_opt > 0 ? static_cast<std::size_t>(threads_opt)
                                         : (hw ? hw : 4u);
  if (nthreads > batches.size()) nthreads = batches.size();

  std::cout << "Building ColBERT index: " << N << " docs, batch=" << batch
            << ", threads=" << nthreads << ", bucketing=" << (bucket ? "on" : "off")
            << ", pack=" << (pack_len > 0 ? std::to_string(pack_len) : std::string("off"))
            << "\n";

  // --- model ---
  vdb::ColBert colbert(model, vocab);
  vdb::MultiVectorIndex index(colbert.config().projection_dim);

  using clock = std::chrono::steady_clock;
  const auto t0 = clock::now();

  // --- parallel encode with live progress ---
  std::vector<std::vector<std::vector<float>>> encoded(N);
  std::atomic<std::size_t> done(0);
  {
    std::atomic<std::size_t> next_batch(0);
    auto worker = [&]() {
      for (std::size_t bi = next_batch.fetch_add(1); bi < batches.size();
           bi = next_batch.fetch_add(1)) {
        const auto& bidx = batches[bi];
        std::vector<std::string> chunk;
        chunk.reserve(bidx.size());
        for (std::size_t oi : bidx) chunk.push_back(texts[oi]);
        auto mvs = pack_len > 0 ? colbert.encode_batch_packed(chunk, pack_len)
                                : colbert.encode_batch(chunk);
        for (std::size_t j = 0; j < mvs.size(); ++j)
          encoded[bidx[j]] = std::move(mvs[j]);
        done.fetch_add(bidx.size());
      }
    };
    std::vector<std::thread> pool;
    pool.reserve(nthreads);
    for (std::size_t t = 0; t < nthreads; ++t) pool.emplace_back(worker);

    // Progress reporter (main thread) — in-place bar + throughput + ETA.
    const int BAR = 36;
    while (true) {
      const std::size_t d = done.load();
      if (d >= N) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
      const std::size_t d2 = done.load();
      const double el = std::chrono::duration<double>(clock::now() - t0).count();
      const double rate = el > 0 ? static_cast<double>(d2) / el : 0.0;
      const double eta = rate > 0 ? (N - d2) / rate : 0.0;
      int filled = static_cast<int>(BAR * static_cast<double>(d2) / N);
      if (filled > BAR) filled = BAR;
      std::printf("\r  [");
      for (int k = 0; k < BAR; ++k) std::fputc(k < filled ? '#' : '-', stdout);
      std::printf("] %5.1f%%  %zu/%zu  %6.0f doc/s  ETA %s  ",
                  100.0 * static_cast<double>(d2) / N, d2, N, rate,
                  eta_string(eta).c_str());
      std::fflush(stdout);
    }
    for (auto& th : pool) th.join();
  }
  std::printf("\n");
  const double encode_secs =
      std::chrono::duration<double>(clock::now() - t0).count();

  // --- build index (original order) + save ---
  const auto t1 = clock::now();
  std::size_t token_vecs = 0;
  for (const auto& mv : encoded) {
    index.add_document(mv);
    token_vecs += mv.size();
  }
  try {
    index.save(out);
  } catch (const std::exception& e) {
    std::cerr << "error saving index: " << e.what() << "\n";
    return 1;
  }
  const double index_secs =
      std::chrono::duration<double>(clock::now() - t1).count();
  const double total_secs = std::chrono::duration<double>(clock::now() - t0).count();

  std::ifstream sz(out, std::ios::binary);
  sz.seekg(0, std::ios::end);
  const double file_mb = static_cast<double>(sz.tellg()) / 1e6;

  std::cout << "\n=== Index built ===\n"
            << "  docs           : " << N << "\n"
            << "  token vectors  : " << token_vecs << "  (dim " << index.dimension()
            << ")\n"
            << "  encode time    : " << encode_secs << " s\n"
            << "  throughput     : " << (N / encode_secs) << " docs/sec\n"
            << "  index build    : " << index_secs << " s\n"
            << "  total time     : " << total_secs << " s\n"
            << "  saved index    : " << out << "  (~" << file_mb << " MB)\n";
  return 0;
}