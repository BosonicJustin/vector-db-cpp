// Recall / latency evaluation harness for the vdb indexes.
//
// Generates a synthetic Gaussian dataset, computes exact ground truth with the
// flat index, then builds an HNSW index and sweeps ef_search to report the
// recall@k vs. queries-per-second trade-off.
//
// Usage:
//   vdb_eval [--n 10000] [--d 64] [--queries 100] [--k 10] [--m 16]
//            [--efc 200] [--seed 42] [--metric l2|ip|cosine]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "vdb/collection.h"
#include "vdb/flat_index.h"
#include "vdb/hnsw_index.h"

namespace {

struct Args {
  std::size_t n = 10000;
  std::size_t d = 64;
  std::size_t queries = 100;
  std::size_t k = 10;
  std::size_t m = 16;
  std::size_t ef_construction = 200;
  std::uint64_t seed = 42;
  vdb::Metric metric = vdb::Metric::kL2;
};

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
    if (arg == "--n") {
      a.n = std::stoul(next());
    } else if (arg == "--d") {
      a.d = std::stoul(next());
    } else if (arg == "--queries") {
      a.queries = std::stoul(next());
    } else if (arg == "--k") {
      a.k = std::stoul(next());
    } else if (arg == "--m") {
      a.m = std::stoul(next());
    } else if (arg == "--efc") {
      a.ef_construction = std::stoul(next());
    } else if (arg == "--seed") {
      a.seed = std::stoull(next());
    } else if (arg == "--metric") {
      const std::string m = next();
      if (m == "l2") {
        a.metric = vdb::Metric::kL2;
      } else if (m == "ip") {
        a.metric = vdb::Metric::kInnerProduct;
      } else if (m == "cosine") {
        a.metric = vdb::Metric::kCosine;
      }
    }
  }
  return a;
}

double recall_at_k(const std::vector<vdb::SearchHit>& approx,
                   const std::vector<vdb::SearchHit>& exact, std::size_t k) {
  std::set<vdb::vector_id_t> truth;
  for (std::size_t i = 0; i < std::min(k, exact.size()); ++i) truth.insert(exact[i].id);
  if (truth.empty()) return 1.0;
  std::size_t found = 0;
  for (std::size_t i = 0; i < std::min(k, approx.size()); ++i) {
    if (truth.count(approx[i].id)) ++found;
  }
  return static_cast<double>(found) / static_cast<double>(truth.size());
}

}  // namespace

int main(int argc, char** argv) {
  const Args args = parse_args(argc, argv);
  std::printf(
      "vdb eval | n=%zu d=%zu queries=%zu k=%zu m=%zu ef_construction=%zu "
      "metric=%s seed=%llu\n",
      args.n, args.d, args.queries, args.k, args.m, args.ef_construction,
      vdb::to_string(args.metric), static_cast<unsigned long long>(args.seed));

  std::mt19937_64 rng(args.seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  std::vector<float> data(args.n * args.d);
  for (auto& x : data) x = nd(rng);
  std::vector<float> queries(args.queries * args.d);
  for (auto& x : queries) x = nd(rng);

  using clock = std::chrono::steady_clock;

  // --- Ground truth + flat baseline -------------------------------------
  vdb::FlatIndex flat(args.d, args.metric);
  flat.reserve(args.n);
  auto t0 = clock::now();
  for (std::size_t i = 0; i < args.n; ++i) {
    if (!flat.insert(i, data.data() + i * args.d).has_value()) {
      std::cerr << "vdb-eval: flat insert failed\n";
      return 1;
    }
  }
  auto t1 = clock::now();
  const double flat_build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  std::vector<std::vector<vdb::SearchHit>> truth(args.queries);
  auto tq0 = clock::now();
  for (std::size_t q = 0; q < args.queries; ++q) {
    truth[q] = flat.search(queries.data() + q * args.d, args.k);
  }
  auto tq1 = clock::now();
  const double flat_query_ms = std::chrono::duration<double, std::milli>(tq1 - tq0).count();
  const double flat_us_per_query = flat_query_ms * 1000.0 / static_cast<double>(args.queries);

  std::printf("flat | build=%8.1f ms | query=%9.2f us/q | %zu x %zu\n", flat_build_ms,
              flat_us_per_query, args.n, args.d);

  // --- HNSW build --------------------------------------------------------
  vdb::HnswParams p;
  p.m = args.m;
  p.ef_construction = args.ef_construction;
  p.ef_search = 64;
  p.seed = args.seed;
  vdb::HnswIndex hnsw(args.d, args.metric, p);

  auto h0 = clock::now();
  for (std::size_t i = 0; i < args.n; ++i) {
    if (!hnsw.insert(i, data.data() + i * args.d).has_value()) {
      std::cerr << "vdb-eval: hnsw insert failed\n";
      return 1;
    }
  }
  auto h1 = clock::now();
  const double hnsw_build_ms = std::chrono::duration<double, std::milli>(h1 - h0).count();

  std::printf("hnsw | build=%8.1f ms | max_level=%zu slots=%zu\n\n", hnsw_build_ms,
              hnsw.max_level(), hnsw.num_slots());

  // --- ef_search sweep ---------------------------------------------------
  std::printf("%-10s %-10s %-12s %-12s\n", "ef_search", "recall@k", "us/query", "qps");
  std::printf("-------------------------------------------------------------\n");
  for (std::size_t ef : {10, 20, 40, 80, 160, 320}) {
    hnsw.set_ef_search(ef);

    // Warm up so the first measured iteration is not penalized by cold caches.
    for (std::size_t q = 0; q < std::min<std::size_t>(5, args.queries); ++q) {
      hnsw.search(queries.data() + q * args.d, args.k);
    }

    auto s0 = clock::now();
    double total_recall = 0.0;
    for (std::size_t q = 0; q < args.queries; ++q) {
      auto hits = hnsw.search(queries.data() + q * args.d, args.k);
      total_recall += recall_at_k(hits, truth[q], args.k);
    }
    auto s1 = clock::now();

    const double ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
    const double recall = total_recall / static_cast<double>(args.queries);
    const double us_per_query = ms * 1000.0 / static_cast<double>(args.queries);
    const double qps = static_cast<double>(args.queries) / (ms / 1000.0);
    std::printf("%-10zu %-10.4f %-12.2f %-12.0f\n", ef, recall, us_per_query, qps);
  }

  return 0;
}