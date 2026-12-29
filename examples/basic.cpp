// Minimal end-to-end usage example for the vdb library.
#include <cstdio>
#include <random>
#include <vector>

#include "vdb/vdb.h"

int main() {
  const std::size_t dim = 8;
  const std::size_t num_vectors = 1000;

  vdb::CollectionConfig cfg;
  cfg.dim = dim;
  cfg.metric = vdb::Metric::kL2;
  cfg.index_type = vdb::IndexType::kHnsw;
  cfg.hnsw.m = 16;
  cfg.hnsw.ef_construction = 200;
  cfg.hnsw.ef_search = 64;

  auto collection_result = vdb::Collection::create(cfg);
  if (!collection_result.has_value()) {
    std::fprintf(stderr, "failed to create collection: %s\n",
                 collection_result.error_message().c_str());
    return 1;
  }
  auto collection = std::move(collection_result).value();

  // Insert some random vectors.
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (std::size_t i = 0; i < num_vectors; ++i) {
    std::vector<float> v(dim);
    for (auto& x : v) x = nd(rng);
    if (!collection->insert(i, v.data()).has_value()) {
      std::fprintf(stderr, "insert failed\n");
      return 1;
    }
  }
  std::printf("inserted %zu vectors (dim=%zu)\n", collection->size(), collection->dim());

  // Search for the nearest neighbors of a random query.
  std::vector<float> query(dim);
  for (auto& x : query) x = nd(rng);

  auto hits = collection->search(query.data(), 5);
  std::printf("top-%zu nearest neighbors:\n", hits.size());
  for (const auto& hit : hits) {
    std::printf("  id=%llu  distance=%.4f\n", static_cast<unsigned long long>(hit.id),
                hit.distance);
  }

  return 0;
}