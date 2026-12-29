#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <set>
#include <vector>

#include "vdb/flat_index.h"
#include "vdb/hnsw_index.h"

namespace {

using vdb::HnswParams;
using vdb::HnswIndex;
using vdb::Metric;
using vdb::SearchHit;
using vdb::vector_id_t;

std::vector<float> rand_vec(std::mt19937& rng, std::size_t d) {
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> v(d);
  for (auto& x : v) x = nd(rng);
  return v;
}

// Fraction of the true top-k (from `exact`) recovered in `approx`'s top-k.
double recall_at_k(const std::vector<SearchHit>& approx,
                   const std::vector<SearchHit>& exact, std::size_t k) {
  std::set<vector_id_t> truth;
  for (std::size_t i = 0; i < std::min(k, exact.size()); ++i) truth.insert(exact[i].id);
  if (truth.empty()) return 1.0;
  std::size_t found = 0;
  for (std::size_t i = 0; i < std::min(k, approx.size()); ++i) {
    if (truth.count(approx[i].id)) ++found;
  }
  return static_cast<double>(found) / static_cast<double>(truth.size());
}

// With ef_search >= n the beam search is effectively exhaustive, so recall
// should be at least ~1.0. This is the strongest correctness check on the
// graph construction and traversal.
TEST(Hnsw, NearExactRecallWithLargeEf) {
  const std::size_t d = 4, n = 60, k = 10;
  std::mt19937 rng(5);
  std::vector<std::vector<float>> data(n);
  for (auto& v : data) v = rand_vec(rng, d);

  HnswParams p;
  p.m = 16;
  p.ef_construction = 200;
  p.ef_search = n;  // >= n -> near-exhaustive
  p.seed = 5;
  HnswIndex hnsw(d, Metric::kL2, p);
  vdb::FlatIndex flat(d, Metric::kL2);
  for (std::size_t i = 0; i < n; ++i) {
    ASSERT_TRUE(hnsw.insert(i, data[i].data()).has_value());
    ASSERT_TRUE(flat.insert(i, data[i].data()).has_value());
  }

  const std::size_t queries = 20;
  double total_recall = 0.0;
  for (std::size_t q = 0; q < queries; ++q) {
    auto query = rand_vec(rng, d);
    total_recall += recall_at_k(hnsw.search(query.data(), k), flat.search(query.data(), k), k);
  }
  EXPECT_GE(total_recall / queries, 0.95);
}

// Recall should improve as ef_search grows, and a large ef should be very
// accurate on a realistic-sized dataset.
TEST(Hnsw, RecallScalesWithEfSearch) {
  const std::size_t d = 32, n = 2000, k = 10;
  std::mt19937 rng(42);
  std::vector<std::vector<float>> data(n);
  for (auto& v : data) v = rand_vec(rng, d);

  HnswParams p;
  p.m = 16;
  p.ef_construction = 200;
  p.seed = 42;
  HnswIndex hnsw(d, Metric::kL2, p);
  vdb::FlatIndex flat(d, Metric::kL2);
  for (std::size_t i = 0; i < n; ++i) {
    ASSERT_TRUE(hnsw.insert(i, data[i].data()).has_value());
    ASSERT_TRUE(flat.insert(i, data[i].data()).has_value());
  }

  const std::size_t queries = 50;
  std::vector<std::vector<float>> qs(queries);
  for (auto& q : qs) q = rand_vec(rng, d);
  std::vector<std::vector<SearchHit>> truth(queries);
  for (std::size_t i = 0; i < queries; ++i) truth[i] = flat.search(qs[i].data(), k);

  double recall_low = 0.0, recall_high = 0.0;
  hnsw.set_ef_search(10);
  for (std::size_t i = 0; i < queries; ++i) {
    recall_low += recall_at_k(hnsw.search(qs[i].data(), k), truth[i], k);
  }
  recall_low /= queries;

  hnsw.set_ef_search(200);
  for (std::size_t i = 0; i < queries; ++i) {
    recall_high += recall_at_k(hnsw.search(qs[i].data(), k), truth[i], k);
  }
  recall_high /= queries;

  EXPECT_GE(recall_high, 0.97);
  EXPECT_GE(recall_high, recall_low);  // more beam width never hurts recall
}

TEST(Hnsw, InsertSearchRemove) {
  HnswIndex idx(4, Metric::kL2);
  std::vector<float> a = {1, 0, 0, 0}, b = {0, 1, 0, 0}, c = {0, 0, 1, 0}, e = {0, 0, 0, 1};
  (void)idx.insert(1, a.data());
  (void)idx.insert(2, b.data());
  (void)idx.insert(3, c.data());
  (void)idx.insert(4, e.data());
  EXPECT_EQ(idx.size(), 4);

  auto hits = idx.search(a.data(), 2);
  ASSERT_EQ(hits.size(), 2);
  EXPECT_EQ(hits[0].id, 1u);  // a vector is its own nearest neighbor
  EXPECT_FLOAT_EQ(hits[0].distance, 0.0f);

  EXPECT_TRUE(idx.remove(2).has_value());
  EXPECT_FALSE(idx.contains(2));
  auto hits2 = idx.search(a.data(), 4);
  for (const auto& h : hits2) EXPECT_NE(h.id, 2u);
}

TEST(Hnsw, EmptyAndEdgeCases) {
  HnswIndex idx(4, Metric::kL2);
  std::vector<float> v = {1, 0, 0, 0};
  EXPECT_TRUE(idx.search(v.data(), 5).empty());
  EXPECT_EQ(idx.size(), 0);

  (void)idx.insert(0, v.data());
  EXPECT_TRUE(idx.search(v.data(), 0).empty());  // k == 0 returns nothing
  auto hits = idx.search(v.data(), 1);
  ASSERT_EQ(hits.size(), 1);
  EXPECT_EQ(hits[0].id, 0u);
}

TEST(Hnsw, ErrorCases) {
  HnswIndex idx(4, Metric::kL2);
  std::vector<float> v = {1, 0, 0, 0};
  EXPECT_TRUE(idx.insert(1, v.data()).has_value());
  EXPECT_FALSE(idx.insert(1, v.data()).has_value());  // duplicate id
  EXPECT_FALSE(idx.insert(2, nullptr).has_value());   // null vector
  EXPECT_FALSE(idx.remove(99).has_value());           // unknown id
}

TEST(Hnsw, InvalidParamsThrow) {
  EXPECT_THROW(HnswIndex(4, Metric::kL2, HnswParams{0, 10, 10, 1}), std::invalid_argument);
  EXPECT_THROW(HnswIndex(0, Metric::kL2), std::invalid_argument);
  EXPECT_THROW(HnswIndex(4, Metric::kL2, HnswParams{16, 0, 10, 1}), std::invalid_argument);
  EXPECT_THROW(HnswIndex(4, Metric::kL2, HnswParams{16, 10, 0, 1}), std::invalid_argument);
}

// The same seed must produce identical graphs and therefore identical results.
TEST(Hnsw, DeterministicWithSameSeed) {
  const std::size_t d = 8, n = 300;
  std::mt19937 rng(99);
  std::vector<std::vector<float>> data(n);
  for (auto& v : data) v = rand_vec(rng, d);
  std::vector<std::vector<float>> qs(10);
  for (auto& q : qs) q = rand_vec(rng, d);

  auto build_and_search = [&]() {
    HnswParams p;
    p.seed = 123;
    p.m = 16;
    p.ef_construction = 100;
    p.ef_search = 50;
    HnswIndex idx(d, Metric::kL2, p);
    for (std::size_t i = 0; i < n; ++i) (void)idx.insert(i, data[i].data());
    std::vector<std::vector<SearchHit>> res;
    for (const auto& q : qs) res.push_back(idx.search(q.data(), 5));
    return res;
  };

  const auto r1 = build_and_search();
  const auto r2 = build_and_search();
  ASSERT_EQ(r1.size(), r2.size());
  for (std::size_t i = 0; i < r1.size(); ++i) {
    ASSERT_EQ(r1[i].size(), r2[i].size());
    for (std::size_t j = 0; j < r1[i].size(); ++j) {
      EXPECT_EQ(r1[i][j].id, r2[i][j].id);
      EXPECT_FLOAT_EQ(r1[i][j].distance, r2[i][j].distance);
    }
  }
}

// Cosine must behave the same way as the exact index.
TEST(Hnsw, CosineMetricRecall) {
  const std::size_t d = 16, n = 500, k = 10;
  std::mt19937 rng(77);
  std::vector<std::vector<float>> data(n);
  for (auto& v : data) v = rand_vec(rng, d);

  HnswParams p;
  p.m = 16;
  p.ef_construction = 200;
  p.ef_search = 100;
  p.seed = 77;
  HnswIndex hnsw(d, Metric::kCosine, p);
  vdb::FlatIndex flat(d, Metric::kCosine);
  for (std::size_t i = 0; i < n; ++i) {
    (void)hnsw.insert(i, data[i].data());
    (void)flat.insert(i, data[i].data());
  }

  const std::size_t queries = 30;
  double total_recall = 0.0;
  for (std::size_t q = 0; q < queries; ++q) {
    auto query = rand_vec(rng, d);
    total_recall += recall_at_k(hnsw.search(query.data(), k), flat.search(query.data(), k), k);
  }
  EXPECT_GE(total_recall / queries, 0.95);
}

// Inner-product ordering must match the exact index too.
TEST(Hnsw, InnerProductMetricRecall) {
  const std::size_t d = 12, n = 400, k = 10;
  std::mt19937 rng(555);
  std::vector<std::vector<float>> data(n);
  for (auto& v : data) v = rand_vec(rng, d);

  HnswParams p;
  p.m = 16;
  p.ef_construction = 200;
  p.ef_search = 100;
  p.seed = 555;
  HnswIndex hnsw(d, Metric::kInnerProduct, p);
  vdb::FlatIndex flat(d, Metric::kInnerProduct);
  for (std::size_t i = 0; i < n; ++i) {
    (void)hnsw.insert(i, data[i].data());
    (void)flat.insert(i, data[i].data());
  }

  const std::size_t queries = 30;
  double total_recall = 0.0;
  for (std::size_t q = 0; q < queries; ++q) {
    auto query = rand_vec(rng, d);
    total_recall += recall_at_k(hnsw.search(query.data(), k), flat.search(query.data(), k), k);
  }
  EXPECT_GE(total_recall / queries, 0.95);
}

}  // namespace