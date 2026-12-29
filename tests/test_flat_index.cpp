#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <vector>

#include "vdb/distance.h"
#include "vdb/flat_index.h"

namespace {

using vdb::Metric;
using vdb::SearchHit;
using vdb::vector_id_t;

std::vector<float> rand_vec(std::mt19937& rng, std::size_t d) {
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> v(d);
  for (auto& x : v) x = nd(rng);
  return v;
}

// Independent brute-force reference used to validate FlatIndex.
std::vector<SearchHit> brute_force(
    const std::vector<std::vector<float>>& data, const std::vector<vector_id_t>& ids,
    const std::vector<char>& alive, const std::vector<float>& query, std::size_t k,
    Metric metric) {
  std::vector<std::pair<float, vector_id_t>> dists;
  for (std::size_t i = 0; i < data.size(); ++i) {
    if (!alive[i]) continue;
    float dist = 0.0f;
    if (metric == Metric::kL2) {
      dist = vdb::distance::l2sq(query.data(), data[i].data(), query.size());
    } else if (metric == Metric::kInnerProduct) {
      dist = -vdb::distance::dot(query.data(), data[i].data(), query.size());
    } else {
      dist = vdb::distance::cosine_distance(query.data(), data[i].data(), query.size());
    }
    dists.emplace_back(dist, ids[i]);
  }
  std::sort(dists.begin(), dists.end());
  std::vector<SearchHit> out;
  for (std::size_t i = 0; i < std::min(k, dists.size()); ++i) {
    out.push_back({dists[i].second, dists[i].first});
  }
  return out;
}

TEST(FlatIndex, BasicInsertSearchMatchesBruteForce) {
  const std::size_t d = 16, n = 200, k = 10;
  std::mt19937 rng(7);
  std::vector<std::vector<float>> data(n);
  for (auto& v : data) v = rand_vec(rng, d);

  vdb::FlatIndex idx(d, Metric::kL2);
  idx.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    ASSERT_TRUE(idx.insert(i, data[i].data()).has_value());
  }
  EXPECT_EQ(idx.size(), n);
  EXPECT_EQ(idx.dim(), d);
  EXPECT_EQ(idx.metric(), Metric::kL2);

  auto query = rand_vec(rng, d);
  auto hits = idx.search(query.data(), k);
  ASSERT_EQ(hits.size(), k);

  std::vector<vector_id_t> ids(n);
  std::vector<char> alive(n, 1);
  for (std::size_t i = 0; i < n; ++i) ids[i] = i;
  const auto expected = brute_force(data, ids, alive, query, k, Metric::kL2);

  ASSERT_EQ(hits.size(), expected.size());
  for (std::size_t i = 0; i < k; ++i) {
    EXPECT_EQ(hits[i].id, expected[i].id) << "position " << i;
    EXPECT_FLOAT_EQ(hits[i].distance, expected[i].distance);
  }
  // Results must be sorted by ascending distance.
  for (std::size_t i = 1; i < hits.size(); ++i) {
    EXPECT_LE(hits[i - 1].distance, hits[i].distance);
  }
}

TEST(FlatIndex, SelfIsNearest) {
  vdb::FlatIndex idx(4, Metric::kL2);
  std::vector<float> a = {1, 0, 0, 0};
  std::vector<float> b = {0, 1, 0, 0};
  (void)idx.insert(100, a.data());
  (void)idx.insert(200, b.data());
  auto hits = idx.search(a.data(), 2);
  ASSERT_EQ(hits.size(), 2);
  EXPECT_EQ(hits[0].id, 100u);
  EXPECT_FLOAT_EQ(hits[0].distance, 0.0f);
}

TEST(FlatIndex, KGreaterThanSizeReturnsAll) {
  vdb::FlatIndex idx(4, Metric::kL2);
  std::vector<float> v = {1, 0, 0, 0};
  (void)idx.insert(0, v.data());
  v = {0, 1, 0, 0};
  (void)idx.insert(1, v.data());
  auto hits = idx.search(v.data(), 100);
  EXPECT_EQ(hits.size(), 2);
}

TEST(FlatIndex, EmptyIndexSearch) {
  vdb::FlatIndex idx(4, Metric::kL2);
  std::vector<float> v = {1, 0, 0, 0};
  EXPECT_TRUE(idx.search(v.data(), 5).empty());
  EXPECT_EQ(idx.size(), 0);
}

TEST(FlatIndex, DuplicateIdIsRejected) {
  vdb::FlatIndex idx(4, Metric::kL2);
  std::vector<float> v = {1, 0, 0, 0};
  EXPECT_TRUE(idx.insert(1, v.data()).has_value());
  auto dup = idx.insert(1, v.data());
  EXPECT_FALSE(dup.has_value());
  EXPECT_EQ(idx.size(), 1);
}

TEST(FlatIndex, NullVectorIsRejected) {
  vdb::FlatIndex idx(4, Metric::kL2);
  EXPECT_FALSE(idx.insert(1, nullptr).has_value());
}

TEST(FlatIndex, RemoveAndContains) {
  vdb::FlatIndex idx(4, Metric::kL2);
  std::vector<float> a = {1, 0, 0, 0}, b = {0, 1, 0, 0}, c = {0, 0, 1, 0};
  (void)idx.insert(10, a.data());
  (void)idx.insert(20, b.data());
  (void)idx.insert(30, c.data());

  EXPECT_TRUE(idx.contains(10));
  EXPECT_TRUE(idx.contains(30));
  EXPECT_TRUE(idx.remove(20).has_value());
  EXPECT_FALSE(idx.contains(20));
  EXPECT_EQ(idx.size(), 2);

  auto hits = idx.search(a.data(), 5);
  for (const auto& h : hits) EXPECT_NE(h.id, 20u);

  // Removing an unknown id is an error.
  EXPECT_FALSE(idx.remove(999).has_value());
}

TEST(FlatIndex, SlotReuseAfterRemove) {
  vdb::FlatIndex idx(2, Metric::kL2);
  std::vector<float> a = {1, 0}, b = {0, 1};
  (void)idx.insert(1, a.data());
  (void)idx.insert(2, b.data());
  (void)idx.remove(1);
  EXPECT_EQ(idx.size(), 1);

  // Re-inserting should reuse the freed slot and keep results correct.
  std::vector<float> c = {1, 1};
  EXPECT_TRUE(idx.insert(3, c.data()).has_value());
  EXPECT_EQ(idx.size(), 2);
  auto hits = idx.search(c.data(), 2);
  EXPECT_EQ(hits.size(), 2);
  EXPECT_EQ(hits[0].id, 3u);
}

TEST(FlatIndex, ReinsertAfterRemoveWorks) {
  vdb::FlatIndex idx(3, Metric::kL2);
  std::vector<float> a = {1, 2, 3};
  EXPECT_TRUE(idx.insert(7, a.data()).has_value());
  EXPECT_TRUE(idx.remove(7).has_value());
  // The same id can be inserted again after removal.
  EXPECT_TRUE(idx.insert(7, a.data()).has_value());
  EXPECT_TRUE(idx.contains(7));
  EXPECT_EQ(idx.size(), 1);
}

TEST(FlatIndex, InnerProductMetric) {
  const std::size_t d = 6, n = 40;
  std::mt19937 rng(11);
  std::vector<std::vector<float>> data(n);
  for (auto& v : data) v = rand_vec(rng, d);

  vdb::FlatIndex idx(d, Metric::kInnerProduct);
  for (std::size_t i = 0; i < n; ++i) (void)idx.insert(i, data[i].data());

  auto query = rand_vec(rng, d);
  auto hits = idx.search(query.data(), 5);
  std::vector<vector_id_t> ids(n);
  std::vector<char> alive(n, 1);
  for (std::size_t i = 0; i < n; ++i) ids[i] = i;
  const auto expected = brute_force(data, ids, alive, query, 5, Metric::kInnerProduct);

  ASSERT_EQ(hits.size(), expected.size());
  for (std::size_t i = 0; i < hits.size(); ++i) {
    EXPECT_EQ(hits[i].id, expected[i].id) << "position " << i;
    EXPECT_NEAR(hits[i].distance, expected[i].distance, 1e-5f);
  }
}

TEST(FlatIndex, CosineMetricFindsTrueNearest) {
  const std::size_t d = 8, n = 50;
  std::mt19937 rng(3);
  std::vector<std::vector<float>> data(n);
  for (auto& v : data) v = rand_vec(rng, d);

  vdb::FlatIndex idx(d, Metric::kCosine);
  for (std::size_t i = 0; i < n; ++i) (void)idx.insert(i, data[i].data());

  auto query = rand_vec(rng, d);
  auto hits = idx.search(query.data(), 5);
  ASSERT_EQ(hits.size(), 5);

  // Independently find the true nearest neighbor by cosine similarity.
  std::size_t best = 0;
  float best_sim = -2.0f;
  for (std::size_t i = 0; i < n; ++i) {
    const float sim = vdb::distance::cosine_similarity(query.data(), data[i].data(), d);
    if (sim > best_sim) {
      best_sim = sim;
      best = i;
    }
  }
  EXPECT_EQ(hits[0].id, best);

  // Each returned distance must match cosine_distance for that id.
  for (const auto& h : hits) {
    const float expected =
        vdb::distance::cosine_distance(query.data(), data[h.id].data(), d);
    EXPECT_NEAR(h.distance, expected, 1e-4f);
  }
  for (std::size_t i = 1; i < hits.size(); ++i) {
    EXPECT_LE(hits[i - 1].distance, hits[i].distance);
  }
}

}  // namespace