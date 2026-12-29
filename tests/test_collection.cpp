#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <set>
#include <span>
#include <tuple>
#include <vector>

#include "vdb/collection.h"

namespace {

using vdb::Collection;
using vdb::CollectionConfig;
using vdb::IndexType;
using vdb::Metric;
using vdb::SearchHit;
using vdb::vector_id_t;

std::vector<float> rand_vec(std::mt19937& rng, std::size_t d) {
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> v(d);
  for (auto& x : v) x = nd(rng);
  return v;
}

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

std::unique_ptr<Collection> make_collection(IndexType type, Metric metric) {
  CollectionConfig cfg;
  cfg.dim = 16;
  cfg.metric = metric;
  cfg.index_type = type;
  cfg.hnsw.m = 16;
  cfg.hnsw.ef_construction = 200;
  cfg.hnsw.ef_search = 100;
  cfg.hnsw.seed = 1;
  auto result = Collection::create(cfg);
  EXPECT_TRUE(result.has_value()) << result.error_message();
  if (!result.has_value()) return nullptr;
  return std::move(result).value();
}

class CollectionTest : public ::testing::TestWithParam<std::tuple<IndexType, Metric>> {};

// Every (index, metric) combination must return sensible, correctly-ordered
// results, and HNSW must stay close to the exact index.
TEST_P(CollectionTest, SearchRecallAndOrdering) {
  const auto [index_type, metric] = GetParam();
  const std::size_t d = 16, n = 500, k = 10;
  std::mt19937 rng(2024);
  std::vector<std::vector<float>> data(n);
  for (auto& v : data) v = rand_vec(rng, d);

  auto col = make_collection(index_type, metric);
  ASSERT_NE(col, nullptr);
  EXPECT_EQ(col->dim(), d);
  EXPECT_EQ(col->metric(), metric);
  EXPECT_EQ(col->index_type(), index_type);

  for (std::size_t i = 0; i < n; ++i) {
    ASSERT_TRUE(col->insert(i, data[i].data()).has_value());
  }
  EXPECT_EQ(col->size(), n);
  EXPECT_FALSE(col->empty());

  auto flat = make_collection(IndexType::kFlat, metric);
  ASSERT_NE(flat, nullptr);
  for (std::size_t i = 0; i < n; ++i) {
    ASSERT_TRUE(flat->insert(i, data[i].data()).has_value());
  }

  const std::size_t queries = 30;
  double total_recall = 0.0;
  for (std::size_t q = 0; q < queries; ++q) {
    auto query = rand_vec(rng, d);
    auto approx = col->search(query.data(), k);
    auto exact = flat->search(query.data(), k);
    ASSERT_EQ(approx.size(), k);
    // Results must be sorted by ascending distance.
    for (std::size_t i = 1; i < approx.size(); ++i) {
      EXPECT_LE(approx[i - 1].distance, approx[i].distance);
    }
    total_recall += recall_at_k(approx, exact, k);
  }
  const double avg = total_recall / queries;

  if (index_type == IndexType::kFlat) {
    EXPECT_GE(avg, 0.999);  // exact index must match itself
  } else {
    EXPECT_GE(avg, 0.95);   // approximate but high-recall
  }
}

INSTANTIATE_TEST_SUITE_P(
    AllConfigs, CollectionTest,
    ::testing::Combine(::testing::Values(IndexType::kFlat, IndexType::kHnsw),
                       ::testing::Values(Metric::kL2, Metric::kInnerProduct, Metric::kCosine)));

TEST(Collection, InvalidDimIsRejected) {
  CollectionConfig cfg;
  cfg.dim = 0;
  auto result = Collection::create(cfg);
  EXPECT_FALSE(result.has_value());
}

TEST(Collection, InvalidHnswParamsAreReportedNotThrown) {
  CollectionConfig cfg;
  cfg.dim = 4;
  cfg.index_type = IndexType::kHnsw;
  cfg.hnsw.m = 0;  // invalid
  auto result = Collection::create(cfg);
  EXPECT_FALSE(result.has_value());
}

TEST(Collection, RemoveAndContains) {
  CollectionConfig cfg;
  cfg.dim = 4;
  cfg.index_type = IndexType::kFlat;
  auto col = std::move(Collection::create(cfg).value());

  std::vector<float> a = {1, 0, 0, 0}, b = {0, 1, 0, 0};
  (void)col->insert(1, a.data());
  (void)col->insert(2, b.data());
  EXPECT_TRUE(col->contains(1));
  EXPECT_TRUE(col->remove(1).has_value());
  EXPECT_FALSE(col->contains(1));
  EXPECT_EQ(col->size(), 1);
}

TEST(Collection, SpanOverloads) {
  CollectionConfig cfg;
  cfg.dim = 3;
  cfg.index_type = IndexType::kHnsw;
  auto col = std::move(Collection::create(cfg).value());

  std::vector<float> a = {1, 0, 0}, b = {0, 1, 0};
  std::span<const float> sa(a), sb(b);
  (void)col->insert(1, sa);
  (void)col->insert(2, sb);

  auto hits = col->search(sa, 1);
  ASSERT_EQ(hits.size(), 1);
  EXPECT_EQ(hits[0].id, 1u);
}

TEST(Collection, SetEfSearchIsNoOpForFlat) {
  CollectionConfig cfg;
  cfg.dim = 4;
  cfg.index_type = IndexType::kFlat;
  auto col = std::move(Collection::create(cfg).value());
  std::vector<float> a = {1, 0, 0, 0};
  (void)col->insert(1, a.data());
  col->set_ef_search(123);  // should not crash or change flat behavior
  auto hits = col->search(a.data(), 1);
  ASSERT_EQ(hits.size(), 1);
  EXPECT_EQ(hits[0].id, 1u);
}

}  // namespace