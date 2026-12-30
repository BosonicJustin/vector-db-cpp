#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "vdb/bm25.h"

namespace {

TEST(Bm25, Tokenize) {
  auto t = vdb::Bm25Index::tokenize("Hello, World! The-quick  BROWN fox.");
  std::vector<std::string> want = {"hello", "world", "the", "quick", "brown", "fox"};
  EXPECT_EQ(t, want);
}

TEST(Bm25, RanksRelevantDocsFirst) {
  vdb::Bm25Index idx;
  // Doc 0 repeats query terms and is short => dominates on tf + length norm.
  idx.add_document(0, "ocean current coral ocean current");
  idx.add_document(1, "bread is a staple food in many countries");
  idx.add_document(2, "coral reef bleaching threatens the ocean current");
  idx.add_document(3, "mountain rivers carve through ancient forest at dawn");

  const auto hits = idx.search("ocean current coral", 4);
  ASSERT_EQ(hits.size(), 2u);  // only docs 0 and 2 contain query terms
  EXPECT_EQ(hits[0].first, 0u);
  EXPECT_EQ(hits[1].first, 2u);
  EXPECT_GT(hits[0].second, hits[1].second);
  for (const auto& h : hits) EXPECT_NE(h.first, 1u);
}

TEST(Bm25, IdfDownweightsCommonTerms) {
  vdb::Bm25Index idx;
  // "data" appears everywhere; "zebra" appears once.
  for (int i = 0; i < 10; ++i) idx.add_document(i, "data data data and noise");
  idx.add_document(10, "zebra");
  const auto common = idx.search("data", 1);
  const auto rare = idx.search("zebra", 1);
  ASSERT_EQ(common.size(), 1u);
  ASSERT_EQ(rare.size(), 1u);
  EXPECT_GT(rare[0].second, common[0].second);  // rare term => higher score
}

TEST(Bm25, RrfFuse) {
  const std::vector<std::pair<std::size_t, float>> a = {{0, 9.0f}, {1, 8.0f}, {2, 7.0f}};
  const std::vector<std::pair<std::size_t, float>> b = {{3, 9.0f}, {1, 8.0f}, {4, 7.0f}};
  const auto fused = vdb::Bm25Index::rrf_fuse(a, b, 10);
  // doc 1 appears in both lists (rank 2 in each): 1/62 + 1/62 — highest.
  EXPECT_EQ(fused[0].first, 1u);
  // Remaining order follows single-list rank: 0 and 3 tie at rank 1 each
  // (tie broken by doc id), then 2 and 4.
  EXPECT_EQ(fused[1].first, 0u);
  EXPECT_EQ(fused[2].first, 3u);
  EXPECT_EQ(fused[3].first, 2u);
  EXPECT_EQ(fused[4].first, 4u);
  // Capped at k.
  EXPECT_EQ(vdb::Bm25Index::rrf_fuse(a, b, 2).size(), 2u);
}

TEST(Bm25, AppendOrderEnforced) {
  vdb::Bm25Index idx;
  idx.add_document(0, "one");
  EXPECT_THROW(idx.add_document(5, "skip"), std::runtime_error);
}

}  // namespace