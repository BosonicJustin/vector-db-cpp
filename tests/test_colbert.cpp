#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "vdb/colbert.h"

// Integration tests against the real colbertv2.0 model. Skipped unless
// VDB_COLBERT_MODEL and VDB_COLBERT_VOCAB are set.
//
// These verify the BATCHED forward pass (padding + attention masking) agrees
// with the single-sequence path — the key correctness guarantee that lets us
// use batching for throughput.

namespace {

vdb::ColBert* load_model() {
  const char* m = std::getenv("VDB_COLBERT_MODEL");
  const char* v = std::getenv("VDB_COLBERT_VOCAB");
  if (!m || !v) return nullptr;
  return new vdb::ColBert(m, v);
}

float max_abs_diff(const std::vector<std::vector<float>>& a,
                   const std::vector<std::vector<float>>& b) {
  float d = 0.0f;
  if (a.size() != b.size()) return 1e30f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].size() != b[i].size()) return 1e30f;
    for (std::size_t j = 0; j < a[i].size(); ++j)
      d = std::max(d, std::fabs(a[i][j] - b[i][j]));
  }
  return d;
}

}  // namespace

TEST(ColBert, BatchedOfOneMatchesSingle) {
  std::unique_ptr<vdb::ColBert> m{load_model()};
  if (!m) GTEST_SKIP() << "colbert model/vocab not set";
  const std::string doc = "the ocean current shapes the coral reef ecosystem";
  const auto single = m->encode(doc);
  const auto batched = m->encode_batch({doc});  // batch of 1 -> no padding
  ASSERT_EQ(batched.size(), 1u);
  const float d = max_abs_diff(single, batched[0]);
  std::cout << "  batch-of-1 vs single max abs diff: " << d << "\n";
  EXPECT_LT(d, 1e-3f);  // should be near-exact (identical GEMM shapes)
}

TEST(ColBert, BatchedMatchesSingleWithPadding) {
  std::unique_ptr<vdb::ColBert> m{load_model()};
  if (!m) GTEST_SKIP() << "colbert model/vocab not set";
  const std::vector<std::string> docs = {
      "the ocean current shapes the coral reef ecosystem",  // long
      "bread",                                              // very short
      "a deep learning algorithm trains on large datasets",
      "mountain rivers carve through the ancient forest at dawn",
  };
  std::vector<std::vector<std::vector<float>>> single;
  for (const auto& d : docs) single.push_back(m->encode(d));
  const auto batched = m->encode_batch(docs);  // padded to longest
  ASSERT_EQ(batched.size(), docs.size());

  float worst = 0.0f;
  for (std::size_t i = 0; i < docs.size(); ++i) {
    ASSERT_EQ(batched[i].size(), single[i].size())
        << "doc " << i << " token count differs (batched=" << batched[i].size()
        << " single=" << single[i].size() << ")";
    worst = std::max(worst, max_abs_diff(single[i], batched[i]));
  }
  std::cout << "  batched-vs-single (padded) max abs diff: " << worst << "\n";
  EXPECT_LT(worst, 1e-2f);  // FP noise from padding + different GEMM blocking
}

TEST(ColBert, PackedMatchesSingle) {
  std::unique_ptr<vdb::ColBert> m{load_model()};
  if (!m) GTEST_SKIP() << "colbert model/vocab not set";
  // Several short docs so several blocks land in one packed sequence
  // (block-diagonal attention must keep them independent).
  const std::vector<std::string> docs = {
      "the ocean current shapes the coral reef ecosystem",
      "bread",
      "a deep learning algorithm trains on large datasets",
      "mountain rivers carve through the ancient forest at dawn",
      "bread",
      "the quick brown fox jumps over the lazy dog near a river",
      "bread",
  };
  std::vector<std::vector<std::vector<float>>> single;
  for (const auto& d : docs) single.push_back(m->encode(d));

  const auto packed = m->encode_batch_packed(docs, 64);
  ASSERT_EQ(packed.size(), docs.size());
  float worst = 0.0f;
  for (std::size_t i = 0; i < docs.size(); ++i) {
    ASSERT_EQ(packed[i].size(), single[i].size())
        << "doc " << i << " token count differs (packed=" << packed[i].size()
        << " single=" << single[i].size() << ")";
    worst = std::max(worst, max_abs_diff(single[i], packed[i]));
  }
  std::cout << "  packed-vs-single max abs diff: " << worst << "\n";
  EXPECT_LT(worst, 1e-2f);  // FP noise from different GEMM blocking only

  // Packed must also agree with the padded batch path.
  const auto batched = m->encode_batch(docs);
  float worst_pb = 0.0f;
  for (std::size_t i = 0; i < docs.size(); ++i) {
    ASSERT_EQ(packed[i].size(), batched[i].size());
    worst_pb = std::max(worst_pb, max_abs_diff(packed[i], batched[i]));
  }
  std::cout << "  packed-vs-padded-batch max abs diff: " << worst_pb << "\n";
  EXPECT_LT(worst_pb, 1e-2f);
}

TEST(ColBert, BatchedTokenCounts) {
  std::unique_ptr<vdb::ColBert> m{load_model()};
  if (!m) GTEST_SKIP() << "colbert model/vocab not set";
  // Content tokens only (no [CLS]/[SEP]/[PAD]); longer text -> more tokens.
  const auto short_v = m->encode("bread");
  const auto long_v = m->encode("a deep learning algorithm trains on large datasets");
  EXPECT_GT(long_v.size(), short_v.size());
  for (const auto& v : long_v) EXPECT_EQ(v.size(), static_cast<std::size_t>(m->config().projection_dim));
}