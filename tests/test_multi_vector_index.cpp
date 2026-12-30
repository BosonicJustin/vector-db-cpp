#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "vdb/multi_vector_index.h"

namespace {

using vdb::MultiVectorIndex;

// Independent naive MaxSim reference (not using the index's code path).
float ref_maxsim(const std::vector<std::vector<float>>& q,
                 const std::vector<std::vector<float>>& d) {
  if (q.empty() || d.empty()) return -1e30f;
  float s = 0.0f;
  for (const auto& qv : q) {
    float best = -1e30f;
    for (const auto& dv : d) {
      float dot = 0.0f;
      for (std::size_t i = 0; i < qv.size(); ++i) dot += qv[i] * dv[i];
      best = std::max(best, dot);
    }
    s += best;
  }
  return s;
}

TEST(MultiVectorIndex, ScoresMatchNaiveReference) {
  const std::size_t dim = 4, ndocs = 40;
  std::mt19937 rng(123);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  MultiVectorIndex idx(dim);
  std::vector<std::vector<std::vector<float>>> docs;
  for (std::size_t d = 0; d < ndocs; ++d) {
    const std::size_t ntok = 1 + (rng() % 6);
    std::vector<std::vector<float>> doc;
    for (std::size_t t = 0; t < ntok; ++t) {
      std::vector<float> v(dim);
      for (auto& x : v) x = nd(rng);
      doc.push_back(v);
    }
    docs.push_back(doc);
    idx.add_document(doc);
  }
  EXPECT_EQ(idx.num_docs(), ndocs);

  std::size_t nq = 1 + (rng() % 4);
  std::vector<std::vector<float>> query;
  for (std::size_t t = 0; t < nq; ++t) {
    std::vector<float> v(dim);
    for (auto& x : v) x = nd(rng);
    query.push_back(v);
  }

  // Retrieve all docs, then compare every score to the naive reference.
  auto hits = idx.search(query, ndocs);
  ASSERT_EQ(hits.size(), ndocs);
  std::vector<float> got(ndocs, 0.0f);
  for (const auto& h : hits) got[h.doc] = h.score;
  for (std::size_t d = 0; d < ndocs; ++d)
    EXPECT_NEAR(got[d], ref_maxsim(query, docs[d]), 1e-3f) << "doc " << d;

  // Top-3 ordering must match the reference ranking.
  std::vector<std::size_t> order(ndocs);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return ref_maxsim(query, docs[a]) > ref_maxsim(query, docs[b]);
  });
  auto top3 = idx.search(query, 3);
  ASSERT_EQ(top3.size(), 3u);
  for (std::size_t i = 0; i < 3; ++i) EXPECT_EQ(top3[i].doc, order[i]);
}

TEST(MultiVectorIndex, BasicSearchAndOrdering) {
  MultiVectorIndex idx(3);
  EXPECT_TRUE(idx.empty());
  EXPECT_TRUE(idx.search({{1, 0, 0}}, 5).empty());  // empty index

  idx.add_document({{1, 0, 0}, {0, 1, 0}});  // doc 0
  idx.add_document({{0, 0, 1}});             // doc 1
  EXPECT_EQ(idx.num_docs(), 2u);
  EXPECT_EQ(idx.num_token_vectors(), 3u);

  // query [1,0,0]: doc0 -> max(1,0)=1 ; doc1 -> max(0)=0
  auto h = idx.search({{1, 0, 0}}, 2);
  ASSERT_EQ(h.size(), 2u);
  EXPECT_EQ(h[0].doc, 0u);
  EXPECT_FLOAT_EQ(h[0].score, 1.0f);
  EXPECT_EQ(h[1].doc, 1u);
  EXPECT_FLOAT_EQ(h[1].score, 0.0f);
}

TEST(MultiVectorIndex, ParallelSearchMatchesSequential) {
  const std::size_t dim = 16, ndocs = 500;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  MultiVectorIndex idx(dim);
  for (std::size_t d = 0; d < ndocs; ++d) {
    const std::size_t ntok = 1 + (rng() % 8);
    std::vector<std::vector<float>> doc;
    for (std::size_t t = 0; t < ntok; ++t) {
      std::vector<float> v(dim);
      for (auto& x : v) x = nd(rng);
      doc.push_back(v);
    }
    idx.add_document(doc);
  }
  std::vector<std::vector<float>> query;
  for (std::size_t t = 0; t < 5; ++t) {
    std::vector<float> v(dim);
    for (auto& x : v) x = nd(rng);
    query.push_back(v);
  }

  const auto seq = idx.search(query, 25, 1);
  const auto par = idx.search(query, 25, 8);
  ASSERT_EQ(seq.size(), par.size());
  for (std::size_t i = 0; i < seq.size(); ++i) {
    EXPECT_EQ(par[i].doc, seq[i].doc) << "rank " << i;
    EXPECT_FLOAT_EQ(par[i].score, seq[i].score) << "rank " << i;
  }
  // Default-threads overload must agree too.
  const auto def = idx.search(query, 25);
  ASSERT_EQ(def.size(), seq.size());
  for (std::size_t i = 0; i < seq.size(); ++i) {
    EXPECT_EQ(def[i].doc, seq[i].doc);
    EXPECT_FLOAT_EQ(def[i].score, seq[i].score);
  }
}

TEST(MultiVectorIndex, WrongDimThrows) {
  MultiVectorIndex idx(3);
  EXPECT_THROW(idx.add_document({{1, 0}}), std::runtime_error);
}

TEST(MultiVectorIndex, GetDocument) {
  MultiVectorIndex idx(2);
  idx.add_document({{1, 2}, {3, 4}});
  const float* d = nullptr;
  std::size_t c = 0;
  idx.get_document(0, &d, &c);
  EXPECT_EQ(c, 2u);
  ASSERT_NE(d, nullptr);
  EXPECT_FLOAT_EQ(d[0], 1.0f);
  EXPECT_FLOAT_EQ(d[1], 2.0f);
  EXPECT_FLOAT_EQ(d[2], 3.0f);
  EXPECT_FLOAT_EQ(d[3], 4.0f);
}

TEST(MultiVectorIndex, AddDocumentFlat) {
  MultiVectorIndex idx(2);
  const float flat[] = {1, 0, 0, 1};  // two vectors: [1,0], [0,1]
  idx.add_document_flat(flat, 2);
  EXPECT_EQ(idx.num_docs(), 1u);
  EXPECT_EQ(idx.num_token_vectors(), 2u);
  auto h = idx.search({{1, 0}}, 1);
  ASSERT_EQ(h.size(), 1u);
  EXPECT_FLOAT_EQ(h[0].score, 1.0f);
}

}  // namespace