#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

#include "vdb/distance.h"
#include "vdb/tfidf_embedder.h"

namespace {

using vdb::TfIdfEmbedder;
using vdb::TfIdfOptions;

float cosine_between(const std::vector<float>& a, const std::vector<float>& b) {
  return vdb::distance::cosine_similarity(a.data(), b.data(), a.size());
}

TEST(TfIdf, CleanLowercasesAndStrips) {
  EXPECT_EQ(TfIdfEmbedder::clean("Hello, World!"), "helloworld");
  EXPECT_EQ(TfIdfEmbedder::clean("  MiXeD_CaSe 123 "), "mixedcase123");
  EXPECT_EQ(TfIdfEmbedder::clean("!!!"), "");
  EXPECT_EQ(TfIdfEmbedder::clean(""), "");
}

TEST(TfIdf, DimensionAndSize) {
  TfIdfOptions opts;
  opts.dim = 64;
  TfIdfEmbedder embedder(opts);
  EXPECT_EQ(embedder.dimension(), 64u);
  EXPECT_TRUE(embedder.empty());
  EXPECT_TRUE(embedder.add_document("hello"));
  EXPECT_EQ(embedder.size(), 1u);
  EXPECT_FALSE(embedder.empty());

  auto vectors = embedder.embed_all();
  ASSERT_EQ(vectors.size(), 1u);
  EXPECT_EQ(vectors[0].size(), 64u);
}

TEST(TfIdf, DuplicateDocumentsRejected) {
  TfIdfEmbedder embedder;
  EXPECT_TRUE(embedder.add_document("run"));
  EXPECT_FALSE(embedder.add_document("run"));    // exact duplicate
  EXPECT_FALSE(embedder.add_document("RUN"));    // case-insensitive duplicate
  EXPECT_FALSE(embedder.add_document(" run "));  // whitespace-insensitive
  EXPECT_EQ(embedder.size(), 1u);
}

TEST(TfIdf, EmptyAfterCleaningRejected) {
  TfIdfEmbedder embedder;
  EXPECT_FALSE(embedder.add_document("!!!"));
  EXPECT_FALSE(embedder.add_document(""));
  EXPECT_TRUE(embedder.empty());
}

TEST(TfIdf, VectorsAreL2Normalized) {
  TfIdfEmbedder embedder;
  embedder.add_document("normalization");
  embedder.add_document("test");
  embedder.add_document("a");  // too short for n-grams -> zero vector

  for (const auto& vec : embedder.embed_all()) {
    double norm = 0.0;
    for (float v : vec) norm += static_cast<double>(v) * v;
    norm = std::sqrt(norm);
    // Either a unit vector or an all-zero vector (too-short word).
    EXPECT_TRUE(std::abs(norm - 1.0) < 1e-4 || norm == 0.0);
  }
}

TEST(TfIdf, SimilarWordsAreCloserThanDissimilar) {
  TfIdfEmbedder embedder;
  embedder.add_document("running");
  embedder.add_document("runner");
  embedder.add_document("playground");

  const auto v = embedder.embed_all();
  ASSERT_EQ(v.size(), 3u);

  const float sim_similar = cosine_between(v[0], v[1]);    // running vs runner
  const float sim_dissimilar = cosine_between(v[0], v[2]);  // running vs playground

  EXPECT_GE(sim_similar, 0.0f);
  EXPECT_LE(sim_similar, 1.0f);
  // Shared substrings ("run", "nn", ...) must outweigh unrelated letters.
  EXPECT_GT(sim_similar, sim_dissimilar);
  EXPECT_GT(sim_similar, 0.1f);
}

TEST(TfIdf, QueryIsNotAddedToCorpus) {
  TfIdfEmbedder embedder;
  embedder.add_document("cat");
  embedder.add_document("car");
  const std::size_t before = embedder.size();

  const auto query = embedder.embed_query("cart");
  EXPECT_EQ(query.size(), embedder.dimension());
  EXPECT_EQ(embedder.size(), before);  // query must not mutate the corpus
}

TEST(TfIdf, TopTermsReturnsWeightedNgrams) {
  TfIdfEmbedder embedder;
  embedder.add_document("hello");
  const auto terms = embedder.top_terms(0, 3);
  EXPECT_FALSE(terms.empty());
  EXPECT_LE(terms.size(), 3u);
  // All returned terms should be substrings of the cleaned word.
  for (const auto& t : terms) {
    EXPECT_NE(embedder.document(0).find(t), std::string::npos);
  }
}

TEST(TfIdf, OutOfRangeTopTermsIsEmpty) {
  TfIdfEmbedder embedder;
  embedder.add_document("word");
  EXPECT_TRUE(embedder.top_terms(999, 3).empty());
}

TEST(TfIdf, InvalidOptionsThrow) {
  TfIdfOptions zero_dim;
  zero_dim.dim = 0;
  EXPECT_THROW(TfIdfEmbedder{zero_dim}, std::invalid_argument);

  TfIdfOptions bad_range;
  bad_range.min_ngram = 5;
  bad_range.max_ngram = 3;
  EXPECT_THROW(TfIdfEmbedder{bad_range}, std::invalid_argument);
}

// Adding documents changes IDF, so previously-embedded vectors must be
// recomputed (embed_all reflects the whole current corpus).
TEST(TfIdf, EmbedAllReflectsCorpusGrowth) {
  TfIdfEmbedder embedder;
  embedder.add_document("common");
  const auto first = embedder.embed_all();

  embedder.add_document("common");  // duplicate, ignored
  embedder.add_document("other");
  const auto second = embedder.embed_all();

  ASSERT_EQ(first.size(), 1u);
  ASSERT_EQ(second.size(), 2u);
  // The vectors are recomputed; with a larger corpus the weights shift, but
  // the first document's dimensionality is unchanged.
  EXPECT_EQ(second[0].size(), first[0].size());
}

}  // namespace