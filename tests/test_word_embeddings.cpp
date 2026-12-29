#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "vdb/word_embeddings.h"

namespace {

using vdb::WordEmbeddings;

// A tiny synthetic GloVe-style model (3 dims):
//   cat is closest to cats; dog and bird are orthogonal to cat.
const char* kGloveModel =
    "cat 1 0 0\n"
    "cats 0.9 0.1 0\n"
    "dog 0 1 0\n"
    "bird 0 0 1\n";

WordEmbeddings load(const std::string& text) {
  std::istringstream in(text);
  return WordEmbeddings::load_from_stream(in);
}

float cos_of(const std::vector<float>& a, const std::vector<float>& b) {
  return WordEmbeddings::cosine_similarity(a, b);
}

TEST(WordEmbeddings, ParsesGloveFormat) {
  const auto m = load(kGloveModel);
  EXPECT_EQ(m.dimension(), 3u);
  EXPECT_EQ(m.size(), 4u);
  EXPECT_FALSE(m.empty());
  EXPECT_TRUE(m.has_word("cat"));
  EXPECT_TRUE(m.has_word("CAT"));  // case-insensitive lookup
  EXPECT_FALSE(m.has_word("elephant"));
}

TEST(WordEmbeddings, SkipsWord2VecHeader) {
  const std::string with_header =
      "4 3\n"  // VOCAB DIM header line
      "cat 1 0 0\n"
      "cats 0.9 0.1 0\n"
      "dog 0 1 0\n"
      "bird 0 0 1\n";
  const auto m = load(with_header);
  EXPECT_EQ(m.size(), 4u);  // header must not be counted as a word
  EXPECT_EQ(m.dimension(), 3u);
  EXPECT_TRUE(m.has_word("cat"));
}

TEST(WordEmbeddings, EmbedWordAndOOV) {
  const auto m = load(kGloveModel);

  const auto cat = m.embed_word("cat");
  ASSERT_EQ(cat.size(), 3u);
  EXPECT_FLOAT_EQ(cat[0], 1.0f);
  EXPECT_FLOAT_EQ(cat[1], 0.0f);
  EXPECT_FLOAT_EQ(cat[2], 0.0f);

  // Uppercase lookup resolves to the same vector.
  EXPECT_EQ(m.embed_word("CAT"), cat);

  // Out-of-vocabulary -> empty vector.
  EXPECT_TRUE(m.embed_word("nonexistent").empty());

  // Raw pointer access.
  EXPECT_NE(m.get_word("dog"), nullptr);
  EXPECT_EQ(m.get_word("nonexistent"), nullptr);
}

TEST(WordEmbeddings, EmbedSentenceAveragesInVocabWords) {
  const auto m = load(kGloveModel);
  // "the cat and dog": 'the'/'and' are OOV; cat=[1,0,0], dog=[0,1,0] -> mean.
  const auto v = m.embed_sentence("the cat and dog");
  ASSERT_EQ(v.size(), 3u);
  EXPECT_FLOAT_EQ(v[0], 0.5f);
  EXPECT_FLOAT_EQ(v[1], 0.5f);
  EXPECT_FLOAT_EQ(v[2], 0.0f);
}

TEST(WordEmbeddings, EmbedSentenceAllOOVIsZero) {
  const auto m = load(kGloveModel);
  const auto v = m.embed_sentence("zzz qqq");
  ASSERT_EQ(v.size(), 3u);
  for (float x : v) EXPECT_FLOAT_EQ(x, 0.0f);
}

TEST(WordEmbeddings, Tokenize) {
  const auto toks = WordEmbeddings::tokenize("Hello, World! 42 apples.");
  ASSERT_EQ(toks.size(), 4u);
  EXPECT_EQ(toks[0], "hello");
  EXPECT_EQ(toks[1], "world");
  EXPECT_EQ(toks[2], "42");
  EXPECT_EQ(toks[3], "apples");
}

TEST(WordEmbeddings, CosineSimilarityBasics) {
  const std::vector<float> x{1, 0, 0};
  const std::vector<float> same{1, 0, 0};
  const std::vector<float> orth{0, 1, 0};
  const std::vector<float> opp{-1, 0, 0};
  const std::vector<float> zero{0, 0, 0};
  const std::vector<float> other_dim{1, 0};

  EXPECT_NEAR(cos_of(x, same), 1.0f, 1e-6f);
  EXPECT_NEAR(cos_of(x, orth), 0.0f, 1e-6f);
  EXPECT_NEAR(cos_of(x, opp), -1.0f, 1e-6f);
  EXPECT_FLOAT_EQ(cos_of(x, zero), 0.0f);      // zero vector -> 0
  EXPECT_FLOAT_EQ(cos_of(x, other_dim), 0.0f); // size mismatch -> 0
}

TEST(WordEmbeddings, NearestNeighbors) {
  const auto m = load(kGloveModel);

  const auto nn1 = m.nearest_neighbors("cat", 1);
  ASSERT_EQ(nn1.size(), 1u);
  EXPECT_EQ(nn1[0].first, "cats");  // closest to cat
  EXPECT_GT(nn1[0].second, 0.9f);

  // Never returns the query word itself.
  const auto nn3 = m.nearest_neighbors("cat", 3);
  for (const auto& [w, s] : nn3) {
    EXPECT_NE(w, "cat");
  }

  // Edge cases.
  EXPECT_TRUE(m.nearest_neighbors("nonexistent", 3).empty());  // OOV
  EXPECT_TRUE(m.nearest_neighbors("cat", 0).empty());          // k == 0
}

TEST(WordEmbeddings, NearestNeighborsResultsAreSortedDescending) {
  const auto m = load(kGloveModel);
  const auto nn = m.nearest_neighbors("cat", 3);
  ASSERT_EQ(nn.size(), 3u);
  for (std::size_t i = 1; i < nn.size(); ++i) {
    EXPECT_GE(nn[i - 1].second, nn[i].second);
  }
}

TEST(WordEmbeddings, MaxWordsLimit) {
  std::istringstream in(kGloveModel);
  vdb::WordEmbeddingsConfig cfg;
  cfg.max_words = 2;
  const auto m = WordEmbeddings::load_from_stream(in, cfg);
  EXPECT_EQ(m.size(), 2u);  // only cat + cats loaded
  EXPECT_TRUE(m.has_word("cat"));
  EXPECT_TRUE(m.has_word("cats"));
  EXPECT_FALSE(m.has_word("dog"));
}

TEST(WordEmbeddings, SkipsMalformedLines) {
  const std::string text =
      "cat 1 0 0\n"
      "bad_line_no_vector\n"  // no floats -> skipped
      "dog 1 2\n"             // wrong dimensionality (2 != 3) -> skipped
      "bird 0 0 1\n";
  const auto m = load(text);
  EXPECT_EQ(m.size(), 2u);  // only cat + bird
  EXPECT_TRUE(m.has_word("cat"));
  EXPECT_TRUE(m.has_word("bird"));
  EXPECT_FALSE(m.has_word("dog"));
}

TEST(WordEmbeddings, EmptyInputThrows) {
  std::istringstream in("");
  EXPECT_THROW(WordEmbeddings::load_from_stream(in), std::runtime_error);
}

TEST(WordEmbeddings, MissingFileThrows) {
  EXPECT_THROW(
      WordEmbeddings::load_from_file("/definitely/does/not/exist_xyz.txt"),
      std::runtime_error);
}

TEST(WordEmbeddings, LoadFromFileRoundTrip) {
  const auto path =
      std::filesystem::temp_directory_path() / "vdb_test_word_embeddings.txt";
  {
    std::ofstream out(path);
    ASSERT_TRUE(out.is_open());
    out << kGloveModel;
  }
  const auto m = WordEmbeddings::load_from_file(path.string());
  EXPECT_EQ(m.size(), 4u);
  EXPECT_EQ(m.dimension(), 3u);
  EXPECT_TRUE(m.has_word("cat"));
  std::filesystem::remove(path);
}

}  // namespace