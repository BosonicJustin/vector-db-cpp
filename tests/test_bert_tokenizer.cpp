#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "vdb/bert_tokenizer.h"

namespace {

void write_vocab(const std::string& path, const std::vector<std::string>& vocab) {
  std::ofstream f(path);
  for (const auto& t : vocab) f << t << "\n";
}

TEST(BertTokenizer, SyntheticWordPiece) {
  const std::string path = "/tmp/vdb_test_vocab.txt";
  // ids: [PAD]=0 [UNK]=1 [CLS]=2 [SEP]=3 hello=4 world=5 run=6 ##ning=7 playing=8 the=9
  write_vocab(path, {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "hello", "world",
                     "run", "##ning", "playing", "the"});
  const vdb::BertTokenizer tok(path);

  // basic_tokenize: lowercase + split whitespace + punctuation separate.
  auto basic = tok.basic_tokenize("The, running world!");
  ASSERT_EQ(basic.size(), 5u);  // the , running world !
  EXPECT_EQ(basic[0], "the");
  EXPECT_EQ(basic[1], ",");
  EXPECT_EQ(basic[2], "running");
  EXPECT_EQ(basic[3], "world");
  EXPECT_EQ(basic[4], "!");

  // WordPiece: "running" -> ["run", "##ning"]; "playing" is a whole vocab word.
  EXPECT_EQ(tok.word_piece("running"), (std::vector<std::string>{"run", "##ning"}));
  EXPECT_EQ(tok.word_piece("playing"), (std::vector<std::string>{"playing"}));
  EXPECT_EQ(tok.word_piece("xyz"), (std::vector<std::string>{"[UNK]"}));

  // Full encode with special tokens.
  auto t = tok.encode("the running world", /*add_special=*/true, /*max_length=*/512);
  // [CLS] the run ##ning world [SEP]
  const std::vector<std::string> expect_tok = {"[CLS]", "the", "run", "##ning", "world", "[SEP]"};
  ASSERT_EQ(t.tokens, expect_tok);
  const std::vector<int> expect_ids = {2, 9, 6, 7, 5, 3};
  ASSERT_EQ(t.input_ids.size(), expect_ids.size());
  for (size_t i = 0; i < expect_ids.size(); ++i) EXPECT_EQ(t.input_ids[i], expect_ids[i]);
  EXPECT_EQ(t.attention_mask.size(), 6u);
  EXPECT_EQ(t.token_type_ids, (std::vector<int>(6, 0)));

  // Truncation keeps [CLS]...[SEP] within max_length.
  auto trunc = tok.encode("the running world", true, 4);
  EXPECT_EQ(trunc.tokens.size(), 4u);
  EXPECT_EQ(trunc.tokens.front(), "[CLS]");
  EXPECT_EQ(trunc.tokens.back(), "[SEP]");

  std::remove(path.c_str());
}

// Integration against the real colbertv2.0 vocab, if available.
TEST(BertTokenizer, RealVocab) {
  const char* env = std::getenv("VDB_COLBERT_VOCAB");
  const std::string path = env ? env : "";
  if (path.empty()) {
    GTEST_SKIP() << "VDB_COLBERT_VOCAB not set";
  }
  std::ifstream f(path);
  if (!f.good()) GTEST_SKIP() << "vocab not found";
  f.close();

  const vdb::BertTokenizer tok(path);
  auto t = tok.encode("the ocean current", true, 512);
  EXPECT_EQ(t.tokens.front(), "[CLS]");
  EXPECT_EQ(t.tokens.back(), "[SEP]");
  EXPECT_GT(t.input_ids.size(), 3u);
  // No [UNK] for ordinary English words.
  for (auto id : t.input_ids) EXPECT_NE(id, tok.unk_id());
}

}  // namespace