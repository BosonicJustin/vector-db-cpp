#pragma once

// BERT WordPiece tokenizer (the tokenizer ColBERT uses), implemented from
// scratch on top of a vocab.txt file. No external tokenization dependency.
//
// Pipeline (matches BERT's `basic_tokenizer` + WordPiece):
//   1. lowercase, split on whitespace, emit punctuation as separate tokens
//   2. WordPiece: greedily longest-match each token against the vocab, using
//      "##" continuation prefixes; unmatched tokens become [UNK]
//   3. wrap with [CLS] ... [SEP] and truncate to max_length

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vdb {

struct Tokenized {
  std::vector<std::int32_t> input_ids;
  std::vector<std::string> tokens;  // piece strings (debug / masking)
  std::vector<std::int32_t> attention_mask;  // 1 for real tokens
  std::vector<std::int32_t> token_type_ids;  // 0 for a single sequence
};

class BertTokenizer {
 public:
  // Loads vocab.txt (one token per line, line index == id). Throws on failure.
  explicit BertTokenizer(const std::string& vocab_path);

  // Encode `text`. add_special_tokens wraps with [CLS]/[SEP]; results are
  // truncated to max_length (<=0 means no truncation).
  Tokenized encode(const std::string& text, bool add_special_tokens = true,
                   std::size_t max_length = 512) const;

  // Number of leading tokens that are special ([CLS]/[SEP]/[PAD]) — useful for
  // stripping them from ColBERT's per-token output.
  std::int32_t unk_id() const { return unk_id_; }
  std::int32_t cls_id() const { return cls_id_; }
  std::int32_t sep_id() const { return sep_id_; }
  std::int32_t pad_id() const { return pad_id_; }

  // Exposed for testing.
  std::vector<std::string> basic_tokenize(const std::string& text) const;
  std::vector<std::string> word_piece(const std::string& token) const;

 private:
  std::unordered_map<std::string, std::int32_t> vocab_;
  std::int32_t unk_id_ = 101, cls_id_ = 101, sep_id_ = 102, pad_id_ = 0;
  std::string unk_ = "[UNK]", cls_ = "[CLS]", sep_ = "[SEP]", pad_ = "[PAD]";
};

}  // namespace vdb