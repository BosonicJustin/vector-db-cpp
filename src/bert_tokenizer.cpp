#include "vdb/bert_tokenizer.h"

#include <cctype>
#include <fstream>
#include <stdexcept>

namespace vdb {

BertTokenizer::BertTokenizer(const std::string& vocab_path) {
  std::ifstream f(vocab_path);
  if (!f) throw std::runtime_error("BertTokenizer: cannot open vocab " + vocab_path);
  std::string token;
  std::int32_t id = 0;
  while (std::getline(f, token)) {
    if (!token.empty() && token.back() == '\r') token.pop_back();
    vocab_[token] = id++;  // line index == token id (BERT convention)
  }
  auto getid = [this](const std::string& t, std::int32_t def) {
    auto it = vocab_.find(t);
    return it != vocab_.end() ? it->second : def;
  };
  pad_id_ = getid("[PAD]", 0);
  unk_id_ = getid("[UNK]", 101);
  cls_id_ = getid("[CLS]", 101);
  sep_id_ = getid("[SEP]", 102);
}

std::vector<std::string> BertTokenizer::basic_tokenize(const std::string& text) const {
  std::vector<std::string> tokens;
  std::string cur;
  for (char ch : text) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (std::isspace(c)) {
      if (!cur.empty()) {
        tokens.push_back(cur);
        cur.clear();
      }
    } else if (std::ispunct(c)) {
      if (!cur.empty()) {
        tokens.push_back(cur);
        cur.clear();
      }
      tokens.push_back(std::string(1, static_cast<char>(c)));
    } else {
      cur += static_cast<char>(std::tolower(c));
    }
  }
  if (!cur.empty()) tokens.push_back(cur);
  return tokens;
}

std::vector<std::string> BertTokenizer::word_piece(const std::string& token) const {
  std::vector<std::string> out;
  const std::size_t n = token.size();
  std::size_t start = 0;
  while (start < n) {
    bool found = false;
    std::size_t matched_end = start;
    // Longest-first greedy match; "##" prefix for continuations.
    for (std::size_t end = n; end > start; --end) {
      const std::string frag =
          (start == 0) ? token.substr(start, end - start)
                       : ("##" + token.substr(start, end - start));
      if (vocab_.find(frag) != vocab_.end()) {
        out.push_back(frag);
        matched_end = end;
        found = true;
        break;
      }
    }
    if (!found) return {unk_};  // whole token unrepresentable
    start = matched_end;
  }
  return out;
}

Tokenized BertTokenizer::encode(const std::string& text, bool add_special_tokens,
                                std::size_t max_length) const {
  std::vector<std::string> pieces;
  if (add_special_tokens) pieces.push_back(cls_);
  for (const auto& tok : basic_tokenize(text)) {
    const auto wp = word_piece(tok);
    for (const auto& p : wp) pieces.push_back(p);
  }
  if (add_special_tokens) pieces.push_back(sep_);

  // Truncate to max_length, preserving [CLS] ... [SEP].
  if (max_length > 0 && pieces.size() > max_length) {
    if (add_special_tokens) {
      std::vector<std::string> trunc;
      trunc.reserve(max_length);
      trunc.push_back(pieces.front());  // [CLS]
      for (std::size_t i = 1; i + 1 < pieces.size() && trunc.size() + 1 < max_length; ++i)
        trunc.push_back(pieces[i]);
      trunc.push_back(pieces.back());  // [SEP]
      pieces.swap(trunc);
    } else {
      pieces.resize(max_length);
    }
  }

  Tokenized t;
  t.tokens = pieces;
  t.input_ids.reserve(pieces.size());
  for (const auto& p : pieces) {
    auto it = vocab_.find(p);
    t.input_ids.push_back(it != vocab_.end() ? it->second : unk_id_);
  }
  t.attention_mask.assign(pieces.size(), 1);
  t.token_type_ids.assign(pieces.size(), 0);
  return t;
}

}  // namespace vdb