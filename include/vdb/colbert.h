#pragma once

// A from-scratch C++ inference engine for ColBERT (colbert-ir/colbertv2.0).
//
// ColBERT is a bi-encoder that emits a *multi-vector* representation: instead
// of one pooled vector per passage, every content token gets a low-dimensional
// (128-d) vector. Relevance uses "late interaction" (MaxSim):
//     score(Q, D) = sum_i max_j  q_i . d_j
//
// This engine implements the BERT-base encoder + the ColBERT linear projection
// (768 -> 128) directly, loading weights from a safetensors file. Matrix
// multiplies go through macOS Accelerate/vecLib BLAS when available (a system
// framework, not a third-party dependency); a portable scalar fallback is
// compiled in otherwise.
//
// The engine is throughput-tuned end to end (experiment log:
// docs/colbert-indexing.md): real batched forward (encode_batch), sequence
// packing with block-diagonal attention (encode_batch_packed), reentrant
// thread-safe encode paths (read-only weights + thread-local scratch), and
// Accelerate/vecLib GEMMs with a portable scalar fallback.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vdb/bert_tokenizer.h"
#include "vdb/safetensors.h"

namespace vdb {

struct ColBertConfig {
  int hidden_size = 768;
  int num_layers = 12;
  int num_heads = 12;
  int intermediate_size = 3072;
  int vocab_size = 30522;
  int max_position_embeddings = 512;
  int projection_dim = 128;
  float layer_norm_eps = 1e-12f;
  int max_seq_length = 180;  // ColBERT typically caps passage length
};

class ColBert {
 public:
  // Loads BERT + projection weights from safetensors and the tokenizer from
  // vocab.txt. Throws std::runtime_error on any problem.
  ColBert(const std::string& safetensors_path, const std::string& vocab_path);

  const ColBertConfig& config() const { return cfg_; }
  const BertTokenizer& tokenizer() const { return tokenizer_; }

  // Encode text into ColBERT multi-vectors: one 128-dim vector per content
  // token (special tokens [CLS]/[SEP]/[PAD] are excluded). Vectors are the
  // raw linear projections (ColBERT scores with dot products, not cosine).
  std::vector<std::vector<float>> encode(const std::string& text) const;

  // Batched forward: pads to the batch max with a padding mask. Thread-safe
  // (read-only weights + thread-local scratch); the ingest pipeline drives it
  // from a thread pool. For maximum throughput prefer encode_batch_packed.
  std::vector<std::vector<std::vector<float>>> encode_batch(
      const std::vector<std::string>& texts) const;

  // Packed batch encode — the "sequence packing" trick. Multiple documents
  // are concatenated into full-length sequences of `pack_len` tokens, with
  // block-diagonal attention (each document attends only to its own tokens,
  // via block-local position ids and per-block attention GEMMs) so the
  // result is identical to encoding each document alone. This removes the
  // padding rows the padded batch path computes and discards.
  //
  // Blocks longer than `pack_len` fall back to the padded path for the whole
  // batch (packing needs uniform sequence length for the big GEMMs).
  std::vector<std::vector<std::vector<float>>> encode_batch_packed(
      const std::vector<std::string>& texts, int pack_len) const;

  // Same, but from an already-tokenized input (used internally + for tests).
  // Also reports which token positions were kept (content tokens), so callers
  // can align vectors to tokens if needed.
  std::vector<std::vector<float>> encode_tokens(const Tokenized& t,
                                                std::vector<int>* kept_positions) const;

 private:
  // One BERT layer's weights (pointers into the safetensors buffer).
  struct LayerWeights {
    const float *q_w, *q_b, *k_w, *k_b, *v_w, *v_b;   // self-attention [H,*]
    const float *o_w, *o_b;                            // attention output
    const float *attn_ln_w, *attn_ln_b;                // attention LayerNorm
    const float *inter_w, *inter_b;                    // FFN intermediate [I,H]
    const float *out_w, *out_b;                        // FFN output [H,I]
    const float *out_ln_w, *out_ln_b;                  // FFN LayerNorm
  };

  const float* require_f32(const std::string& name) const;

  ColBertConfig cfg_;
  BertTokenizer tokenizer_;
  std::unique_ptr<Safetensors> st_;  // owns the weight buffer

  const float *word_emb_, *pos_emb_, *type_emb_, *emb_ln_w_, *emb_ln_b_;
  const float* proj_w_;  // linear.weight [projection_dim, hidden]
  std::vector<LayerWeights> layers_;

  // NOTE: per-call scratch buffers are thread_local inside encode_tokens(), so
  // encode() is reentrant / thread-safe (weights are shared read-only). This
  // lets many threads encode concurrently without copying the 418 MB weights.
};

}  // namespace vdb