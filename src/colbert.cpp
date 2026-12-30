#include "vdb/colbert.h"

#include <cmath>
#include <stdexcept>
#include <string>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#define VDB_HAVE_ACCELERATE 1
// Apple deprecated the ILP4 cblas interface in favor of ILP64; we intentionally
// use the stable one, so silence that specific warning.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif

namespace vdb {

namespace {

// --- BLAS helpers (row-major) ---------------------------------------------
// C[M,N] = A[M,K] @ B[N,K]^T   (B transposed; PyTorch Linear weight layout)
void sgemm_nt(const float* A, int lda, const float* B, int ldb, float* C, int ldc,
              int M, int N, int K) {
#if defined(VDB_HAVE_ACCELERATE)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, A, lda, B,
              ldb, 0.0f, C, ldc);
#else
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j) {
      double s = 0;
      for (int p = 0; p < K; ++p) s += static_cast<double>(A[i * lda + p]) * B[j * ldb + p];
      C[i * ldc + j] = static_cast<float>(s);
    }
#endif
}

// C[M,N] = A[M,K] @ B[K,N]
void sgemm_nn(const float* A, int lda, const float* B, int ldb, float* C, int ldc,
              int M, int N, int K) {
#if defined(VDB_HAVE_ACCELERATE)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0f, A, lda, B,
              ldb, 0.0f, C, ldc);
#else
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j) {
      double s = 0;
      for (int p = 0; p < K; ++p) s += static_cast<double>(A[i * lda + p]) * B[p * ldb + j];
      C[i * ldc + j] = static_cast<float>(s);
    }
#endif
}

// Y[m,n] = X[m,k] @ W[n,k]^T + bias[n]
void linear(const float* X, const float* W, const float* bias, int m, int k, int n,
            float* Y) {
  sgemm_nt(X, k, W, k, Y, n, m, n, k);
  if (bias) {
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) Y[i * n + j] += bias[j];
  }
}

void layernorm(float* x, const float* w, const float* b, int n, float eps) {
  double mean = 0.0;
  for (int i = 0; i < n; ++i) mean += x[i];
  mean /= n;
  double var = 0.0;
  for (int i = 0; i < n; ++i) {
    const double d = x[i] - mean;
    var += d * d;
  }
  var /= n;
  const float inv = 1.0f / static_cast<float>(std::sqrt(var + eps));
  for (int i = 0; i < n; ++i) x[i] = static_cast<float>((x[i] - mean) * inv) * w[i] + b[i];
}

// GELU (erf form, matching HF BERT's "gelu").
float gelu(float x) {
  const float k = 0.70710678118654752f;  // 1/sqrt(2)
  return 0.5f * x * (1.0f + std::erff(x * k));
}

void softmax(float* x, int n) {
  float m = x[0];
  for (int i = 1; i < n; ++i) m = std::max(m, x[i]);
  double s = 0.0;
  for (int i = 0; i < n; ++i) {
    x[i] = std::exp(x[i] - m);
    s += x[i];
  }
  const float inv = 1.0f / static_cast<float>(s);
  for (int i = 0; i < n; ++i) x[i] *= inv;
}

}  // namespace

const float* ColBert::require_f32(const std::string& name) const {
  if (!st_->has(name)) throw std::runtime_error("ColBert: missing weight '" + name + "'");
  return st_->f32(name);
}

ColBert::ColBert(const std::string& safetensors_path, const std::string& vocab_path)
    : tokenizer_(vocab_path) {
  st_ = std::make_unique<Safetensors>(safetensors_path);

  // Infer architecture from weight shapes (BERT-base defaults otherwise).
  const auto& we = st_->get("bert.embeddings.word_embeddings.weight");
  cfg_.vocab_size = static_cast<int>(we.shape[0]);
  cfg_.hidden_size = static_cast<int>(we.shape[1]);
  cfg_.max_position_embeddings =
      static_cast<int>(st_->get("bert.embeddings.position_embeddings.weight").shape[0]);
  cfg_.projection_dim = static_cast<int>(st_->get("linear.weight").shape[0]);

  word_emb_ = require_f32("bert.embeddings.word_embeddings.weight");
  pos_emb_ = require_f32("bert.embeddings.position_embeddings.weight");
  type_emb_ = require_f32("bert.embeddings.token_type_embeddings.weight");
  emb_ln_w_ = require_f32("bert.embeddings.LayerNorm.weight");
  emb_ln_b_ = require_f32("bert.embeddings.LayerNorm.bias");
  proj_w_ = require_f32("linear.weight");

  // Count encoder layers.
  int L = 0;
  while (st_->has("bert.encoder.layer." + std::to_string(L) +
                  ".attention.self.query.weight"))
    ++L;
  if (L == 0) throw std::runtime_error("ColBert: no encoder layers found");
  cfg_.num_layers = L;
  cfg_.intermediate_size =
      static_cast<int>(st_->get("bert.encoder.layer.0.intermediate.dense.weight").shape[0]);
  // num_heads is not encoded in the weights; BERT-base/ColBERTv2 use 12.
  cfg_.num_heads = 12;

  layers_.reserve(L);
  for (int l = 0; l < L; ++l) {
    const std::string p = "bert.encoder.layer." + std::to_string(l) + ".";
    LayerWeights W;
    W.q_w = require_f32(p + "attention.self.query.weight");
    W.q_b = require_f32(p + "attention.self.query.bias");
    W.k_w = require_f32(p + "attention.self.key.weight");
    W.k_b = require_f32(p + "attention.self.key.bias");
    W.v_w = require_f32(p + "attention.self.value.weight");
    W.v_b = require_f32(p + "attention.self.value.bias");
    W.o_w = require_f32(p + "attention.output.dense.weight");
    W.o_b = require_f32(p + "attention.output.dense.bias");
    W.attn_ln_w = require_f32(p + "attention.output.LayerNorm.weight");
    W.attn_ln_b = require_f32(p + "attention.output.LayerNorm.bias");
    W.inter_w = require_f32(p + "intermediate.dense.weight");
    W.inter_b = require_f32(p + "intermediate.dense.bias");
    W.out_w = require_f32(p + "output.dense.weight");
    W.out_b = require_f32(p + "output.dense.bias");
    W.out_ln_w = require_f32(p + "output.LayerNorm.weight");
    W.out_ln_b = require_f32(p + "output.LayerNorm.bias");
    layers_.push_back(W);
  }
}

std::vector<std::vector<float>> ColBert::encode_tokens(const Tokenized& t,
                                                       std::vector<int>* kept_positions) const {
  const int H = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int L = cfg_.num_layers;
  const int heads = cfg_.num_heads;
  const int dh = H / heads;
  const int P = cfg_.projection_dim;
  const int seq = static_cast<int>(t.input_ids.size());

  std::vector<std::vector<float>> result;
  if (seq == 0 || seq > cfg_.max_position_embeddings) return result;

  // Per-thread scratch: weights are shared read-only and scratch is
  // thread-local, so encode() is reentrant and safe to call concurrently.
  thread_local std::vector<float> x_, qkv_, attn_out_, scores_, inter_, ffn_out_, proj_;

  // (Re)size scratch buffers.
  x_.resize(static_cast<std::size_t>(seq) * H);
  qkv_.resize(static_cast<std::size_t>(seq) * H * 3);
  attn_out_.resize(static_cast<std::size_t>(seq) * H);
  scores_.resize(static_cast<std::size_t>(seq) * seq);
  inter_.resize(static_cast<std::size_t>(seq) * I);
  ffn_out_.resize(static_cast<std::size_t>(seq) * H);
  proj_.resize(static_cast<std::size_t>(seq) * P);

  // --- Embeddings: x = word + position + type, then LayerNorm -------------
  for (int s = 0; s < seq; ++s) {
    const float* w = word_emb_ + static_cast<std::int64_t>(t.input_ids[s]) * H;
    const float* p = pos_emb_ + static_cast<std::int64_t>(s) * H;
    for (int j = 0; j < H; ++j) x_[static_cast<std::size_t>(s) * H + j] = w[j] + p[j] + type_emb_[j];
  }
  for (int s = 0; s < seq; ++s)
    layernorm(x_.data() + static_cast<std::size_t>(s) * H, emb_ln_w_, emb_ln_b_, H,
              cfg_.layer_norm_eps);

  const float scale = 1.0f / std::sqrt(static_cast<float>(dh));

  // --- Transformer layers --------------------------------------------------
  for (int l = 0; l < L; ++l) {
    const LayerWeights& W = layers_[static_cast<std::size_t>(l)];

    // Q, K, V projections (each [seq, H]) into qkv_ = [Q | K | V].
    float* Q = qkv_.data();
    float* K = qkv_.data() + static_cast<std::size_t>(seq) * H;
    float* V = K + static_cast<std::size_t>(seq) * H;
    linear(x_.data(), W.q_w, W.q_b, seq, H, H, Q);
    linear(x_.data(), W.k_w, W.k_b, seq, H, H, K);
    linear(x_.data(), W.v_w, W.v_b, seq, H, H, V);

    // Multi-head attention (single sequence: no padding mask needed).
    for (int h = 0; h < heads; ++h) {
      const int off = h * dh;
      const float* Qh = Q + off;  // [seq, dh], row stride H
      const float* Kh = K + off;
      const float* Vh = V + off;
      // scores = Qh @ Kh^T  -> [seq, seq]
      sgemm_nt(Qh, H, Kh, H, scores_.data(), seq, seq, seq, dh);
      for (int i = 0; i < seq; ++i) {
        float* row = scores_.data() + static_cast<std::size_t>(i) * seq;
        for (int j = 0; j < seq; ++j) row[j] *= scale;
        softmax(row, seq);
      }
      // attn_out[:, h*dh:(h+1)*dh] = scores @ Vh
      sgemm_nn(scores_.data(), seq, Vh, H,
               attn_out_.data() + off, H, seq, dh, seq);
    }

    // Output projection + residual + LayerNorm.
    linear(attn_out_.data(), W.o_w, W.o_b, seq, H, H, ffn_out_.data());
    for (int s = 0; s < seq; ++s) {
      float* xs = x_.data() + static_cast<std::size_t>(s) * H;
      const float* ao = ffn_out_.data() + static_cast<std::size_t>(s) * H;
      for (int j = 0; j < H; ++j) xs[j] += ao[j];
      layernorm(xs, W.attn_ln_w, W.attn_ln_b, H, cfg_.layer_norm_eps);
    }

    // FFN: inter = gelu(x @ Wi^T + bi); out = inter @ Wo2^T + bo2.
    linear(x_.data(), W.inter_w, W.inter_b, seq, H, I, inter_.data());
    for (std::size_t i = 0; i < inter_.size(); ++i) inter_[i] = gelu(inter_[i]);
    linear(inter_.data(), W.out_w, W.out_b, seq, I, H, ffn_out_.data());
    for (int s = 0; s < seq; ++s) {
      float* xs = x_.data() + static_cast<std::size_t>(s) * H;
      const float* fo = ffn_out_.data() + static_cast<std::size_t>(s) * H;
      for (int j = 0; j < H; ++j) xs[j] += fo[j];
      layernorm(xs, W.out_ln_w, W.out_ln_b, H, cfg_.layer_norm_eps);
    }
  }

  // --- ColBERT projection: x @ linear.weight^T  ([seq,H] -> [seq,P]) ------
  linear(x_.data(), proj_w_, nullptr, seq, H, P, proj_.data());

  // --- Emit content-token vectors (drop [CLS]/[SEP]/[PAD]) ----------------
  const auto cls = tokenizer_.cls_id(), sep = tokenizer_.sep_id(), pad = tokenizer_.pad_id();
  for (int s = 0; s < seq; ++s) {
    const std::int32_t id = t.input_ids[static_cast<std::size_t>(s)];
    if (id == cls || id == sep || id == pad) continue;
    if (kept_positions) kept_positions->push_back(s);
    result.emplace_back(proj_.data() + static_cast<std::size_t>(s) * P,
                        proj_.data() + static_cast<std::size_t>(s + 1) * P);
  }
  return result;
}

std::vector<std::vector<float>> ColBert::encode(const std::string& text) const {
  const Tokenized t = tokenizer_.encode(text, /*add_special_tokens=*/true,
                                        static_cast<std::size_t>(cfg_.max_seq_length));
  return encode_tokens(t, nullptr);
}

std::vector<std::vector<std::vector<float>>> ColBert::encode_batch(
    const std::vector<std::string>& texts) const {
  const int H = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int L = cfg_.num_layers;
  const int heads = cfg_.num_heads;
  const int dh = H / heads;
  const int P = cfg_.projection_dim;
  const std::size_t B = texts.size();
  std::vector<std::vector<std::vector<float>>> result(B);
  if (B == 0) return result;

  // Tokenize every text in the batch.
  std::vector<Tokenized> toks(B);
  std::size_t S = 0;
  for (std::size_t b = 0; b < B; ++b) {
    toks[b] = tokenizer_.encode(texts[b], true, static_cast<std::size_t>(cfg_.max_seq_length));
    S = std::max(S, toks[b].input_ids.size());
  }
  if (S == 0 || static_cast<int>(S) > cfg_.max_position_embeddings) {
    for (std::size_t b = 0; b < B; ++b) result[b] = encode_tokens(toks[b], nullptr);
    return result;
  }
  const int Si = static_cast<int>(S);
  const std::size_t N = static_cast<std::size_t>(B) * Si;  // padded row count

  // Per-thread scratch (thread-safe; weights shared read-only).
  thread_local std::vector<float> X, Q, K, V, attn, scores, inter, ffn, proj, maskf;
  X.resize(N * H);
  Q.resize(N * H);
  K.resize(N * H);
  V.resize(N * H);
  attn.resize(N * H);
  scores.resize(static_cast<std::size_t>(Si) * Si);
  inter.resize(N * I);
  ffn.resize(N * H);
  proj.resize(N * P);
  maskf.resize(N);

  // --- embeddings (padded) + attention mask ---
  const int pad = tokenizer_.pad_id();
  for (std::size_t b = 0; b < B; ++b) {
    const auto& ids = toks[b].input_ids;
    for (int s = 0; s < Si; ++s) {
      const std::size_t row = b * Si + s;
      const bool real = s < static_cast<int>(ids.size());
      const int id = real ? ids[static_cast<std::size_t>(s)] : pad;
      maskf[row] = real ? 1.0f : 0.0f;
      const float* w = word_emb_ + static_cast<std::int64_t>(id) * H;
      const float* p = pos_emb_ + static_cast<std::int64_t>(s) * H;
      float* x = X.data() + row * H;
      for (int j = 0; j < H; ++j) x[j] = w[j] + p[j] + type_emb_[j];
    }
  }
  for (std::size_t r = 0; r < N; ++r)
    layernorm(X.data() + r * H, emb_ln_w_, emb_ln_b_, H, cfg_.layer_norm_eps);

  const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
  const float neg_inf = -1.0e30f;

  // --- transformer layers (big GEMMs over all N padded rows) ---
  for (int l = 0; l < L; ++l) {
    const LayerWeights& W = layers_[static_cast<std::size_t>(l)];
    linear(X.data(), W.q_w, W.q_b, static_cast<int>(N), H, H, Q.data());
    linear(X.data(), W.k_w, W.k_b, static_cast<int>(N), H, H, K.data());
    linear(X.data(), W.v_w, W.v_b, static_cast<int>(N), H, H, V.data());

    // Per-(document, head) attention with padding masked out.
    for (std::size_t b = 0; b < B; ++b) {
      const float* Qb = Q.data() + (b * Si) * H;
      const float* Kb = K.data() + (b * Si) * H;
      const float* Vb = V.data() + (b * Si) * H;
      float* Ab = attn.data() + (b * Si) * H;
      const float* mask_b = maskf.data() + b * Si;
      for (int h = 0; h < heads; ++h) {
        const int off = h * dh;
        sgemm_nt(Qb + off, H, Kb + off, H, scores.data(), Si, Si, Si, dh);
        for (int i = 0; i < Si; ++i) {
          float* row = scores.data() + static_cast<std::size_t>(i) * Si;
          for (int j = 0; j < Si; ++j)
            row[j] = (mask_b[j] != 0.0f) ? row[j] * scale : neg_inf;
          softmax(row, Si);
        }
        sgemm_nn(scores.data(), Si, Vb + off, H, Ab + off, H, Si, dh, Si);
      }
    }

    linear(attn.data(), W.o_w, W.o_b, static_cast<int>(N), H, H, ffn.data());
    for (std::size_t r = 0; r < N; ++r) {
      float* xs = X.data() + r * H;
      const float* ao = ffn.data() + r * H;
      for (int j = 0; j < H; ++j) xs[j] += ao[j];
      layernorm(xs, W.attn_ln_w, W.attn_ln_b, H, cfg_.layer_norm_eps);
    }

    linear(X.data(), W.inter_w, W.inter_b, static_cast<int>(N), H, I, inter.data());
    for (std::size_t r = 0; r < inter.size(); ++r) inter[r] = gelu(inter[r]);
    linear(inter.data(), W.out_w, W.out_b, static_cast<int>(N), I, H, ffn.data());
    for (std::size_t r = 0; r < N; ++r) {
      float* xs = X.data() + r * H;
      const float* fo = ffn.data() + r * H;
      for (int j = 0; j < H; ++j) xs[j] += fo[j];
      layernorm(xs, W.out_ln_w, W.out_ln_b, H, cfg_.layer_norm_eps);
    }
  }

  // --- ColBERT projection (big GEMM) + per-doc content-token extraction ---
  linear(X.data(), proj_w_, nullptr, static_cast<int>(N), H, P, proj.data());
  const auto cls = tokenizer_.cls_id(), sep = tokenizer_.sep_id();
  for (std::size_t b = 0; b < B; ++b) {
    const auto& ids = toks[b].input_ids;
    for (std::size_t s = 0; s < ids.size(); ++s) {
      const int id = ids[s];
      if (id == cls || id == sep || id == pad) continue;
      const float* src = proj.data() + (b * Si + static_cast<int>(s)) * P;
      result[b].emplace_back(src, src + P);
    }
  }
  return result;
}

std::vector<std::vector<std::vector<float>>> ColBert::encode_batch_packed(
    const std::vector<std::string>& texts, int pack_len) const {
  const int H = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int L = cfg_.num_layers;
  const int heads = cfg_.num_heads;
  const int dh = H / heads;
  const int P = cfg_.projection_dim;
  const std::size_t B = texts.size();
  std::vector<std::vector<std::vector<float>>> result(B);
  if (B == 0) return result;
  if (pack_len <= 0 || pack_len > cfg_.max_position_embeddings)
    pack_len = cfg_.max_position_embeddings;

  // Tokenize; a block longer than pack_len forces the padded path (packing
  // needs one uniform sequence length so the big GEMMs stay rectangular).
  std::vector<Tokenized> toks(B);
  int max_len = 0;
  for (std::size_t b = 0; b < B; ++b) {
    toks[b] = tokenizer_.encode(texts[b], true,
                                static_cast<std::size_t>(cfg_.max_seq_length));
    max_len = std::max(max_len, static_cast<int>(toks[b].input_ids.size()));
  }
  if (max_len == 0 || max_len > pack_len ||
      max_len > cfg_.max_position_embeddings) {
    for (std::size_t b = 0; b < B; ++b) result[b] = encode_tokens(toks[b], nullptr);
    return result;
  }

  // Greedy packing: blocks in input order (callers bucket-sort by length),
  // each pack exactly `pack_len` rows; tail rows are padding.
  struct Block {
    std::size_t doc;
    int off;  // row offset inside the pack
    int len;
  };
  std::vector<std::vector<Block>> packs;
  std::vector<int> pack_used;
  {
    // Bin-pack blocks: sort by length (descending) and first-fit into packs
    // of `pack_len` rows. First-fit-decreasing fills packs to within ~1
    // block of full even with mixed lengths (in-order greedy leaves a
    // ~25-row tail per pack, which cancels the padding savings). Block
    // order inside a pack is irrelevant: attention is block-diagonal and
    // extraction is by doc id.
    std::vector<std::pair<int, std::size_t>> order;  // (len, doc)
    order.reserve(B);
    for (std::size_t b = 0; b < B; ++b)
      order.emplace_back(static_cast<int>(toks[b].input_ids.size()), b);
    std::sort(order.begin(), order.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    for (const auto& ld : order) {
      const int len = ld.first;
      const std::size_t b = ld.second;
      std::size_t placed = packs.size();
      for (std::size_t p = 0; p < packs.size(); ++p)
        if (pack_used[p] + len <= pack_len) {
          placed = p;
          break;
        }
      if (placed == packs.size()) {
        packs.emplace_back();
        pack_used.push_back(0);
      }
      packs[placed].push_back(Block{b, pack_used[placed], len});
      pack_used[placed] += len;
    }
  }
  const std::size_t n_packs = packs.size();
  const int S = pack_len;
  const std::size_t N = n_packs * static_cast<std::size_t>(S);

  // Per-thread scratch (weights shared read-only).
  thread_local std::vector<float> X, Q, K, V, attn, scores, inter, ffn, proj;
  X.resize(N * H);
  Q.resize(N * H);
  K.resize(N * H);
  V.resize(N * H);
  attn.resize(N * H);
  scores.resize(static_cast<std::size_t>(S) * S);
  inter.resize(N * I);
  ffn.resize(N * H);
  proj.resize(N * P);

  // --- embeddings: block tokens at block-local positions; tail = unused ---
  const int pad = tokenizer_.pad_id();
  for (std::size_t p = 0; p < n_packs; ++p) {
    for (const Block& blk : packs[p]) {
      const auto& ids = toks[blk.doc].input_ids;
      for (int s = 0; s < blk.len; ++s) {
        const std::size_t row =
            static_cast<std::size_t>(p) * S + blk.off + s;
        const int id = ids[static_cast<std::size_t>(s)];
        const float* w = word_emb_ + static_cast<std::int64_t>(id) * H;
        const float* pos = pos_emb_ + static_cast<std::int64_t>(s) * H;
        float* x = X.data() + row * H;
        for (int j = 0; j < H; ++j) x[j] = w[j] + pos[j] + type_emb_[j];
      }
    }
  }
  for (std::size_t r = 0; r < N; ++r)
    layernorm(X.data() + r * H, emb_ln_w_, emb_ln_b_, H, cfg_.layer_norm_eps);

  const float scale = 1.0f / std::sqrt(static_cast<float>(dh));

  // --- transformer layers: big GEMMs over all N rows ---
  for (int l = 0; l < L; ++l) {
    const LayerWeights& W = layers_[static_cast<std::size_t>(l)];
    linear(X.data(), W.q_w, W.q_b, static_cast<int>(N), H, H, Q.data());
    linear(X.data(), W.k_w, W.k_b, static_cast<int>(N), H, H, K.data());
    linear(X.data(), W.v_w, W.v_b, static_cast<int>(N), H, H, V.data());

    // Block-diagonal attention: one len x len GEMM pair per (pack, block,
    // head). Equivalent to a full S x S masked attention (documents never
    // see each other) without computing the masked-out blocks.
    for (std::size_t p = 0; p < n_packs; ++p) {
      for (const Block& blk : packs[p]) {
        const float* Qb = Q.data() + (static_cast<std::size_t>(p) * S + blk.off) * H;
        const float* Kb = K.data() + (static_cast<std::size_t>(p) * S + blk.off) * H;
        const float* Vb = V.data() + (static_cast<std::size_t>(p) * S + blk.off) * H;
        float* Ab = attn.data() + (static_cast<std::size_t>(p) * S + blk.off) * H;
        for (int h = 0; h < heads; ++h) {
          const int off = h * dh;
          sgemm_nt(Qb + off, H, Kb + off, H, scores.data(), blk.len, blk.len,
                   blk.len, dh);
          for (int i = 0; i < blk.len; ++i) {
            float* row = scores.data() + static_cast<std::size_t>(i) * blk.len;
            for (int j = 0; j < blk.len; ++j) row[j] *= scale;
            softmax(row, blk.len);
          }
          sgemm_nn(scores.data(), blk.len, Vb + off, H, Ab + off, H, blk.len,
                   dh, blk.len);
        }
      }
    }

    linear(attn.data(), W.o_w, W.o_b, static_cast<int>(N), H, H, ffn.data());
    for (std::size_t r = 0; r < N; ++r) {
      float* xs = X.data() + r * H;
      const float* ao = ffn.data() + r * H;
      for (int j = 0; j < H; ++j) xs[j] += ao[j];
      layernorm(xs, W.attn_ln_w, W.attn_ln_b, H, cfg_.layer_norm_eps);
    }

    linear(X.data(), W.inter_w, W.inter_b, static_cast<int>(N), H, I, inter.data());
    for (std::size_t r = 0; r < inter.size(); ++r) inter[r] = gelu(inter[r]);
    linear(inter.data(), W.out_w, W.out_b, static_cast<int>(N), I, H, ffn.data());
    for (std::size_t r = 0; r < N; ++r) {
      float* xs = X.data() + r * H;
      const float* fo = ffn.data() + r * H;
      for (int j = 0; j < H; ++j) xs[j] += fo[j];
      layernorm(xs, W.out_ln_w, W.out_ln_b, H, cfg_.layer_norm_eps);
    }
  }

  // --- projection + per-doc content-token extraction ---
  linear(X.data(), proj_w_, nullptr, static_cast<int>(N), H, P, proj.data());
  const auto cls = tokenizer_.cls_id(), sep = tokenizer_.sep_id();
  for (std::size_t p = 0; p < n_packs; ++p) {
    for (const Block& blk : packs[p]) {
      const auto& ids = toks[blk.doc].input_ids;
      for (int s = 0; s < blk.len; ++s) {
        const int id = ids[static_cast<std::size_t>(s)];
        if (id == cls || id == sep || id == pad) continue;
        const float* src =
            proj.data() + (static_cast<std::size_t>(p) * S + blk.off + s) * P;
        result[blk.doc].emplace_back(src, src + P);
      }
    }
  }
  return result;
}

}  // namespace vdb

#if defined(VDB_HAVE_ACCELERATE)
#pragma clang diagnostic pop
#endif