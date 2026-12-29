#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "vdb/safetensors.h"

namespace {

// Writes a minimal but valid safetensors file with two F32 tensors:
//   "w" shape [2,3] = {1..6},  "b" shape [2] = {7,8}
void write_synthetic(const std::string& path) {
  const std::vector<float> w = {1, 2, 3, 4, 5, 6};
  const std::vector<float> b = {7, 8};
  const std::size_t wb = w.size() * 4, bb = b.size() * 4;
  const std::string header =
      "{\"w\":{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0," +
      std::to_string(wb) + "]},"
      "\"b\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[" +
      std::to_string(wb) + "," + std::to_string(wb + bb) + "]}}";
  const std::uint64_t hlen = header.size();
  std::ofstream out(path, std::ios::binary);
  for (int i = 0; i < 8; ++i)
    out.put(static_cast<char>((hlen >> (8 * i)) & 0xFF));  // little-endian
  out << header;
  out.write(reinterpret_cast<const char*>(w.data()), static_cast<std::streamsize>(wb));
  out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(bb));
}

TEST(Safetensors, SyntheticRoundTrip) {
  const std::string path = "/tmp/vdb_test_st.safetensors";
  write_synthetic(path);

  const vdb::Safetensors st(path);
  EXPECT_EQ(st.tensor_count(), 2u);
  EXPECT_TRUE(st.has("w"));
  EXPECT_FALSE(st.has("missing"));

  const auto& w = st.get("w");
  ASSERT_EQ(w.shape.size(), 2u);
  EXPECT_EQ(w.shape[0], 2);
  EXPECT_EQ(w.shape[1], 3);
  EXPECT_EQ(w.numel(), 6u);

  const float* wp = st.f32("w");
  for (int i = 0; i < 6; ++i) EXPECT_FLOAT_EQ(wp[i], static_cast<float>(i + 1));

  const float* bp = st.f32("b");
  EXPECT_FLOAT_EQ(bp[0], 7.0f);
  EXPECT_FLOAT_EQ(bp[1], 8.0f);

  EXPECT_THROW(st.get("nope"), std::runtime_error);
  std::remove(path.c_str());
}

// Integration check against the real colbertv2.0 model, if present.
// Set VDB_COLBERT_MODEL to its model.safetensors path to enable.
TEST(Safetensors, LoadsColBERTv2) {
  const char* env = std::getenv("VDB_COLBERT_MODEL");
  const std::string path = env ? env : "";
  if (path.empty()) {
    GTEST_SKIP() << "VDB_COLBERT_MODEL not set";
  }
  std::ifstream f(path);
  if (!f.good()) {
    GTEST_SKIP() << "model file not found: " << path;
  }
  f.close();

  const vdb::Safetensors st(path);
  EXPECT_GT(st.tensor_count(), 190u);

  // ColBERT projection: linear.weight is [128, 768].
  const auto& lin = st.get("linear.weight");
  ASSERT_EQ(lin.shape.size(), 2u);
  EXPECT_EQ(lin.shape[0], 128);
  EXPECT_EQ(lin.shape[1], 768);

  // Word embeddings: [30522, 768].
  const auto& we = st.get("bert.embeddings.word_embeddings.weight");
  EXPECT_EQ(we.shape[0], 30522);
  EXPECT_EQ(we.shape[1], 768);

  // A middle encoder layer exists.
  EXPECT_TRUE(st.has("bert.encoder.layer.11.attention.self.query.weight"));

  // Sanity: projection weights are finite real numbers.
  const float* lp = st.f32("linear.weight");
  int finite = 0;
  for (int i = 0; i < 1000; ++i)
    if (std::isfinite(lp[i])) ++finite;
  EXPECT_GT(finite, 990);
}

}  // namespace