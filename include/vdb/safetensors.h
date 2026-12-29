#pragma once

// Minimal, dependency-free reader for the Safetensors format
// (https://github.com/huggingface/safetensors), sufficient to load model
// weights for the custom ColBERT engine.
//
// Format:
//   [8 bytes: uint64 LE header length N]
//   [N bytes: JSON header  {name: {dtype, shape, data_offsets:[b,e]}, ...}]
//   [tensor data, concatenated; data_offsets are relative to the data section]
//
// The whole file is read into an owned buffer; tensors are referenced by
// pointer into it (no copy). Only little-endian F32/I32/I64/U8 are supported
// (enough for BERT/ColBERT weights).

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vdb {

enum class TensorDType { kF32, kI32, kI64, kU8, kUnknown };

const char* dtype_name(TensorDType t);

struct TensorView {
  std::string name;
  TensorDType dtype = TensorDType::kUnknown;
  std::vector<std::int64_t> shape;
  const void* data = nullptr;  // pointer into the file buffer
  std::size_t numel() const;
  std::size_t bytes() const;
};

class Safetensors {
 public:
  // Loads and parses the file. Throws std::runtime_error on I/O or format
  // errors.
  explicit Safetensors(const std::string& path);

  bool has(const std::string& name) const;
  const TensorView& get(const std::string& name) const;  // throws if absent

  // Convenience: typed pointer for F32 tensors (throws if dtype != F32).
  const float* f32(const std::string& name) const;

  std::size_t tensor_count() const { return tensors_.size(); }

 private:
  std::vector<char> buffer_;  // owns the whole file
  std::unordered_map<std::string, TensorView> tensors_;
};

}  // namespace vdb