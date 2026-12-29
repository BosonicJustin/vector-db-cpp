#include "vdb/safetensors.h"

#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace vdb {

const char* dtype_name(TensorDType t) {
  switch (t) {
    case TensorDType::kF32: return "F32";
    case TensorDType::kI32: return "I32";
    case TensorDType::kI64: return "I64";
    case TensorDType::kU8: return "U8";
    default: return "Unknown";
  }
}

std::size_t TensorView::numel() const {
  std::size_t n = 1;
  for (auto d : shape) n *= static_cast<std::size_t>(d);
  return n;
}

std::size_t TensorView::bytes() const {
  std::size_t per = 0;
  switch (dtype) {
    case TensorDType::kF32: per = 4; break;
    case TensorDType::kI32: per = 4; break;
    case TensorDType::kI64: per = 8; break;
    case TensorDType::kU8: per = 1; break;
    default: per = 0; break;
  }
  return numel() * per;
}

namespace {

// --- Minimal JSON reader, sufficient for a safetensors header -------------
// (objects, arrays, strings, integers, true/false/null). Values are surfaced
// only as needed by the loader below.

struct Json {
  const std::string& s;
  std::size_t i = 0;
  explicit Json(const std::string& str) : s(str) {}

  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r'))
      ++i;
  }
  char peek() {
    ws();
    return i < s.size() ? s[i] : '\0';
  }
  void expect(char c) {
    if (peek() != c) throw std::runtime_error(std::string("JSON: expected '") + c + "'");
    ++i;
  }
  std::string str() {
    expect('"');
    std::string out;
    while (i < s.size() && s[i] != '"') {
      if (s[i] == '\\' && i + 1 < s.size()) {
        ++i;
        switch (s[i]) {
          case 'n': out += '\n'; break;
          case 't': out += '\t'; break;
          case 'r': out += '\r'; break;
          default: out += s[i]; break;  // \" \\ \/ etc.
        }
        ++i;
      } else {
        out += s[i++];
      }
    }
    expect('"');
    return out;
  }
  bool literal(const char* lit) {
    std::size_t n = std::strlen(lit);
    if (s.compare(i, n, lit) == 0) {
      i += n;
      return true;
    }
    return false;
  }
  // Parses an array of non-negative integers.
  std::vector<std::int64_t> int_array() {
    std::vector<std::int64_t> out;
    expect('[');
    if (peek() == ']') {
      ++i;
      return out;
    }
    while (true) {
      ws();
      std::size_t start = i;
      if (i < s.size() && (s[i] == '-' || std::isdigit(static_cast<unsigned char>(s[i])))) {
        while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == '-'))
          ++i;
      }
      out.push_back(std::stoll(s.substr(start, i - start)));
      ws();
      if (peek() == ',') {
        ++i;
        continue;
      }
      expect(']');
      break;
    }
    return out;
  }
  std::string string_field_or_empty() { return str(); }
};

TensorDType parse_dtype(const std::string& d) {
  if (d == "F32") return TensorDType::kF32;
  if (d == "I32") return TensorDType::kI32;
  if (d == "I64") return TensorDType::kI64;
  if (d == "U8") return TensorDType::kU8;
  return TensorDType::kUnknown;
}

}  // namespace

Safetensors::Safetensors(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Safetensors: cannot open " + path);
  f.seekg(0, std::ios::end);
  const std::streamoff file_size = f.tellg();
  f.seekg(0, std::ios::beg);
  if (file_size < 8) throw std::runtime_error("Safetensors: file too small");
  buffer_.resize(static_cast<std::size_t>(file_size));
  f.read(buffer_.data(), file_size);
  if (!f) throw std::runtime_error("Safetensors: read failed");

  // Header length (uint64 LE).
  std::uint64_t header_len = 0;
  for (int b = 7; b >= 0; --b)
    header_len = (header_len << 8) | static_cast<unsigned char>(buffer_[b]);
  const std::size_t header_start = 8;
  if (header_start + header_len > buffer_.size())
    throw std::runtime_error("Safetensors: bad header length");

  const std::string header_json(buffer_.data() + header_start, header_len);
  const std::size_t data_start = header_start + header_len;

  // Parse the header object: { name: {dtype, shape, data_offsets}, ... }.
  Json j(header_json);
  j.expect('{');
  if (j.peek() == '}') {
    ++j.i;
  } else {
    while (true) {
      std::string name = j.str();
      j.expect(':');
      j.expect('{');
      TensorView tv;
      tv.name = name;
      std::vector<std::int64_t> offsets;
      std::string dtype_str;
      while (true) {
        std::string key = j.str();
        j.expect(':');
        if (key == "dtype") {
          dtype_str = j.str();
        } else if (key == "shape") {
          tv.shape = j.int_array();
        } else if (key == "data_offsets") {
          offsets = j.int_array();
        } else {
          // Skip unknown field value (string / number / array / object).
          char c = j.peek();
          if (c == '"') {
            j.str();
          } else if (c == '[') {
            j.int_array();
          } else if (c == '{') {
            // skip nested object crudely
            int depth = 0;
            do {
              char cc = j.peek();
              if (cc == '{') ++depth;
              if (cc == '}') --depth;
              ++j.i;
            } while (depth > 0 && j.i < j.s.size());
          } else {
            while (j.i < j.s.size() && j.s[j.i] != ',' && j.s[j.i] != '}' &&
                   !std::isspace(static_cast<unsigned char>(j.s[j.i])))
              ++j.i;
          }
        }
        char n = j.peek();
        if (n == ',') {
          ++j.i;
          continue;
        }
        if (n == '}') {
          ++j.i;
          break;
        }
        throw std::runtime_error("Safetensors: malformed tensor object");
      }

      if (name != "__metadata__") {
        tv.dtype = parse_dtype(dtype_str);
        if (offsets.size() == 2) {
          const std::int64_t begin = data_start + offsets[0];
          const std::int64_t end = data_start + offsets[1];
          if (begin < 0 || end > static_cast<std::int64_t>(buffer_.size()) || begin > end)
            throw std::runtime_error("Safetensors: tensor offsets out of range: " + name);
          tv.data = buffer_.data() + begin;
        }
        tensors_.emplace(name, std::move(tv));
      }

      char c = j.peek();
      if (c == ',') {
        ++j.i;
        continue;
      }
      if (c == '}') {
        ++j.i;
        break;
      }
      throw std::runtime_error("Safetensors: malformed header");
    }
  }
}

bool Safetensors::has(const std::string& name) const {
  return tensors_.find(name) != tensors_.end();
}

const TensorView& Safetensors::get(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) throw std::runtime_error("Safetensors: no tensor '" + name + "'");
  return it->second;
}

const float* Safetensors::f32(const std::string& name) const {
  const TensorView& tv = get(name);
  if (tv.dtype != TensorDType::kF32)
    throw std::runtime_error("Safetensors: tensor '" + name + "' is not F32");
  return static_cast<const float*>(tv.data);
}

}  // namespace vdb