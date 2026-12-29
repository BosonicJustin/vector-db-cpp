#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace vdb {

// Minimal result type: holds either a value or an error message.
//
//   auto r = index.insert(1, v);
//   if (!r) { std::cerr << r.error_message(); }
//   auto& val = r.value();          // throws if it was an error
//
template <class T>
class [[nodiscard]] Result {
 public:
  static Result ok(T value) {
    Result result;
    result.value_ = std::move(value);
    result.has_value_ = true;
    return result;
  }

  static Result error(std::string message) {
    Result result;
    result.error_ = std::move(message);
    return result;
  }

  bool has_value() const noexcept { return has_value_; }
  explicit operator bool() const noexcept { return has_value_; }

  T& value() & {
    if (!has_value_) throw Error{error_};
    return *value_;
  }
  const T& value() const& {
    if (!has_value_) throw Error{error_};
    return *value_;
  }
  T&& value() && {
    if (!has_value_) throw Error{error_};
    return std::move(*value_);
  }

  T value_or(T fallback) const& {
    return has_value_ ? *value_ : std::move(fallback);
  }
  T value_or(T fallback) && {
    return has_value_ ? std::move(*value_) : std::move(fallback);
  }

  const std::string& error_message() const noexcept { return error_; }

 private:
  struct Error : std::runtime_error {
    explicit Error(const std::string& message) : std::runtime_error(message) {}
  };

  Result() = default;

  std::optional<T> value_;
  std::string error_;
  bool has_value_ = false;
};

// Specialization for operations that only signal success/failure.
template <>
class [[nodiscard]] Result<void> {
 public:
  static Result ok() { return Result{}; }

  static Result error(std::string message) {
    Result result;
    result.error_ = std::move(message);
    return result;
  }

  bool has_value() const noexcept { return error_.empty(); }
  explicit operator bool() const noexcept { return error_.empty(); }

  void value() const {
    if (!has_value()) throw Error{error_};
  }

  const std::string& error_message() const noexcept { return error_; }

 private:
  struct Error : std::runtime_error {
    explicit Error(const std::string& message) : std::runtime_error(message) {}
  };

  std::string error_;
};

}  // namespace vdb