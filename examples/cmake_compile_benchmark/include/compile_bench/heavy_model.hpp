#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <numeric>
#include <ranges>
#include <span>
#include <string_view>
#include <vector>

namespace compile_bench {

template <std::size_t Size>
struct DenseMatrix {
  std::array<std::uint64_t, Size * Size> values{};

  constexpr std::uint64_t trace() const {
    std::uint64_t result = 0;
    for (std::size_t index = 0; index < Size; ++index) {
      result += values[index * Size + index];
    }
    return result;
  }
};

template <unsigned Value>
struct Fibonacci {
  static constexpr std::uint64_t value =
      Fibonacci<Value - 1>::value + Fibonacci<Value - 2>::value;
};

template <>
struct Fibonacci<0> {
  static constexpr std::uint64_t value = 0;
};

template <>
struct Fibonacci<1> {
  static constexpr std::uint64_t value = 1;
};

namespace detail {
inline std::uint64_t compute_payload_hash(const std::vector<std::uint64_t>& values) {
  return std::accumulate(values.begin(), values.end(), std::uint64_t{0});
}
}  // namespace detail

template <int ModuleId>
class ModelPipeline {
 public:
  explicit ModelPipeline(std::span<const std::uint64_t> input)
      : values_(input.begin(), input.end()) {}

  std::uint64_t evaluate(std::string_view label) const {
    auto values = values_;
    std::ranges::transform(values, values.begin(), [](std::uint64_t value) {
      return std::rotl(value * 0x9e3779b97f4a7c15ULL, ModuleId % 31);
    });

    DenseMatrix<4> matrix;
    for (std::size_t index = 0; index < matrix.values.size(); ++index) {
      matrix.values[index] = values[index % values.size()] + index + ModuleId;
    }

    const auto payload_hash = detail::compute_payload_hash(values);
    const auto module_hash = static_cast<std::uint64_t>(ModuleId);
    const auto label_hash = std::hash<std::string_view>{}(label);

    return matrix.trace() ^ module_hash ^ label_hash ^
           payload_hash ^ Fibonacci<24 + (ModuleId % 8)>::value;
  }

 private:
  std::vector<std::uint64_t> values_;
};

template <int ModuleId, std::size_t Size>
std::uint64_t model_checksum(
    const std::array<std::uint64_t, Size>& values,
    std::string_view label) {
  static_assert(Size > 0);
  const ModelPipeline<ModuleId> pipeline(values);
  return pipeline.evaluate(label);
}

}  // namespace compile_bench
