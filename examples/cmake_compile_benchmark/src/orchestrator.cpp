#include "compile_bench/orchestrator.hpp"

#include <bit>
#include <cstdint>

namespace compile_bench {

std::uint64_t parser_components_checksum();
std::uint64_t analytics_components_checksum();

std::uint64_t project_checksum() {
  const auto parser = parser_components_checksum();
  const auto analytics = analytics_components_checksum();
  return std::rotl(parser, 13) ^ std::rotr(analytics, 7) ^
         0x6a09e667f3bcc909ULL;
}

}  // namespace compile_bench
