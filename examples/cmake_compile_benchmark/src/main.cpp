#include "compile_bench/orchestrator.hpp"

#include <iostream>

int main() {
  std::cout << "compile-benchmark-ok:" << compile_bench::project_checksum() << '\n';
  return 0;
}
