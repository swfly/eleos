cmake_minimum_required(VERSION 3.20)

project(eleos_compile_benchmark VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_UNITY_BUILD ON)
set(CMAKE_UNITY_BUILD_BATCH_SIZE 0)

include(CTest)

add_library(compile_options INTERFACE)
if(MSVC)
  target_compile_options(compile_options INTERFACE /W4 /permissive-)
else()
  target_compile_options(
    compile_options
    INTERFACE
      -Wall
      -Wextra
      -Wpedantic
      -Wconversion
      -Wshadow
  )
endif()
set(generated_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${generated_dir}")

function(make_component_library target_name first_id last_id)
  set(component_sources)
  set(registry_source "${generated_dir}/${target_name}_registry.cpp")
  file(WRITE "${registry_source}"
    "#include <cstdint>\n\nnamespace compile_bench {\n")

  foreach(module_id RANGE ${first_id} ${last_id})
    set(MODULE_ID ${module_id})
    set(module_source "${generated_dir}/module_${module_id}.cpp")
    configure_file(
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/module.cpp.in"
      "${module_source}"
      @ONLY
    )
    list(APPEND component_sources "${module_source}")
    file(APPEND "${registry_source}"
      "std::uint64_t module_value_${module_id}();\n")
  endforeach()

  file(APPEND "${registry_source}"
    "\nstd::uint64_t ${target_name}_checksum() {\n  std::uint64_t result = 0;\n")
  foreach(module_id RANGE ${first_id} ${last_id})
    file(APPEND "${registry_source}"
      "  result ^= module_value_${module_id}() + 0x9e3779b97f4a7c15ULL + (result << 6U) + (result >> 2U);\n")
  endforeach()
  file(APPEND "${registry_source}" "  return result;\n}\n}\n")

  add_library(${target_name} STATIC ${component_sources} "${registry_source}")
  target_include_directories(${target_name} PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_link_libraries(${target_name} PRIVATE compile_options)
endfunction()

make_component_library(parser_components 1 20)
make_component_library(analytics_components 21 40)

add_library(orchestrator STATIC src/orchestrator.cpp)
target_include_directories(orchestrator PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(
  orchestrator
  PRIVATE
    compile_options
    parser_components
    analytics_components
)

add_executable(compile_bench src/main.cpp)
target_link_libraries(compile_bench PRIVATE compile_options orchestrator)

if(BUILD_TESTING)
  add_test(NAME deterministic_output COMMAND compile_bench)
  set_tests_properties(
    deterministic_output
    PROPERTIES PASS_REGULAR_EXPRESSION "compile-benchmark-ok:[0-9]+"
  )
endif()
