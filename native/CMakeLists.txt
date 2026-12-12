cmake_minimum_required(VERSION 3.21)
project(rp_native VERSION 0.1.0 LANGUAGES CXX)

# ADR-0019 §4. The Python module is built by scikit-build-core (pip/uv); the standalone
# benchmark and tests are opt-in for C++-only builds:
#   cmake -S native -B build/native -DRP_BUILD_PYTHON=OFF -DRP_BUILD_TOOLS=ON [-DRP_SANITIZE=ON]
option(RP_BUILD_PYTHON "Build the pybind11 module" ON)
option(RP_BUILD_TOOLS "Build the standalone benchmark and tests" OFF)
option(RP_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(rp_core STATIC src/engine.cpp)
target_include_directories(rp_core PUBLIC include)
set_target_properties(rp_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
# -ffp-contract=off: a*b+c is never fused, so results do not depend on the compiler's
# choice (ADR-0019 §3). No -ffast-math: NaN handling and operation order are part of parity.
target_compile_options(rp_core PRIVATE
  -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wpedantic -Wconversion -Wshadow)

if(RP_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=address,undefined)
  target_compile_options(rp_core PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer
                                         -fno-sanitize-recover=all)
endif()

if(RP_BUILD_PYTHON)
  find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_engine MODULE src/python.cpp)
  target_link_libraries(_engine PRIVATE rp_core)
  target_compile_options(_engine PRIVATE -O3 -ffp-contract=off -fno-fast-math)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # The runtime image is python:slim; a static C++ runtime avoids depending on its libstdc++.
    target_link_options(_engine PRIVATE -static-libstdc++ -static-libgcc)
  endif()
  install(TARGETS _engine DESTINATION riskpulse_native)
endif()

if(RP_BUILD_TOOLS)
  enable_testing()
  add_executable(rp_bench bench/bench_engine.cpp)
  target_link_libraries(rp_bench PRIVATE rp_core)
  target_compile_options(rp_bench PRIVATE -O3 -Wall -Wextra)
  add_executable(rp_engine_tests tests/test_engine.cpp)
  target_link_libraries(rp_engine_tests PRIVATE rp_core)
  target_compile_options(rp_engine_tests PRIVATE -Wall -Wextra)
  add_test(NAME rp_engine_tests COMMAND rp_engine_tests)
endif()
