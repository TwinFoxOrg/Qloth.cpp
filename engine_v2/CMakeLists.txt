cmake_minimum_required(VERSION 3.24)
project(qloth_engine_v2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()

# ---- CPU: format / spec-tree / expert-cache / tiered-KV tests (always built) ----
add_executable(test_engine_v2 tests/test_engine_v2.cpp)
target_include_directories(test_engine_v2 PRIVATE include)
add_test(NAME cpu_tests COMMAND test_engine_v2)

option(QLOTH_V2_MMA "Reserved: enable Tensor Core (mma.sync, sm_80+) kernel variants (-DQLOTH_V2_MMA=1). No mma kernels exist yet; the default CUDA-core path is the only emulator-validated one" OFF)
option(QLOTH_V2_PTXAS_INFO "Print per-kernel register / spill / smem usage (-Xptxas=-v)" OFF)

# ---- CUDA: kernels, graph runner and parity / roofline bench (only if nvcc is available) ----
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  # Must be set before enable_language(CUDA); a user-provided value wins.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90;120")
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

  add_library(qloth_v2_cuda STATIC cuda/qloth_kernels.cu cuda/qloth_kernels_ref.cu cuda/qloth_graph_runner.cu)
  target_include_directories(qloth_v2_cuda PUBLIC cuda)
  target_compile_options(qloth_v2_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  if(QLOTH_V2_PTXAS_INFO)
    target_compile_options(qloth_v2_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
  endif()
  if(QLOTH_V2_MMA)
    target_compile_definitions(qloth_v2_cuda PRIVATE QLOTH_V2_MMA=1)
  endif()

  add_executable(qloth_v2_cuda_bench cuda/qloth_v2_cuda_bench.cu)
  target_link_libraries(qloth_v2_cuda_bench PRIVATE qloth_v2_cuda)
  target_include_directories(qloth_v2_cuda_bench PRIVATE include)
  target_compile_options(qloth_v2_cuda_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

  add_test(NAME cuda_parity COMMAND qloth_v2_cuda_bench --mode parity --quick)
endif()

add_executable(qloth_cpu_bench EXCLUDE_FROM_ALL tools/bench_cpu.cpp)
target_include_directories(qloth_cpu_bench PRIVATE include)

# Optional driver-only build for the Q4 decode bridge. No CUDA toolkit required.
find_library(QLOTH_DRIVER cuda)
if(QLOTH_DRIVER)
  add_library(qloth_dynamic SHARED cuda/qloth_dynamic.cpp)
  target_link_libraries(qloth_dynamic PRIVATE ${QLOTH_DRIVER})
endif()

add_executable(test_dynamic tests/test_dynamic.cpp)
add_test(NAME dynamic_cache COMMAND test_dynamic)
