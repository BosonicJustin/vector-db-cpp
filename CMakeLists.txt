cmake_minimum_required(VERSION 3.20)
project(vdb VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(VDB_BUILD_TESTS "Build the test suite" ON)
option(VDB_BUILD_TOOLS "Build benchmark/eval tools" ON)
option(VDB_BUILD_EXAMPLES "Build examples" ON)
option(VDB_BUILD_CLI "Build the interactive CLI" ON)
option(VDB_BUILD_GUI "Build the graphical UI (vdb-gui; requires GLFW + OpenGL)" ON)
option(VDB_BUILD_SHARED "Also build vdb as a shared library (for bindings, e.g. python/)" ON)
option(VDB_SANITIZERS "Enable AddressSanitizer + UBSan for tests" OFF)
option(VDB_NATIVE "Compile with -march=native for best local performance" ON)

# ---------------------------------------------------------------------------
# Core library
# ---------------------------------------------------------------------------
set(VDB_SOURCES
  src/flat_index.cpp
  src/hnsw_index.cpp
  src/collection.cpp
  src/tfidf_embedder.cpp
  src/word_embeddings.cpp
  src/safetensors.cpp
  src/bert_tokenizer.cpp
  src/colbert.cpp
  src/multi_vector_index.cpp
  src/bm25.cpp
  src/capi.cpp
)

add_library(vdb ${VDB_SOURCES})
target_include_directories(vdb PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(vdb PUBLIC cxx_std_20)

if(APPLE)
  # Accelerate/vecLib BLAS for the ColBERT engine's matmuls (system framework).
  target_link_libraries(vdb PUBLIC "-framework Accelerate")
endif()

if(MSVC)
  target_compile_options(vdb PRIVATE /W4)
else()
  target_compile_options(vdb PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Shared variant: the binding surface (python/) loads this via ctypes.
if(VDB_BUILD_SHARED)
  add_library(vdb_shared SHARED ${VDB_SOURCES})
  target_include_directories(vdb_shared PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_features(vdb_shared PUBLIC cxx_std_20)
  if(APPLE)
    target_link_libraries(vdb_shared PUBLIC "-framework Accelerate")
  endif()
  if(NOT MSVC)
    target_compile_options(vdb_shared PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  set_target_properties(vdb_shared PROPERTIES OUTPUT_NAME vdb)
endif()

# -march=native lets the compiler emit the best instructions for this machine
# (notably AVX2/FMA on x86). Guarded so builds never fail on toolchains that
# do not support it.
if(VDB_NATIVE AND NOT MSVC)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-march=native" VDB_SUPPORTS_MARCH_NATIVE)
  if(VDB_SUPPORTS_MARCH_NATIVE)
    add_compile_options(-march=native)
  endif()
endif()

# ---------------------------------------------------------------------------
# Subprojects
# ---------------------------------------------------------------------------
if(VDB_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(VDB_BUILD_TOOLS)
  add_subdirectory(tools)
endif()

if(VDB_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(VDB_BUILD_CLI)
  add_subdirectory(cli)
endif()

if(VDB_BUILD_GUI)
  find_package(glfw3 QUIET)
  find_package(OpenGL QUIET)
  if(glfw3_FOUND AND OpenGL_FOUND)
    add_subdirectory(gui)
  else()
    message(WARNING
      "VDB_BUILD_GUI=ON but GLFW and/or OpenGL were not found — skipping "
      "vdb-gui. Install GLFW (e.g. 'brew install glfw') or configure with "
      "-DVDB_BUILD_GUI=OFF.")
  endif()
endif()