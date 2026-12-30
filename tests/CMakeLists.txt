include(FetchContent)

FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
# Do not let GoogleTest override the parent project's runtime library settings.
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(vdb_tests
  test_distance.cpp
  test_flat_index.cpp
  test_hnsw.cpp
  test_collection.cpp
  test_tfidf.cpp
  test_word_embeddings.cpp
  test_ui_render.cpp
  test_safetensors.cpp
  test_bert_tokenizer.cpp
  test_multi_vector_index.cpp
  test_colbert.cpp
  test_bm25.cpp
)
target_link_libraries(vdb_tests PRIVATE vdb GTest::gtest_main)

if(VDB_SANITIZERS AND NOT MSVC)
  target_compile_options(vdb_tests PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -g)
  target_link_options(vdb_tests PRIVATE -fsanitize=address,undefined)
  # The library must be built with the same sanitizers to be instrumented.
  target_compile_options(vdb PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -g)
  target_link_options(vdb PRIVATE -fsanitize=address,undefined)
endif()

include(GoogleTest)
gtest_discover_tests(vdb_tests DISCOVERY_TIMEOUT 60)