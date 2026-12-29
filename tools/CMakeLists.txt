add_executable(vdb_eval vdb_eval.cpp)
target_link_libraries(vdb_eval PRIVATE vdb)

# Phrase generator for test data.
add_executable(vdb-genphrases vdb_genphrases.cpp)
target_link_libraries(vdb-genphrases PRIVATE vdb)

# Bulk ingest + semantic search over a phrase corpus (GloVe or TF-IDF embedder,
# HNSW or flat index).
add_executable(vdb-ingest vdb_ingest.cpp)
target_link_libraries(vdb-ingest PRIVATE vdb)

# Full-screen interactive terminal UI for exploring the database.
add_executable(vdb-ui vdb_ui.cpp)
target_link_libraries(vdb-ui PRIVATE vdb)

if(NOT MSVC)
  target_compile_options(vdb_eval PRIVATE -O3)
  target_compile_options(vdb-genphrases PRIVATE -O2)
  target_compile_options(vdb-ingest PRIVATE -O2)
  target_compile_options(vdb-ui PRIVATE -O2)
endif()