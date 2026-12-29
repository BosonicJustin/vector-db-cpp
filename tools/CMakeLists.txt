add_executable(vdb_eval vdb_eval.cpp)
target_link_libraries(vdb_eval PRIVATE vdb)

# Phrase generator for test data.
add_executable(vdb-genphrases vdb_genphrases.cpp)
target_link_libraries(vdb-genphrases PRIVATE vdb)

# Large-scale varying-length text generator (for multi-vector / scale tests).
add_executable(vdb-gentext vdb-gentext.cpp)
target_link_libraries(vdb-gentext PRIVATE vdb)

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
  target_compile_options(vdb-gentext PRIVATE -O2)
  target_compile_options(vdb-ingest PRIVATE -O2)
  target_compile_options(vdb-ui PRIVATE -O2)
endif()

# ColBERT inference engine validation / demo.
add_executable(vdb-colbert-encode vdb_colbert_encode.cpp)
target_link_libraries(vdb-colbert-encode PRIVATE vdb)

# Corpus encoding pipeline (establishes the throughput baseline).
add_executable(vdb-encode-corpus vdb_encode_corpus.cpp)
target_link_libraries(vdb-encode-corpus PRIVATE vdb)

# Build + persist a ColBERT multi-vector index from a corpus (progress + throughput).
add_executable(vdb-build-index vdb_build_index.cpp)
target_link_libraries(vdb-build-index PRIVATE vdb)

# Query a pre-built ColBERT index (MaxSim late-interaction search REPL).
add_executable(vdb-search vdb_search.cpp)
target_link_libraries(vdb-search PRIVATE vdb)

if(NOT MSVC)
  target_compile_options(vdb-colbert-encode PRIVATE -O3)
  target_compile_options(vdb-encode-corpus PRIVATE -O3)
  target_compile_options(vdb-build-index PRIVATE -O3)
  target_compile_options(vdb-search PRIVATE -O3)
endif()