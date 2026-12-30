#pragma once

// C ABI for the vdb core — the binding surface for non-C++ clients
// (currently: the Python package under python/, via ctypes).
//
// Everything is handle-based and C-callable; errors return negative values
// (query vdb_last_error() for a message). Handles are owned by the caller:
// free them with the matching vdb_*_free(). Thread safety follows the
// underlying C++ classes: search/encode are read-only and reentrant;
// index mutation must be serialized by the caller.

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vdb_index_s vdb_index_t;     // MultiVectorIndex
typedef struct vdb_colbert_s vdb_colbert_t;  // ColBert encoder
typedef struct vdb_bm25_s vdb_bm25_t;        // Bm25Index

typedef struct {
  unsigned long doc;
  float score;
} vdb_hit_t;

// Filter clause ops (matches vdb::MvFilter::Op).
enum {
  VDB_FILTER_EQ = 0,
  VDB_FILTER_NE = 1,
  VDB_FILTER_EXISTS = 2,
  VDB_FILTER_MISSING = 3,
  VDB_FILTER_GTE = 4,
  VDB_FILTER_LTE = 5
};

// Last error message (thread-local). Valid until the next failing call on
// the same thread.
const char* vdb_last_error(void);

// --- multi-vector index ----------------------------------------------------
vdb_index_t* vdb_index_load(const char* path);
void vdb_index_free(vdb_index_t* idx);
int vdb_index_save(const vdb_index_t* idx, const char* path);
size_t vdb_index_dim(const vdb_index_t* idx);
size_t vdb_index_num_docs(const vdb_index_t* idx);
size_t vdb_index_num_alive(const vdb_index_t* idx);
int vdb_index_is_alive(const vdb_index_t* idx, size_t doc);

// Appends `nvec` vectors of dim `vdb_index_dim(idx)`. Returns 0 on success.
int vdb_index_add(vdb_index_t* idx, const float* vecs, size_t nvec);
int vdb_index_set_meta(vdb_index_t* idx, size_t doc, const char* key,
                       const char* value);
void vdb_index_remove(vdb_index_t* idx, size_t doc);

// Writes the doc's metadata as flat JSON {"k":"v",...} into `buf`.
// Returns the length written (without NUL) or -1 on error.
int vdb_index_get_meta_json(const vdb_index_t* idx, size_t doc, char* buf,
                            size_t buflen);

// Copies up to `max_vecs` token vectors of `doc` into `out`.
// Returns the number of vectors copied, or -1 on error.
int vdb_index_get_doc(const vdb_index_t* idx, size_t doc, float* out,
                      size_t max_vecs);

// MaxSim top-k. `qvecs` holds nq*dim floats. Filter clauses are parallel
// arrays (nclauses entries); pass NULL/0 for no filter. Writes up to
// `max_out` hits into `out` and returns the number written, or -1.
int vdb_index_search(const vdb_index_t* idx, const float* qvecs, size_t nq,
                     size_t k, const char** keys, const char** values,
                     const int* ops, size_t nclauses, vdb_hit_t* out,
                     size_t max_out);

// --- ColBERT encoder -------------------------------------------------------
vdb_colbert_t* vdb_colbert_load(const char* safetensors_path,
                                const char* vocab_path);
void vdb_colbert_free(vdb_colbert_t* model);
int vdb_colbert_dim(const vdb_colbert_t* model);

// Encodes `text` into ColBERT multi-vectors. Writes up to `max_vecs` vectors
// of `vdb_colbert_dim(model)` floats into `out`. Returns the number written,
// or -1 on error.
int vdb_colbert_encode(const vdb_colbert_t* model, const char* text, float* out,
                       size_t max_vecs);

// --- BM25 ------------------------------------------------------------------
vdb_bm25_t* vdb_bm25_new(void);
void vdb_bm25_free(vdb_bm25_t* bm);
int vdb_bm25_add(vdb_bm25_t* bm, size_t doc, const char* text);
int vdb_bm25_search(const vdb_bm25_t* bm, const char* query, size_t k,
                    vdb_hit_t* out, size_t max_out);

#ifdef __cplusplus
}
#endif