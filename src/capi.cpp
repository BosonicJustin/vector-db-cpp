// C ABI implementation — thin, exception-free facade over the C++ core.
#include "vdb/vdb_capi.h"

#include <vdb/bm25.h>
#include <vdb/colbert.h>
#include <vdb/multi_vector_index.h>

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) { g_last_error = msg; }

// Minimal JSON string escaping for the metadata endpoint.
void json_escape(const std::string& s, std::string& out) {
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
          out += buf;
        } else {
          out += c;
        }
    }
  }
}

}  // namespace

extern "C" {

const char* vdb_last_error(void) { return g_last_error.c_str(); }

// --- multi-vector index ----------------------------------------------------

struct vdb_index_s {
  std::unique_ptr<vdb::MultiVectorIndex> idx;
};

vdb_index_t* vdb_index_load(const char* path) {
  g_last_error.clear();
  try {
    auto* h = new vdb_index_t();
    h->idx = std::make_unique<vdb::MultiVectorIndex>(
        vdb::MultiVectorIndex::load(path ? path : ""));
    return h;
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

void vdb_index_free(vdb_index_t* idx) { delete idx; }

int vdb_index_save(const vdb_index_t* idx, const char* path) {
  g_last_error.clear();
  if (!idx || !idx->idx) return -1;
  try {
    idx->idx->save(path ? path : "");
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

size_t vdb_index_dim(const vdb_index_t* idx) {
  return (idx && idx->idx) ? idx->idx->dimension() : 0;
}
size_t vdb_index_num_docs(const vdb_index_t* idx) {
  return (idx && idx->idx) ? idx->idx->num_docs() : 0;
}
size_t vdb_index_num_alive(const vdb_index_t* idx) {
  return (idx && idx->idx) ? idx->idx->num_alive() : 0;
}
int vdb_index_is_alive(const vdb_index_t* idx, size_t doc) {
  return (idx && idx->idx && idx->idx->alive(doc)) ? 1 : 0;
}

int vdb_index_add(vdb_index_t* idx, const float* vecs, size_t nvec) {
  g_last_error.clear();
  if (!idx || !idx->idx || !vecs) return -1;
  try {
    const size_t dim = idx->idx->dimension();
    std::vector<std::vector<float>> doc(nvec, std::vector<float>(dim));
    for (size_t i = 0; i < nvec; ++i)
      std::copy(vecs + i * dim, vecs + (i + 1) * dim, doc[i].begin());
    idx->idx->add_document(doc);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int vdb_index_set_meta(vdb_index_t* idx, size_t doc, const char* key,
                       const char* value) {
  g_last_error.clear();
  if (!idx || !idx->idx || !key || !value) return -1;
  try {
    idx->idx->set_meta(doc, key, value);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

void vdb_index_remove(vdb_index_t* idx, size_t doc) {
  if (idx && idx->idx) idx->idx->remove(doc);
}

int vdb_index_get_meta_json(const vdb_index_t* idx, size_t doc, char* buf,
                            size_t buflen) {
  g_last_error.clear();
  if (!idx || !idx->idx || !buf || buflen == 0) return -1;
  const vdb::MvMeta& m = idx->idx->get_meta(doc);
  std::string out = "{";
  bool first = true;
  for (const auto& [k, v] : m) {
    if (!first) out += ",";
    first = false;
    out += "\"";
    json_escape(k, out);
    out += "\":\"";
    json_escape(v, out);
    out += "\"";
  }
  out += "}";
  if (out.size() + 1 > buflen) return -1;
  std::memcpy(buf, out.data(), out.size() + 1);
  return static_cast<int>(out.size());
}

int vdb_index_get_doc(const vdb_index_t* idx, size_t doc, float* out,
                      size_t max_vecs) {
  g_last_error.clear();
  if (!idx || !idx->idx || !out) return -1;
  const float* d = nullptr;
  size_t n = 0;
  idx->idx->get_document(doc, &d, &n);
  if (!d) return -1;
  const size_t take = n < max_vecs ? n : max_vecs;
  std::memcpy(out, d, take * idx->idx->dimension() * sizeof(float));
  return static_cast<int>(take);
}

int vdb_index_search(const vdb_index_t* idx, const float* qvecs, size_t nq,
                     size_t k, const char** keys, const char** values,
                     const int* ops, size_t nclauses, vdb_hit_t* out,
                     size_t max_out) {
  g_last_error.clear();
  if (!idx || !idx->idx || !qvecs || !out) return -1;
  try {
    const size_t dim = idx->idx->dimension();
    std::vector<std::vector<float>> query(nq, std::vector<float>(dim));
    for (size_t i = 0; i < nq; ++i)
      std::copy(qvecs + i * dim, qvecs + (i + 1) * dim, query[i].begin());

    vdb::MvFilter filter;
    for (size_t c = 0; c < nclauses; ++c) {
      if (!keys || !values || !ops) break;
      vdb::MvFilter::Clause cl;
      cl.key = keys[c] ? keys[c] : "";
      cl.value = values[c] ? values[c] : "";
      switch (ops[c]) {
        case VDB_FILTER_NE: cl.op = vdb::MvFilter::Op::kNe; break;
        case VDB_FILTER_EXISTS: cl.op = vdb::MvFilter::Op::kExists; break;
        case VDB_FILTER_MISSING: cl.op = vdb::MvFilter::Op::kMissing; break;
        case VDB_FILTER_GTE: cl.op = vdb::MvFilter::Op::kGte; break;
        case VDB_FILTER_LTE: cl.op = vdb::MvFilter::Op::kLte; break;
        default: cl.op = vdb::MvFilter::Op::kEq; break;
      }
      filter.clauses.push_back(std::move(cl));
    }

    const auto hits = idx->idx->search(query, k, 0, filter);
    const size_t n = hits.size() < max_out ? hits.size() : max_out;
    for (size_t i = 0; i < n; ++i) {
      out[i].doc = hits[i].doc;
      out[i].score = hits[i].score;
    }
    return static_cast<int>(n);
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

// --- ColBERT encoder -------------------------------------------------------

struct vdb_colbert_s {
  std::unique_ptr<vdb::ColBert> m;
};

vdb_colbert_t* vdb_colbert_load(const char* safetensors_path,
                                const char* vocab_path) {
  g_last_error.clear();
  try {
    auto* h = new vdb_colbert_t();
    h->m = std::make_unique<vdb::ColBert>(safetensors_path ? safetensors_path : "",
                                          vocab_path ? vocab_path : "");
    return h;
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

void vdb_colbert_free(vdb_colbert_t* model) { delete model; }

int vdb_colbert_dim(const vdb_colbert_t* model) {
  return (model && model->m) ? model->m->config().projection_dim : 0;
}

int vdb_colbert_encode(const vdb_colbert_t* model, const char* text, float* out,
                       size_t max_vecs) {
  g_last_error.clear();
  if (!model || !model->m || !text || !out) return -1;
  try {
    const auto mvs = model->m->encode(text);
    const size_t take = mvs.size() < max_vecs ? mvs.size() : max_vecs;
    const size_t dim = model->m->config().projection_dim;
    for (size_t i = 0; i < take; ++i)
      std::copy(mvs[i].begin(), mvs[i].end(), out + i * dim);
    return static_cast<int>(take);
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

// --- BM25 ------------------------------------------------------------------

struct vdb_bm25_s {
  vdb::Bm25Index b;
};

vdb_bm25_t* vdb_bm25_new(void) {
  g_last_error.clear();
  return new vdb_bm25_t();
}

void vdb_bm25_free(vdb_bm25_t* bm) { delete bm; }

int vdb_bm25_add(vdb_bm25_t* bm, size_t doc, const char* text) {
  g_last_error.clear();
  if (!bm || !text) return -1;
  try {
    bm->b.add_document(doc, text);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int vdb_bm25_search(const vdb_bm25_t* bm, const char* query, size_t k,
                    vdb_hit_t* out, size_t max_out) {
  g_last_error.clear();
  if (!bm || !query || !out) return -1;
  try {
    const auto hits = bm->b.search(query, k);
    const size_t n = hits.size() < max_out ? hits.size() : max_out;
    for (size_t i = 0; i < n; ++i) {
      out[i].doc = hits[i].first;
      out[i].score = hits[i].second;
    }
    return static_cast<int>(n);
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

}  // extern "C"