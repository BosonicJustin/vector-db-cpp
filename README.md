# vdb — a vector database in C++

A small, dependency-light **vector database / approximate nearest neighbor
(ANN) search library** in modern C++20. It stores fixed-dimensional float
vectors and answers "which vectors are closest to this query?" quickly.

The implementation covers **Phases 0–2** of the project roadmap (SIMD distance
kernels, an exact flat index, and a full HNSW graph index), plus a custom
**TF-IDF embedder** and an interactive **CLI** on top of them. See "Current
status & roadmap" below for what is and isn't implemented yet.

## Features

- **Two index types**
  - `FlatIndex` — exact brute-force search (also used as the correctness oracle).
  - `HnswIndex` — Hierarchical Navigable Small World graph for high-recall
    approximate search (Malkov & Yashunin, 2016), including the neighbor
    selection heuristic and bidirectional pruning.
- **Three metrics** — L2 (squared Euclidean), inner product, and cosine.
- **SIMD distance kernels** — hand-written ARM NEON (AArch64) and AVX2+FMA
  (x86-64) paths with a portable scalar fallback and a scalar tail for
  leftover dimensions.
- **Cosine handled efficiently** — vectors are L2-normalized on insert so
  cosine similarity reduces to an inner product.
- **Custom TF-IDF embedder** — a dependency-free text→vector model built from
  hashed character n-grams with smoothed IDF and L2 normalization. Words that
  share substrings ("run"/"running") end up close under cosine similarity.
- **Interactive CLI** — `vdb-cli`: embed words, watch a live-updating table,
  and search for the closest matches from your terminal.
- **Removals** via tombstones with slot reuse (flat) / graph tombstones (HNSW).
- **Deterministic** — a fixed RNG seed reproduces identical graphs and results.
- **Tested** — GoogleTest suite (50 tests) validates SIMD vs. scalar, exact
  search vs. an independent brute-force reference, HNSW recall vs. ground
  truth, and TF-IDF behavior; everything passes under ASan + UBSan.

## Build

Requires CMake ≥ 3.20 and a C++20 compiler (clang / GCC / AppleClang).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Useful options:

| Option | Default | Meaning |
|--------|---------|---------|
| `VDB_BUILD_TESTS` | `ON` | Build the GoogleTest suite |
| `VDB_BUILD_TOOLS` | `ON` | Build the `vdb_eval` benchmark tool |
| `VDB_BUILD_EXAMPLES` | `ON` | Build the examples |
| `VDB_BUILD_CLI` | `ON` | Build the interactive `vdb-cli` |
| `VDB_SANITIZERS` | `OFF` | Build tests with ASan + UBSan |
| `VDB_NATIVE` | `ON` | Add `-march=native` for best local speed |

## Test

```bash
ctest --test-dir build --output-on-failure
# or run the binary directly:
./build/tests/vdb_tests
```

## Benchmark / recall sweep

```bash
./build/tools/vdb_eval --n 10000 --d 64 --queries 100 --k 10 --metric l2
```

This prints build times plus a recall@k / latency / QPS table as `ef_search`
varies — the classic recall-vs-speed trade-off curve.

## Interactive CLI

`vdb-cli` is a REPL for embedding words and searching them with the TF-IDF
embedder + exact index:

```bash
./build/cli/vdb-cli
```

```
vdb> /embed "running"
vdb> /embed "runner"
vdb> /embed "played"
vdb> /search "runing"        # misspelling still finds "running"

Top matches for "runing":
+---+----+---------+----------------------------+
| # | ID | WORD    | SIMILARITY                 |
+---+----+---------+----------------------------+
| 1 | 0  | running | 0.757 ###############..... |
| 2 | 1  | runner  | 0.184 ####................ |
| 3 | 2  | played  | 0.000 .................... |
+---+----+---------+----------------------------+
```

After every `/embed` the full table is reprinted with the new row highlighted.

Commands: `/embed <word>`, `/search <query>`, `/list`, `/count`, `/clear`,
`/help`, `/quit` (aliases: `/e`, `/s`, `/l`, `/q`, and a bare word is treated
as `/embed`). Quotes are optional.

Flags: `--dim N` (hashed vector dimension, default 1024), `--topk K` (results
to show, default 5), `--ngram-min` / `--ngram-max` (character n-gram range,
default 2–3), `--no-color`.

### How the TF-IDF embedder works

Each word is cleaned (lowercased, `[a-z0-9]` only), split into character
n-grams, and hashed into a fixed number of buckets (the *hashing trick*, so
vectors have a constant dimension). Each n-gram is weighted by TF-IDF:

```
idf(term)      = ln((1 + N) / (1 + df(term))) + 1     # smoothed, >= 1
weight(term,d) = tf(term, d) * idf(term)
vector         = L2-normalized bag of weights
```

Because IDF depends on corpus statistics, all vectors are recomputed whenever
the corpus changes, so common substrings are progressively down-weighted. The
resulting vectors are stored in the exact `FlatIndex` with the cosine metric.

## Usage

```cpp
#include "vdb/vdb.h"

vdb::CollectionConfig cfg;
cfg.dim = 128;
cfg.metric = vdb::Metric::kCosine;
cfg.index_type = vdb::IndexType::kHnsw;

auto collection = vdb::Collection::create(cfg).value();

std::vector<float> v(128);
collection->insert(/*id=*/1, v.data());

std::vector<float> query(128);
auto hits = collection->search(query.data(), /*k=*/10);
for (const auto& h : hits) {
  // h.id, h.distance  (smaller distance = closer)
}
```

See `examples/basic.cpp` for a complete runnable program.

## Project layout

```
include/vdb/     public headers (types, result, distance, indexes, collection, tfidf_embedder)
src/             implementation
cli/             vdb-cli interactive REPL
tests/           GoogleTest suite
tools/           vdb_eval recall/latency harness
examples/        usage example
```

## Current status & roadmap

Implemented and tested:

- [x] SIMD distance kernels (NEON / AVX2 / scalar) + consistency tests
- [x] Exact `FlatIndex` with removal + slot reuse
- [x] `HnswIndex` (build, search, removal, deterministic seeding)
- [x] `Collection` facade over both indexes
- [x] Custom TF-IDF embedder (hashed character n-grams)
- [x] Interactive `vdb-cli` (embed / search / live table)
- [x] Recall/latency evaluation tool

Not yet implemented (future phases):

- [ ] Persistence: write-ahead log, snapshots, memory-mapped segments
- [ ] Metadata filtering (pre-/post-filter predicates)
- [ ] Parallel index build and multi-threaded search tuning
- [ ] Quantization / compression (IVF, Product Quantization)
- [ ] Compaction to reclaim tombstoned slots
- [ ] Optional semantic (neural) embedder backend for the CLI

## License

MIT — see [LICENSE](LICENSE).