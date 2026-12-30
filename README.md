# vdb — a vector database in C++

A small, dependency-light **vector database / approximate nearest neighbor
(ANN) search library** in modern C++20. It stores fixed-dimensional float
vectors and answers "which vectors are closest to this query?" quickly.

The library covers the core roadmap — SIMD distance kernels, an exact flat
index, and a full HNSW graph index — plus **two embedders** (a custom TF-IDF
model and GloVe word embeddings), **three terminal tools**: an interactive
CLI (`vdb-cli`), a bulk ingest + search tool (`vdb-ingest`), and a full-screen
terminal UI (`vdb-ui`) — and a **fully custom C++ ColBERT multi-vector search
stack** (batched BERT inference + MaxSim index, built and searched from the
command line). Everything is pure C++ with **zero runtime dependencies**. See
"Current status & roadmap" below for details.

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
- **Two embedders** (both dependency-free):
  - **TF-IDF** — text→vector from hashed character n-grams with smoothed IDF
    and L2 normalization; words sharing substrings ("run"/"running") end up
    close under cosine.
  - **GloVe** — loads a pretrained `glove.6B` / word2vec text file and embeds
    a phrase as the mean of its in-vocabulary word vectors (semantic search).
- **ColBERT multi-vector retrieval** — a fully custom C++ inference engine for
  `colbertv2.0` (no ONNX Runtime, no Python): BERT forward pass, batched
  encoding tuned for Apple Silicon (~330 docs/sec), late-interaction MaxSim
  search, and a persisted multi-vector index. See
  [`docs/colbert-indexing.md`](docs/colbert-indexing.md).
- **Terminal tools**:
  - `vdb-cli` — REPL to embed words and search with a live-updating table.
  - `vdb-ingest` — bulk-load a phrase corpus and search it (embedder and index
    selectable at startup).
  - `vdb-ui` — full-screen interactive UI for live search / browse.
  - `vdb-genphrases` — generate a themed test corpus.
- **Graphical UI (`vdb-gui`)** — an elegant, game-style desktop app (Dear ImGui
  + GLFW + OpenGL) with a live search bar, a browsable database, and add/delete.
- **Removals** via tombstones with slot reuse (flat) / graph tombstones (HNSW).
- **Deterministic** — a fixed RNG seed reproduces identical graphs and results.
- **Tested** — GoogleTest suite (86 tests) validates SIMD vs. scalar, exact
  search vs. an independent brute-force reference, HNSW recall vs. ground
  truth, TF-IDF, GloVe inference, safetensors loading, WordPiece tokenization,
  the multi-vector index, ColBERT batched-vs-single equivalence, and UI
  rendering; everything passes under ASan + UBSan.

## Build

Requires CMake ≥ 3.20 and a C++20 compiler (clang / GCC / AppleClang). The
graphical UI (`vdb-gui`) additionally needs **GLFW** (e.g. `brew install glfw`)
and an OpenGL driver; if GLFW isn't found, the GUI target is skipped
automatically.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Useful options:

| Option | Default | Meaning |
|--------|---------|---------|
| `VDB_BUILD_TESTS` | `ON` | Build the GoogleTest suite |
| `VDB_BUILD_TOOLS` | `ON` | Build the tools (`vdb-eval`, `vdb-ingest`, `vdb-ui`, `vdb-genphrases`) |
| `VDB_BUILD_EXAMPLES` | `ON` | Build the examples |
| `VDB_BUILD_CLI` | `ON` | Build the interactive `vdb-cli` |
| `VDB_BUILD_GUI` | `ON` | Build the graphical `vdb-gui` (needs GLFW + OpenGL) |
| `VDB_SANITIZERS` | `OFF` | Build tests with ASan + UBSan |
| `VDB_NATIVE` | `ON` | Add `-march=native` for best local speed |

## Test

```bash
ctest --test-dir build --output-on-failure
# or run the binary directly:
./build/tests/vdb_tests
```

## Embedding models

The search tools turn text into vectors with one of two embedders:

- **TF-IDF** — built in, no download, no model file. Used by `vdb-cli`.
- **GloVe** — a pretrained static word-embedding model. `vdb-ingest` and
  `vdb-ui` use it by default for semantic search. The model file is **not**
  committed (it's 163 MB); download it once:

  ```bash
  mkdir -p models
  curl -L -o models/glove.6B.50d.txt \
    https://huggingface.co/datasets/antokun/glove.6B.50d/resolve/main/glove.6B.50d.txt
  ```

  Tools look for it at `models/glove.6B.50d.txt` by default; override with
  `--model PATH`. Any GloVe / word2vec-format text file works (each line is
  `word v1 v2 … vD`).

## Benchmark / recall sweep

```bash
./build/tools/vdb_eval --n 10000 --d 64 --queries 100 --k 10 --metric l2
```

This prints build times plus a recall@k / latency / QPS table as `ef_search`
varies — the classic recall-vs-speed trade-off curve.

## Interactive CLI (`vdb-cli`)

A REPL for embedding words and searching them with the TF-IDF embedder + exact
index:

```bash
./build/cli/vdb-cli
```

```
vdb> /embed "running"
vdb> /embed "runner"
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

## Bulk ingest + search (`vdb-ingest`)

Load a phrase corpus, embed it (GloVe or TF-IDF), index it (HNSW or flat), and
search — interactively or one-shot. The embedder and index are chosen at
startup:

```bash
# Generate a 1000-phrase test corpus, then search it with GloVe + HNSW:
./build/tools/vdb-genphrases --count 1000 --out data/phrases_1k.txt
./build/tools/vdb-ingest --input data/phrases_1k.txt --query "travel and adventure"
```

Flags: `--embedder glove|tfidf`, `--model PATH`, `--hnsw` / `--no-hnsw`,
`--topk K`, `--dim N` (TF-IDF), and `--query "…"` for a one-shot search (omit
it for an interactive REPL).

## Terminal UI (`vdb-ui`)

A full-screen, dependency-free UI (raw ANSI — no ncurses) over the same
database: live search-as-you-type, a browse mode, and similarity bars.

```bash
./build/tools/vdb-ui                       # interactive (needs a terminal)
./build/tools/vdb-ui --smoke --no-color    # render one frame to stdout
```

Keys: **type** = live search · **Tab** = browse all · **Up/Down** = select /
scroll · **Backspace** = edit · **Esc** or **Ctrl-C** = quit.

```
 vdb-ui   1000 phrases  ·  glove 50d  ·  hnsw
 Results for "ocean ecosystem"
    1. ###########. 0.905  weather habitat ecosystem
    2. ###########. 0.890  ocean conservation forest
    3. ###########. 0.887  forest ecosystem
 Search: ocean ecosystem█
```

## Graphical UI (`vdb-gui`)

An elegant, game-style **desktop GUI** built with Dear ImGui (immediate-mode —
the same tech game interfaces use) + GLFW + OpenGL. ImGui is vendored under
`third_party/imgui` (MIT), so the only external dependency is GLFW.

```bash
# Point it at any .txt corpus (one phrase per line) before launching:
./build/gui/vdb-gui --corpus data/phrases_1k.txt
```

- **Search bar** with live, ranked results (similarity bars) as you type.
- **Database panel** — browse everything, click to select, **Add** new items,
  **Delete** the selected one.
- Dark theme with a teal accent; the header shows live stats.

Flags: `--corpus FILE`, `--model PATH`, `--embedder glove|tfidf`,
`--hnsw` / `--no-hnsw`, `--topk K`. Add `--colbert --index PATH` for the
multi-vector (ColBERT) mode described below.

## ColBERT multi-vector search (custom C++ inference engine)

A second retrieval stack: **ColBERT** (`colbert-ir/colbertv2.0`) encodes each
document into *many* 128-d token vectors, and queries match via **late
interaction** (MaxSim) instead of a single pooled vector — much stronger for
keyword-sensitive queries. The inference engine is pure C++: safetensors
weight loader, WordPiece tokenizer, batched BERT forward (Accelerate GEMMs),
thread-pool encoding, and a persisted multi-vector index.

Download the model once (~420 MB):

```bash
mkdir -p models/colbertv2
curl -L -o models/colbertv2/model.safetensors \
  https://huggingface.co/colbert-ir/colbertv2.0/resolve/main/model.safetensors
curl -L -o models/colbertv2/vocab.txt \
  https://huggingface.co/colbert-ir/colbertv2.0/resolve/main/vocab.txt
```

**Build an index** (no UI — just encodes the corpus, shows live progress +
throughput, and saves it):

```bash
./build/tools/vdb-build-index --corpus data/text_100k.txt \
    --out data/colbert.idx --batch 256 --threads 8
```

**Search it** (loads the saved index; no rebuild):

```bash
./build/tools/vdb-search --index data/colbert.idx --corpus data/text_100k.txt
```

**Or explore it graphically** — `vdb-gui --colbert` opens a desktop UI with
async MaxSim search (~18 ms/query on 100k docs) and a token-alignment view
that shows, per query token, which document token matched best:

```bash
./build/gui/vdb-gui --colbert --index data/colbert.idx --corpus data/text_100k.txt
```

Throughput tuning (batch size, thread count, sequence packing, length
bucketing) and the full experiment log — what worked and what didn't — live in
[`docs/colbert-indexing.md`](docs/colbert-indexing.md). On an Apple M4 the
pipeline peaks at **~380 docs/sec** (≈4.4 min for 100k docs, 9.7× the
sequential baseline) using FFD sequence packing with block-diagonal
attention — packed vectors are bit-identical to single-doc encoding.

## HTTP server & Python SDK

The C++ core exposes a C ABI (`include/vdb/vdb_capi.h`) and builds as a
shared library; the `python/` package binds it with **ctypes (stdlib only)**
and ships a REST server and a thin client SDK — no third-party dependencies
on either side.

```bash
cmake --build build --target vdb_shared

# serve the pre-built index (searches happen in C++, ~18 ms/query on 100k)
PYTHONPATH=python python3 -m vdbpy.server \
    --index data/colbert.idx --corpus data/text_100k.txt --port 8377
```

```bash
curl -s localhost:8377/search -d '{"query":"ocean coral reef","k":5}'
curl -s localhost:8377/search -d '{"query":"ocean","k":5,"hybrid":true}'   # BM25 + MaxSim (RRF)
curl -s localhost:8377/documents -d '{"text":"...","meta":{"tier":"gold"}}'
curl -s -X DELETE localhost:8377/documents/42
```

```python
from vdbpy.client import VdbClient
c = VdbClient(port=8377)
c.search("ocean coral", k=5, filter=[["tier", "gold", "eq"]])
c.add("the ocean current shapes the coral reef", meta={"tier": "gold"})
```

Hybrid search fuses lexical **BM25** (`src/bm25.cpp`, Okapi k1/b) with
multi-vector MaxSim via reciprocal-rank fusion. Tombstone deletes and
per-document metadata filtering are end-to-end features (index format
`VDBMVX2`, backward-compatible with `VDBMVX1`). E2E suite:
`python3 python/tests/test_e2e.py` (6 tests).

## Test data (`vdb-genphrases`)

```bash
./build/tools/vdb-genphrases --count 1000 --out data/phrases_1k.txt --seed 42
```

Generates `N` themed phrases (tech, nature, food, science, …) so they cluster
by topic — handy for exercising similarity search.

## Usage (library)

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
include/vdb/   public headers (types, result, distance, indexes, collection,
               tfidf_embedder, word_embeddings, colbert, multi_vector_index,
               safetensors, bert_tokenizer, ui_render)
src/           implementation
cli/           vdb-cli interactive REPL
gui/           vdb-gui graphical UI (Dear ImGui + GLFW + OpenGL)
tools/         vdb-ingest, vdb-ui, vdb-eval, vdb-genphrases, vdb-gentext,
               vdb-colbert-encode, vdb-encode-corpus, vdb-build-index, vdb-search
python/        vdbpy — ctypes bindings, HTTP server, client SDK (stdlib only)
docs/          colbert-indexing.md — pipeline + performance experiment log
               production-readiness.md — gap analysis + roadmap to production
third_party/   vendored dependencies (Dear ImGui, MIT)
tests/         GoogleTest suite
examples/      usage example
data/          sample phrase corpus
models/        (downloaded) GloVe + ColBERT models — gitignored
```

## Current status & roadmap

Implemented and tested:

- [x] SIMD distance kernels (NEON / AVX2 / scalar) + consistency tests
- [x] Exact `FlatIndex` with removal + slot reuse
- [x] `HnswIndex` (build, search, removal, deterministic seeding)
- [x] `Collection` facade over both indexes
- [x] Custom TF-IDF embedder (hashed character n-grams)
- [x] GloVe / word2vec embedder (file parsing + sentence inference)
- [x] `vdb-cli` (TF-IDF REPL), `vdb-ingest` (bulk search), `vdb-ui` (full-screen UI)
- [x] `vdb-gui` — graphical desktop UI (Dear ImGui + GLFW + OpenGL)
- [x] `vdb-genphrases` test-data generator + `vdb-eval` benchmark
- [x] Custom C++ ColBERT engine — safetensors loader, WordPiece tokenizer,
      batched BERT forward, MaxSim multi-vector index, `vdb-build-index` +
      `vdb-search` (see `docs/colbert-indexing.md`)
- [x] FFD sequence packing + block-diagonal attention (bit-identical output,
      ~380 docs/sec peak)
- [x] Tombstone deletes, per-doc metadata, filtered search (`VDBMVX2`)
- [x] BM25 + MaxSim hybrid ranking (reciprocal-rank fusion)
- [x] C ABI + shared library + Python SDK (`python/vdbpy`) + HTTP server
      (auth intentionally deferred — see `docs/production-readiness.md`)

Not yet implemented (future phases):

- [ ] Persistence: write-ahead log, snapshots, memory-mapped segments
      (multi-vector index save/load is done; WAL/snapshots are not)
- [ ] Metadata filtering (pre-/post-filter predicates)
- [ ] Parallel index build and multi-threaded search tuning
      (encoding is parallel + tuned; MaxSim search is now parallel + SIMD —
      ~18 ms/query on 100k docs; ANN/pruned search still open)
- [ ] Quantization / compression (IVF, Product Quantization; int8 ColBERT
      weights are the next throughput lever)
- [ ] Compaction to reclaim tombstoned slots

## License

MIT — see [LICENSE](LICENSE).