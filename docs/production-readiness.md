# Production readiness — gap analysis & roadmap

Assessment of `vdb` as of 2026-12-29, against the bar of a **commercial,
production-class multi-vector (ColBERT) database**. Goal on record:
**multi-vector production database by the new year** (2026-12-29 → 2027-01-01
window, phased as below).

## What already meets the bar

| area | state |
|---|---|
| Correctness culture | 86 tests; bitwise-equivalence proofs (packed == single, diff 0); brute-force oracle; ASan/UBSan path |
| Core library | zero third-party runtime deps; portable SIMD (NEON/AVX2/scalar); C++20 |
| Ingest throughput | ~380 docs/sec CPU-only ColBERT on Apple M4 (9.7× sequential baseline); experiment log in `colbert-indexing.md` |
| Search | exact MaxSim, parallel + SIMD, 17.6 ms/query @ 100k docs; deterministic tie-breaks |
| Persistence (partial) | multi-vector index binary save/load (`VDBMVX2`) |
| Differentiator | token-alignment view (late interaction made visible) in `vdb-gui` |
| License | MIT |

## Gap analysis (blocker order)

### 1. Data-platform fundamentals

- [x] **Mutation**: tombstone deletes + per-doc metadata + filtered search on
      `MultiVectorIndex` (`VDBMVX2`, V1-compatible) — done 2026-12-29 with 95
      C++ tests + 6 e2e tests.
- [ ] **Durability**: WAL + crash recovery; memory-mapped read-only segments
  for indexes larger than RAM; incremental append (today: rebuild-from-scratch
  save/load); backup/restore; compaction to reclaim tombstoned space.
- [ ] **Consistency**: consistent snapshots during concurrent writes;
  reader/writer isolation model; index format versioning + migration policy.
- [ ] **Multi-tenancy**: namespaces / collections / per-tenant isolation.
- [ ] **Metadata filtering**: library predicates (eq/ne/exists/missing/gte/
      lte, conjunction) + server filter clauses exist; still missing:
      index-level filtering pushdown and GUI filter UI.

### 2. Product surface

- [x] **Server**: stdlib-only HTTP REST (`python/vdbpy/server.py`) over the C
      ABI — /health, /search (incl. hybrid), /documents, DELETE, /index/save.
      Mutations serialized; searches lock-free. Auth intentionally deferred.
- [x] **Client SDK**: `python/vdbpy/client.py` (urllib, stdlib).
- [x] **Hybrid ranking**: BM25 (`src/bm25.cpp`, Okapi) + MaxSim, RRF fusion.
- [ ] More SDKs (JS/Go), gRPC variant, auth, rate limiting, metrics endpoints.

### 3. Scale

- [ ] ANN over token vectors: IVF/PQ or HNSW-over-tokens + MaxSim re-rank.
      Brute force is 18 ms @ 100k but ~2 s @ 10M — unusable past ~1M docs.
      (The index interface was designed for this swap: `search()` is
      implementation-agnostic, per-doc scoring independent.)
- [ ] Single-vector side: IVF-PQ / quantization next to HNSW.
- [ ] Ingest beyond ~380 docs/s: GPU/ANE inference path; distributed ingest.
- [ ] Recall@k / latency SLA tooling; published benchmark curves vs
      Qdrant / Milvus / Weaviate / pgvector.

### 4. Embedding lifecycle

- [ ] Index format records the **model version** that produced vectors;
      re-embed / migration pipeline.
- [ ] Embedding as a separable service (DB upgrade must not require
      re-downloading weights and re-encoding customer corpora).
- [ ] Update/delete semantics end-to-end: re-encode a changed doc in place
      (tombstone + re-add now exist at the index level; pipeline glue pending).

### 5. Ops & engineering rigor

- [ ] **CI**: none today (`.github/` absent). Needed: build+test+sanitizers
      on macOS (arm64) and Linux (x86_64 — the AVX2 path is currently
      untested on real x86 hardware), fuzzing (safetensors JSON parser,
      query paths), perf-regression gate, coverage.
- [ ] Metrics/telemetry, structured logging, config system.
- [ ] Packaging & distribution: brew formula / containers / signed releases.
- [ ] Security: input validation, query length limits, fuzzing, SBOM.

### 6. Legal / product due diligence

- [ ] Verify **model-weight licenses** for redistribution terms
      (colbertv2.0, GloVe); trademark check; support/pricing model; SLAs.

## Phased plan to "multi-vector production database"

| phase | window | contents |
|---|---|---|
| **P0** | now → New Year | item 1 (mutation + metadata + filtered search) **done**; item 2 (HTTP server + Python SDK + hybrid BM25/RRF) **done except auth**; next: tombstone compaction, CI skeleton (build+test+sanitizers, mac+linux) |
| **P1** | January | WAL + snapshots + mmap read path; model-version stamping in `VDBMVX2`; backup/restore |
| **P2** | February | auth + rate limiting + metrics on the server; more SDKs; gRPC variant |
| **P3** | Q1 | ANN over token vectors (IVF/HNSW-over-tokens + re-rank); int8/fp16 or Metal inference; benchmark suite vs competitors |

Each phase is independently shippable; P0–P1 are what make the current index
*safe* to point at real customer data (no lost writes, no stale-doc hazard,
filterable tenancy-lite).