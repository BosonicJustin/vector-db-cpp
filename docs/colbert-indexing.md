# ColBERT indexing — pipeline, commands & performance log

This document describes the ColBERT multi-vector indexing pipeline, the
standalone build/search commands, and — in detail — **every throughput
experiment that was run, what worked, and what didn't**, with the measured
numbers. All numbers below are real outputs from `vdb-encode-corpus` /
`vdb-build-index` on this machine unless marked otherwise.

## The pipeline

```
corpus (.txt, one doc per line)
  │
  ├─ 1. length bucketing        sort docs by word count so each batch pads
  │                             to a near-uniform length (kills padding waste)
  ├─ 2. batched BERT forward    ColBert::encode_batch — padded batch, attention
  │                             mask, per-(b,h) strided GEMMs, 128-d projections
  ├─ 3. thread pool             N workers pull batches off a shared atomic counter
  │                             (each batch is independent → near-linear scaling)
  └─ 4. MultiVectorIndex        flat float buffer + per-doc (offset, count) ranges
                                → saved to disk (VDBMVX1 format)

query → ColBert::encode(query) → multi-vector MaxSim search over the index
```

Model: `colbert-ir/colbertv2.0` (BERT-base: 768 hidden, 12 layers, 12 heads,
3072 FFN, vocab 30522), loaded from safetensors by the custom C++ engine —
no ONNX Runtime, no Python. Forward pass is post-LN BERT with erf-GELU and
Accelerate `cblas_sgemm` (system framework; scalar fallback otherwise).

## Commands

### Build an index (no UI, no search — just build & save)

```bash
./build/tools/vdb-build-index \
    --corpus data/text_100k.txt \
    --out     data/colbert.idx
```

The defaults are the measured peak config (sequence packing on, bucketing
auto-off, batch 256, threads = all cores); pass `--pack 0` for the older
padded-batch path, or override `--batch` / `--threads` to sweep.

Flags:

| flag | default | meaning |
|---|---|---|
| `--corpus F` | `data/text_100k.txt` | input text, one doc per line |
| `--model P` | `models/colbertv2/model.safetensors` | ColBERT weights |
| `--vocab P` | `models/colbertv2/vocab.txt` | WordPiece vocab |
| `--out PATH` | `data/colbert.idx` | where to write the index |
| `--limit N` | 0 (all) | only encode the first N docs |
| `--batch B` | 256 | docs per batched forward (measured optimum) |
| `--threads T` | hw concurrency | worker threads (measured optimum ≈ 8) |
| `--pack L` | 180 | sequence-packing length (FFD); 0 = padded-batch path |
| `--bucket 0\|1` | auto | length bucketing; auto-**off** when packing (FFD prefers mixed lengths) |

Shows a live progress bar with percent, doc count, **docs/sec** and ETA, then
a summary (encode time, throughput, token-vector count, index file size).

### Search the index (the "started database" side)

```bash
./build/tools/vdb-search --index data/colbert.idx --corpus data/text_100k.txt
```

Loads the saved index (no rebuild), then a REPL: type a query, get top-k
documents ranked by ColBERT **MaxSim** (late interaction: max over query-token
vectors of the dot product with each document-token vector, summed over query
tokens). `--corpus` is only used to map doc ids back to text for display.

### Index file format

Binary, magic `VDBMVX1`: header (dim, doc count, token count) → per-doc
(offset, count) arrays → flat `float32` token-vector buffer. Dimension is
stored in the file, so `load()` needs no external config. ~9.9 KB per doc at
~19 token vectors × 128 dims × 4 bytes.

---

## Performance log (Apple M4, 10 cores = 4P + 6E, 24 GB RAM)

Corpus: `data/text_100k.txt` — 100k docs, 6–55 words (mean 15.9, median 13).
Avg ≈ 19.2 content tokens/doc after WordPiece tokenization. Regenerate it any
time with `./build/tools/vdb-gentext` (defaults: 100k docs, seed 7).

### Experiment 0 — baseline: sequential, one doc at a time

`vdb-encode-corpus`, 500 docs, single thread, batch size 1:

```
throughput: 39.1 docs/sec   →  ~42.6 min per 100k docs
```

### Experiment 1 — multithreaded single-doc encoding

Same workload, N independent single-doc forwards on a thread pool:

| threads | docs/sec |
|---|---|
| 1 | 39.1 |
| 2 | 66 (saturates) |
| 4+ | ~66 (no further gain) |

**Verdict: works, but caps at ~1.7×.** Single-doc forwards are too small to
keep all cores fed — per-call overhead (weight streaming starts, kernel
launches) dominates. Batching is required to amortize.

### Experiment 2 — batched forward pass (`encode_batch`)

Real batched BERT: pad to batch max, attention mask (pad keys → −1e30),
per-(b,h) strided GEMMs for attention, big GEMMs for projections/FFN.
4000-doc sweep, **no bucketing** (random batches):

| batch | threads | docs/sec | note |
|---|---|---|---|
| 256 | 1 | 95.3 | |
| 512 | 1 | 102.3 | |
| 1024 | 1 | 106.2 | batch gains saturate |
| 256 | 4 | 129.3 | |
| **256** | **8** | **129.5** | best pre-bucketing |
| 512 | 4 | 112.8 | |
| 512 | 8 | 120.5 | |
| 128 | 10 | 125.1 | |
| 256 | 10 | 118.9 | **regression** — oversubscription |

**Verdict: batching gives 3.3× over baseline.** Two lessons:
1. More threads is *not* monotonically better — 10 workers regress because
   Accelerate's `cblas_sgemm` spawns its own libdispatch worker threads;
   worker threads × BLAS threads oversubscribe the 10 physical cores.
2. Batch size saturates around 256–512 at 1 thread (weights amortize, but
   memory traffic and cache pressure grow).

### Experiment 3 — padding analysis (the hidden 70%)

With random batching, every batch pads to its *maximum* length. Corpus stats:

```
min=6  median=13  mean=15.9  p95=39  max=55
```

A random batch of 256 docs pads to ~55 words, while the mean is ~16 →
**~60–70% of every GEMM row is padding** the model computes and throws away.
A `sample` profile (`/usr/bin/sample`, 1 ms interval) confirmed the hot path
is `encode_batch` + `expf` (softmax/GELU) on the main thread with Accelerate
libdispatch workers running the GEMMs — i.e. compute-bound on padded rows.

### Experiment 4 — length bucketing (the big win)

Sort docs by word count before batching → each batch is near-uniform length.
6000 docs, batch=256, threads=8, everything else identical:

```
bucket OFF:  136.5 docs/sec   (~12.2 min / 100k)
bucket ON:   319.5 docs/sec   (~5.2 min / 100k)     → 2.34× speedup
```

**Verdict: biggest single win after batching.** It reclaims the padding
compute exactly as predicted. Combined with Experiment 2: **8.2× over the
39 docs/sec baseline.**

### Experiment 5 — re-tuning batch/threads *with* bucketing on

8000 docs:

| batch | threads | docs/sec |
|---|---|---|
| **256** | **8** | **332.0** ← peak |
| 512 | 6 | 320.2 |
| 512 | 8 | 299.4 |
| 1024 | 4 | 271.7 |
| 1024 | 8 | 228.1 |
| 2048 | 4 | 183.2 |

**Verdict:** the optimum stays at batch≈256. Larger batches *hurt* once
padding is gone: fewer, fatter batches = fewer units for the thread pool to
pull = worse load balance across the 4P+6E cores (and the last batch becomes
a long tail). Bucketing shifts the balance point but not the shape.

### Experiment 6 — Accelerate thread control (`VECLIB_MAXIMUM_THREADS`)

Hypothesis: since each worker's `cblas_sgemm` spawns internal BLAS threads,
pinning BLAS to 1 thread per call (`VECLIB_MAXIMUM_THREADS=1`) and varying
the worker-thread count might map cleanly onto the 4P+6E cores. 8000 docs,
bucketed, batch=256:

| config | docs/sec |
|---|---|
| batch=256 th=8 (reference, Exp 5) | **332.0** |
| VECLIB_MAXIMUM_THREADS=1, th=8 | 305.8 |
| VECLIB_MAXIMUM_THREADS=1, th=10 | 301.4 |
| VECLIB_MAXIMUM_THREADS=1, th=6 | 297.3 |

**Verdict: rejected — 8–11% *slower*.** Accelerate's internal libdispatch
pool schedules the hybrid cores better than one-BLAS-thread-per-worker can.
Do **not** set `VECLIB_MAXIMUM_THREADS`; the default (BLAS free to use its
own pool) wins. (Remaining configs — th=4, batch 128/192 — were lost when
`build/` was deleted mid-sweep; the trend was already decisive.)

### Experiment 7 — sequence packing (slice docs, mask attention)

The trick: instead of padding every doc to the batch max, concatenate docs
into full-length sequences (`pack_len`), separated by their `[CLS]…[SEP]`
boundaries, with a **block-diagonal attention mask** so each doc attends only
to its own tokens. Implemented as `ColBert::encode_batch_packed(texts,
pack_len)`:

- blocks = whole doc sequences with **block-local position ids** → the packed
  result is *bit-identical* to single-doc encoding (verified: max diff = 0);
- attention runs as per-(pack, block, head) `len×len` GEMMs — mathematically
  the masked full attention, without computing the masked-out blocks;
- blocks are bin-packed **first-fit-decreasing** by length.

8000 docs, threads=8:

| config | docs/sec |
|---|---|
| padded path + bucketing (Exp 5 peak) | 324 |
| greedy in-order packing, pack=180 | 320 |
| FFD packing + bucketing, pack=180 | 342–354 |
| **FFD packing, bucketing OFF, pack=180** | **374–382** ← new peak |

Two lessons:

1. **Greedy in-order packing leaves a ~25-row tail per pack** with mixed
   lengths — the tail cancels the padding savings. FFD bin packing fills
   packs to ~99%.
2. **Bucketing becomes counterproductive under packing**: uniform-length
   batches give the packer nothing to mix (uniform 21-token blocks → ~7-row
   tails), while mixed lengths let FFD fill packs perfectly. Packing
   *subsumes* bucketing; `vdb-build-index` auto-disables bucketing when
   `--pack > 0`.

Sweeps around the new peak: batch 512 (370) / 1024 (361) worse; pack 256
(357) / 320 (370) worse; threads 6 (373) ties, 10 (361) regresses.
(Measurement hygiene: one early pack=0 reference read 228 — a system process
(`BTLEServer`, ~99% of one core) was stealing a core. All comparisons here
used interleaved rounds.)

### What worked / what didn't — summary

| idea | result | verdict |
|---|---|---|
| Multithread single-doc forwards | 39 → 66 docs/sec | works, caps at 2 threads |
| Batched forward (encode_batch) | → 129.5 docs/sec | **works (3.3×)** |
| Batch ≥ 512 with 1 thread | ≤ 106 docs/sec | doesn't pay — saturates |
| > 8 worker threads (pre-fix) | 118.9 < 129.5 | **regression** — BLAS oversubscription |
| Length bucketing | 136 → 319 docs/sec | **works (2.34×) — biggest win** |
| Batch ≥ 512 with bucketing | ≤ 320 docs/sec | doesn't pay — load-balance loss |
| `VECLIB_MAXIMUM_THREADS=1` (pin BLAS) | 297–306 < 332 | doesn't pay — Accelerate's own pool wins |
| threads=8, batch=256 | **332 docs/sec** | Exp-5 peak (padded path) |
| Sequence packing, greedy in-order | 320 < 324 | doesn't pay — pack tails eat the gain |
| Sequence packing (FFD), bucketing off | **374–382 docs/sec** | **works — +14% over Exp 5; new peak** |

### Current peak

```
pack=180 (FFD sequence packing), bucketing OFF, batch=256, threads=8
  →  ~380 docs/sec   (vdb-build-index defaults)
100k docs  →  ~4.4 min   (vs ~42.6 min sequential baseline = 9.7×)
index size →  ~985 MB float32  (1.93M token vectors × 128 dims)
```

Packed encoding is bit-identical to single-doc encoding (max diff = 0), so
indices built with packing are interchangeable with the padded path.

### Search speed

MaxSim search over the 100k index is **parallel** (per-document scoring is
independent — the headroom contract paying off) **and SIMD** (the dispatched
`vdb::distance::dot` kernel). Measured with `vdb-search` on the 945 MB index:

```
Top 5 matches for "ocean current coral reef"  (17.6 ms over 100000 docs)
```

(~60× faster than the original scalar single-threaded scan; results are
bit-identical to the sequential path — verified by the
`MultiVectorIndex.ParallelSearchMatchesSequential` test.)

### Graphical UI

`vdb-gui --colbert` opens a desktop UI over the pre-built index:

```bash
./build/gui/vdb-gui --colbert --index data/colbert.idx --corpus data/text_100k.txt
```

- Search bar (Enter) → async MaxSim search off the UI thread (the window
  never freezes; ~18 ms per query on 100k docs).
- Click a result → **token-alignment view**: for every query token, its
  best-matching document token and similarity — the multi-vector
  representation made visible (late interaction, literally).
- Header shows live index stats (docs, token vectors, dim).

## Correctness guarantees

Batching must not change results — verified, not assumed:

- batch-of-1 vs single-doc forward: **max abs diff = 0** (bitwise identical)
- padded batch (mixed lengths) vs single forwards: **max abs diff = 1.13e-06**
  (float32 reduction-order noise only)
- Test suite: **86 tests** (`ctest`), including 4 env-gated ColBert tests
  (`VDB_COLBERT_MODEL`, `VDB_COLBERT_VOCAB`): batch-of-1 == single (diff 0),
  padded batch == single (1.13e-06), packed == single (diff 0, bitwise), and
  packed == padded-batch (1.13e-06).
- Scores are raw dot products (ColBERT convention — token vectors are *not*
  L2-normalized); MaxSim = max over doc tokens, summed over query tokens.

## Roadmap — remaining speed levers (ranked by expected value)

1. **Weight quantization (int8/fp16)** — the forward streams ~418 MB of
   weights per batch; int8 halves that traffic. Interface is ready
   (`encode_batch` is implementation-agnostic); needs a quantized GEMM path.
2. **Fused element-wise ops** — mask+softmax, residual+LayerNorm, GELU are
   separate memory-bound passes over [N, 768]/[N, 3072] tensors today.
3. **Thread pinning / QoS** — steer libdispatch workers toward the 4 P-cores
   (`thread_policy_set`), may beat the raw 8-thread number on the hybrid layout.
4. **Batched attention across heads** — per-(b,h) small GEMMs are ~0.5% of
   total FLOPs at these sequence lengths, and packed block attention already
   avoids all masked-out work. Not worth it. Deprioritized.

Why the ceiling is near: element-wise passes (softmax/GELU/LayerNorm) move
~2 GB/s against ~120 GB/s of bandwidth, attention is <1% of FLOPs, padding
is now ~1% (FFD packing), and Accelerate exposes no int8/fp16 CPU GEMM to
cut the 418 MB weight stream. The remaining gap to peak fp32 throughput is
in Accelerate's own sgemm blocking at these shapes, not in our code.

The headroom contract is kept: `encode_batch` (pipeline ↔ engine), `search()`
(storage ↔ query), and per-doc scoring independence mean quantization,
pruning, or a different scheduler drop in without interface changes.