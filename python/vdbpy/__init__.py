"""vdbpy — Python bindings + server + SDK for the vdb vector database.

The heavy lifting lives in the C++ core (see the repo root); this package
loads it through a thin C ABI (include/vdb/vdb_capi.h) via ctypes — stdlib
only, no third-party dependencies on either side.

Modules:
    vdbpy          — ctypes bindings (ColBert, MvIndex, Bm25)
    vdbpy.server   — HTTP REST surface over the same C++ core
    vdbpy.client   — thin SDK client for the server

Find the shared library via $VDB_LIB or the usual build directories:
    build/libvdb.dylib / build/libvdb.so
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

__all__ = [
    "VdbError",
    "ColBert",
    "MvIndex",
    "Bm25",
    "rrf_fuse",
    "OP_EQ",
    "OP_NE",
    "OP_EXISTS",
    "OP_MISSING",
    "OP_GTE",
    "OP_LTE",
]

# Filter clause ops (must match vdb_capi.h).
OP_EQ, OP_NE, OP_EXISTS, OP_MISSING, OP_GTE, OP_LTE = 0, 1, 2, 3, 4, 5

_OP_BY_NAME = {
    "eq": OP_EQ, "ne": OP_NE, "exists": OP_EXISTS,
    "missing": OP_MISSING, "gte": OP_GTE, "lte": OP_LTE,
}


class VdbError(RuntimeError):
    """Raised when a C ABI call fails (message from vdb_last_error)."""


def _find_lib() -> str:
    env = os.environ.get("VDB_LIB")
    cands = [Path(env)] if env else []
    here = Path(__file__).resolve()
    roots = [here.parents[2], here.parents[1], Path.cwd()]
    for root in roots:
        for name in ("libvdb.dylib", "libvdb.so", "vdb.dll"):
            cands.append(root / "build" / name)
            cands.append(root / "build" / "Release" / name)
    for c in cands:
        if c.exists():
            return str(c)
    raise VdbError(
        "libvdb shared library not found; build it (cmake --build build "
        "--target vdb_shared) or set VDB_LIB=/path/to/libvdb.dylib"
    )


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(_find_lib())
    lib.vdb_last_error.restype = ctypes.c_char_p

    lib.vdb_index_load.restype = ctypes.c_void_p
    lib.vdb_index_load.argtypes = [ctypes.c_char_p]
    lib.vdb_index_free.argtypes = [ctypes.c_void_p]
    lib.vdb_index_save.restype = ctypes.c_int
    lib.vdb_index_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.vdb_index_dim.restype = ctypes.c_size_t
    lib.vdb_index_dim.argtypes = [ctypes.c_void_p]
    lib.vdb_index_num_docs.restype = ctypes.c_size_t
    lib.vdb_index_num_docs.argtypes = [ctypes.c_void_p]
    lib.vdb_index_num_alive.restype = ctypes.c_size_t
    lib.vdb_index_num_alive.argtypes = [ctypes.c_void_p]
    lib.vdb_index_is_alive.restype = ctypes.c_int
    lib.vdb_index_is_alive.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.vdb_index_add.restype = ctypes.c_int
    lib.vdb_index_add.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                  ctypes.c_size_t]
    lib.vdb_index_set_meta.restype = ctypes.c_int
    lib.vdb_index_set_meta.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                       ctypes.c_char_p, ctypes.c_char_p]
    lib.vdb_index_remove.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.vdb_index_get_meta_json.restype = ctypes.c_int
    lib.vdb_index_get_meta_json.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                            ctypes.c_char_p, ctypes.c_size_t]
    lib.vdb_index_get_doc.restype = ctypes.c_int
    lib.vdb_index_get_doc.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                      ctypes.POINTER(ctypes.c_float),
                                      ctypes.c_size_t]
    lib.vdb_index_search.restype = ctypes.c_int
    lib.vdb_index_search.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_int), ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t]

    lib.vdb_colbert_load.restype = ctypes.c_void_p
    lib.vdb_colbert_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.vdb_colbert_free.argtypes = [ctypes.c_void_p]
    lib.vdb_colbert_dim.restype = ctypes.c_int
    lib.vdb_colbert_dim.argtypes = [ctypes.c_void_p]
    lib.vdb_colbert_encode.restype = ctypes.c_int
    lib.vdb_colbert_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                       ctypes.POINTER(ctypes.c_float),
                                       ctypes.c_size_t]

    lib.vdb_bm25_new.restype = ctypes.c_void_p
    lib.vdb_bm25_free.argtypes = [ctypes.c_void_p]
    lib.vdb_bm25_add.restype = ctypes.c_int
    lib.vdb_bm25_add.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                 ctypes.c_char_p]
    lib.vdb_bm25_search.restype = ctypes.c_int
    lib.vdb_bm25_search.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                    ctypes.c_size_t, ctypes.c_void_p,
                                    ctypes.c_size_t]
    return lib


_LIB = _load_lib()


def _check(rc: int) -> None:
    if rc < 0:
        raise VdbError(_LIB.vdb_last_error().decode("utf-8", "replace"))


class _Hit(ctypes.Structure):
    _fields_ = [("doc", ctypes.c_ulong), ("score", ctypes.c_float)]


class ColBert:
    """The custom C++ ColBERT encoder (multi-vector query encoding)."""

    def __init__(self, safetensors: str, vocab: str):
        self._h = _LIB.vdb_colbert_load(safetensors.encode(), vocab.encode())
        if not self._h:
            raise VdbError(_LIB.vdb_last_error().decode("utf-8", "replace"))

    @property
    def dim(self) -> int:
        return _LIB.vdb_colbert_dim(self._h)

    def encode(self, text: str, max_vecs: int = 512):
        buf = (ctypes.c_float * (max_vecs * self.dim))()
        n = _LIB.vdb_colbert_encode(self._h, text.encode(), buf, max_vecs)
        _check(n)
        d = self.dim
        return [list(buf[i * d:(i + 1) * d]) for i in range(n)]

    def close(self):
        if getattr(self, "_h", None):
            _LIB.vdb_colbert_free(self._h)
            self._h = None

    def __del__(self):
        self.close()


class MvIndex:
    """Multi-vector (ColBERT) index: tombstone deletes, metadata, filtering."""

    def __init__(self, handle):
        self._h = handle

    @classmethod
    def load(cls, path: str) -> "MvIndex":
        h = _LIB.vdb_index_load(path.encode())
        if not h:
            raise VdbError(_LIB.vdb_last_error().decode("utf-8", "replace"))
        return cls(h)

    @property
    def dim(self) -> int:
        return _LIB.vdb_index_dim(self._h)

    @property
    def num_docs(self) -> int:
        return _LIB.vdb_index_num_docs(self._h)

    @property
    def num_alive(self) -> int:
        return _LIB.vdb_index_num_alive(self._h)

    def is_alive(self, doc: int) -> bool:
        return bool(_LIB.vdb_index_is_alive(self._h, doc))

    def add(self, vectors) -> int:
        """Append a document from a list of vectors; returns its doc id."""
        flat = (ctypes.c_float * (len(vectors) * self.dim))()
        i = 0
        for v in vectors:
            flat[i:i + self.dim] = (ctypes.c_float * self.dim)(*v)
            i += self.dim
        _check(_LIB.vdb_index_add(self._h, flat, len(vectors)))
        return _LIB.vdb_index_num_docs(self._h) - 1

    def set_meta(self, doc: int, key: str, value: str) -> None:
        _check(_LIB.vdb_index_set_meta(self._h, doc, key.encode(), value.encode()))

    def remove(self, doc: int) -> None:
        _LIB.vdb_index_remove(self._h, doc)

    def get_meta(self, doc: int) -> dict:
        buf = ctypes.create_string_buffer(4096)
        _check(_LIB.vdb_index_get_meta_json(self._h, doc, buf, len(buf)))
        return json.loads(buf.value.decode())

    def get_doc(self, doc: int, max_vecs: int = 4096):
        buf = (ctypes.c_float * (max_vecs * self.dim))()
        n = _LIB.vdb_index_get_doc(self._h, doc, buf, max_vecs)
        _check(n)
        d = self.dim
        return [list(buf[i * d:(i + 1) * d]) for i in range(n)]

    def search(self, query_vectors, k: int = 10, filter=None):
        """MaxSim top-k. `filter` is a list of (key, value, op) tuples."""
        d = self.dim
        flat = (ctypes.c_float * (len(query_vectors) * d))()
        i = 0
        for v in query_vectors:
            flat[i:i + d] = (ctypes.c_float * d)(*v)
            i += d
        keys = values = ops = None
        n = 0
        if filter:
            n = len(filter)
            Keys = ctypes.c_char_p * n
            keys = Keys(*[f[0].encode() for f in filter])
            values = Keys(*[str(f[1]).encode() for f in filter])
            Ops = ctypes.c_int * n
            ops = Ops(*[_OP_BY_NAME[f[2]] for f in filter])
        out = (_Hit * max(k, 1))()
        rc = _LIB.vdb_index_search(self._h, flat, len(query_vectors), k,
                                   keys, values, ops, n, out, k)
        _check(rc)
        return [(out[i].doc, out[i].score) for i in range(rc)]

    def save(self, path: str) -> None:
        _check(_LIB.vdb_index_save(self._h, path.encode()))

    def close(self):
        if getattr(self, "_h", None):
            _LIB.vdb_index_free(self._h)
            self._h = None

    def __del__(self):
        self.close()


class Bm25:
    """Lexical BM25 index (the lexical half of hybrid search)."""

    def __init__(self):
        self._h = _LIB.vdb_bm25_new()
        if not self._h:
            raise VdbError(_LIB.vdb_last_error().decode("utf-8", "replace"))

    def add(self, doc: int, text: str) -> None:
        _check(_LIB.vdb_bm25_add(self._h, doc, text.encode()))

    def search(self, query: str, k: int = 10):
        out = (_Hit * max(k, 1))()
        rc = _LIB.vdb_bm25_search(self._h, query.encode(), k, out, k)
        _check(rc)
        return [(out[i].doc, out[i].score) for i in range(rc)]

    def close(self):
        if getattr(self, "_h", None):
            _LIB.vdb_bm25_free(self._h)
            self._h = None

    def __del__(self):
        self.close()


def rrf_fuse(a, b, k: int, k0: float = 60.0):
    """Reciprocal-rank fusion of two ranked (doc, score) lists."""
    acc = {}
    for lst in (a, b):
        for rank, (doc, _s) in enumerate(lst):
            acc[doc] = acc.get(doc, 0.0) + 1.0 / (k0 + rank + 1)
    fused = sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))
    return fused[:k]