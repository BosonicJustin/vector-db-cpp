"""vdbpy.server — HTTP REST surface over the C++ vdb core.

Stdlib-only (http.server + json). The C++ core does all search/encoding work;
this module is the thin product surface: request parsing, routing, and a
mutex around mutations (search/encode are read-only and reentrant).

Endpoints:
    GET    /health              liveness + index stats
    GET    /stats               same payload, explicit
    POST   /search              {"query", "k"?, "filter"?, "hybrid"?}
    POST   /documents           {"text", "meta"?}  -> {"doc": id}
    DELETE /documents/<id>      tombstone delete
    POST   /index/save          {"path"}

Run:
    python3 -m vdbpy.server --index data/colbert.idx --corpus data/text_100k.txt
                            [--model P] [--vocab P] [--host 127.0.0.1] [--port 8377]
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import Bm25, ColBert, MvIndex, rrf_fuse

DEFAULT_MODEL = "models/colbertv2/model.safetensors"
DEFAULT_VOCAB = "models/colbertv2/vocab.txt"


class State:
    """Shared handles. Mutations take `lock`; searches are lock-free."""

    def __init__(self, index: MvIndex, colbert: ColBert, bm25: Bm25,
                 texts: list, index_path: str):
        self.lock = threading.Lock()
        self.index = index
        self.colbert = colbert
        self.bm25 = bm25
        self.texts = texts
        self.index_path = index_path


class Handler(BaseHTTPRequestHandler):
    state: State = None  # set by make_server

    # --- plumbing -----------------------------------------------------------
    def log_message(self, fmt, *args):  # quiet by default
        pass

    def _send(self, code: int, payload) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        if n <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode())
        except json.JSONDecodeError:
            return None

    # --- routes -------------------------------------------------------------
    def do_GET(self):
        if self.path in ("/health", "/stats"):
            st = self.state
            self._send(200, {
                "status": "ok",
                "docs": st.index.num_docs,
                "alive": st.index.num_alive,
                "dim": st.index.dim,
                "index": st.index_path,
            })
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        body = self._body()
        if body is None:
            self._send(400, {"error": "invalid JSON"})
            return

        if self.path == "/search":
            self._search(body)
        elif self.path == "/documents":
            self._add_document(body)
        elif self.path == "/index/save":
            self._save(body)
        else:
            self._send(404, {"error": "not found"})

    def do_DELETE(self):
        prefix = "/documents/"
        if not self.path.startswith(prefix):
            self._send(404, {"error": "not found"})
            return
        try:
            doc = int(self.path[len(prefix):])
        except ValueError:
            self._send(400, {"error": "bad doc id"})
            return
        with self.state.lock:
            self.state.index.remove(doc)
        self._send(200, {"removed": doc, "alive": self.state.index.num_alive})

    # --- handlers -----------------------------------------------------------
    def _search(self, body):
        st = self.state
        query = body.get("query", "")
        if not query:
            self._send(400, {"error": "query is required"})
            return
        k = int(body.get("k", 10) or 10)
        filt = body.get("filter") or None
        hybrid = bool(body.get("hybrid", False))

        qvecs = st.colbert.encode(query)
        hits = st.index.search(qvecs, k, filter=filt)

        if hybrid:
            bm_hits = st.bm25.search(query, k)
            # Drop lexically-ranked docs that were tombstoned since ingest.
            bm_hits = [(d, s) for (d, s) in bm_hits if st.index.is_alive(d)]
            fused = rrf_fuse(hits, bm_hits, k)
            maxsim = dict(hits)
            bm = dict(bm_hits)
            results = [{
                "doc": d,
                "score": s,
                "maxsim": maxsim.get(d),
                "bm25": bm.get(d),
                "text": st.texts[d] if d < len(st.texts) else None,
                "meta": st.index.get_meta(d),
            } for d, s in fused]
            self._send(200, {"results": results, "hybrid": True})
            return

        results = [{
            "doc": d,
            "score": s,
            "text": st.texts[d] if d < len(st.texts) else None,
            "meta": st.index.get_meta(d),
        } for d, s in hits]
        self._send(200, {"results": results, "hybrid": False})

    def _add_document(self, body):
        st = self.state
        text = body.get("text", "")
        if not text.strip():
            self._send(400, {"error": "text is required"})
            return
        meta = body.get("meta") or {}
        with st.lock:
            doc = st.index.add(st.colbert.encode(text))
            for k, v in meta.items():
                st.index.set_meta(doc, str(k), str(v))
            st.bm25.add(doc, text)
            # Keep the text list aligned with doc ids for display.
            while len(st.texts) <= doc:
                st.texts.append(None)
            st.texts[doc] = text
        self._send(200, {"doc": doc, "alive": st.index.num_alive})

    def _save(self, body):
        st = self.state
        path = body.get("path")
        if not path:
            self._send(400, {"error": "path is required"})
            return
        with st.lock:
            st.index.save(path)
        self._send(200, {"saved": path})


def make_server(state: State, host: str, port: int) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"state": state})
    return ThreadingHTTPServer((host, port), handler)


def main() -> int:
    ap = argparse.ArgumentParser(description="vdb HTTP server")
    ap.add_argument("--index", default="data/colbert.idx")
    ap.add_argument("--corpus", default="data/text_100k.txt")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--vocab", default=DEFAULT_VOCAB)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8377)
    args = ap.parse_args()

    index = MvIndex.load(args.index)
    colbert = ColBert(args.model, args.vocab)
    texts = [ln.rstrip("\n") for ln in open(args.corpus, encoding="utf-8")
             if ln.strip()] if Path(args.corpus).exists() else []
    bm25 = Bm25()
    for i, t in enumerate(texts):
        if i < index.num_docs:
            bm25.add(i, t)
    state = State(index, colbert, bm25, texts, args.index)

    srv = make_server(state, args.host, args.port)
    print(f"vdb server ready on http://{args.host}:{args.port} "
          f"({index.num_alive}/{index.num_docs} docs alive)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())