"""vdbpy.client — thin SDK client for the vdb HTTP server."""

from __future__ import annotations

import json
import urllib.request


class VdbClient:
    """Minimal client: search / add / delete / save / health over HTTP."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8377, timeout: float = 60.0):
        self.base = f"http://{host}:{port}"
        self.timeout = timeout

    def _req(self, method: str, path: str, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode())

    def health(self) -> dict:
        return self._req("GET", "/health")

    def search(self, query: str, k: int = 10, filter=None, hybrid: bool = False) -> dict:
        body = {"query": query, "k": k, "hybrid": hybrid}
        if filter:
            body["filter"] = filter
        return self._req("POST", "/search", body)

    def add(self, text: str, meta: dict | None = None) -> int:
        body = {"text": text}
        if meta:
            body["meta"] = meta
        return self._req("POST", "/documents", body)["doc"]

    def delete(self, doc: int) -> dict:
        return self._req("DELETE", f"/documents/{doc}")

    def save(self, path: str) -> dict:
        return self._req("POST", "/index/save", {"path": path})