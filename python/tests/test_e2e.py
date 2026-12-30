"""End-to-end test for the vdb HTTP server + Python SDK.

Boots the real server (subprocess) over a small freshly-built index and
exercises health / search / add+filter / hybrid / delete / save through the
vdbpy.client SDK. Run:  python3 python/tests/test_e2e.py
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from vdbpy.client import VdbClient  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="vdb_e2e_")
        cls.corpus = Path(cls.tmp) / "corpus.txt"
        cls.index = Path(cls.tmp) / "idx.bin"
        lines = (REPO / "data" / "text_100k.txt").read_text().splitlines()[:300]
        cls.corpus.write_text("".join(ln + "\n" for ln in lines))
        subprocess.run(
            [str(REPO / "build" / "tools" / "vdb-build-index"),
             "--corpus", str(cls.corpus), "--out", str(cls.index),
             "--limit", "300"],
            check=True, capture_output=True, cwd=REPO)

        cls.port = free_port()
        env = dict(os.environ, PYTHONPATH=str(REPO / "python"))
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "vdbpy.server",
             "--index", str(cls.index), "--corpus", str(cls.corpus),
             "--model", str(REPO / "models" / "colbertv2" / "model.safetensors"),
             "--vocab", str(REPO / "models" / "colbertv2" / "vocab.txt"),
             "--port", str(cls.port)],
            env=env, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True)
        # Wait for readiness.
        deadline = time.time() + 120
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(
                        f"http://127.0.0.1:{cls.port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                time.sleep(0.5)
        else:
            cls.proc.kill()
            raise RuntimeError("server did not start:\n" + cls.proc.read())
        cls.client = VdbClient(port=cls.port)

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            cls.proc.kill()

    def test_01_health(self):
        h = self.client.health()
        self.assertEqual(h["status"], "ok")
        self.assertEqual(h["docs"], 300)
        self.assertEqual(h["dim"], 128)

    def test_02_search(self):
        r = self.client.search("ocean current coral reef", k=5)
        self.assertEqual(len(r["results"]), 5)
        for res in r["results"]:
            self.assertIn("doc", res)
            self.assertIn("score", res)
            self.assertIsNotNone(res["text"])

    def test_03_add_meta_filter_search(self):
        doc = self.client.add("the ocean current shapes the coral reef ecosystem",
                              meta={"tier": "gold", "lang": "en"})
        self.assertGreaterEqual(doc, 300)
        r = self.client.search("ocean coral", k=5,
                               filter=[["tier", "gold", "eq"]])
        docs = [x["doc"] for x in r["results"]]
        self.assertIn(doc, docs)
        self.assertLess(docs.index(doc), 3)
        # Filter excluding the tier must drop it.
        r2 = self.client.search("ocean coral", k=5,
                                filter=[["tier", "gold", "ne"]])
        self.assertNotIn(doc, [x["doc"] for x in r2["results"]])

    def test_04_hybrid(self):
        r = self.client.search("ocean current coral", k=5, hybrid=True)
        self.assertTrue(r["hybrid"])
        self.assertEqual(len(r["results"]), 5)
        for res in r["results"]:
            self.assertIn("maxsim", res)
            self.assertIn("bm25", res)

    def test_05_delete(self):
        doc = self.client.add("temporary document for deletion test",
                              meta={"tier": "silver"})
        r = self.client.search("temporary document deletion", k=3)
        self.assertIn(doc, [x["doc"] for x in r["results"]])
        self.client.delete(doc)
        r2 = self.client.search("temporary document deletion", k=3)
        self.assertNotIn(doc, [x["doc"] for x in r2["results"]])

    def test_06_save(self):
        out = Path(self.tmp) / "saved.bin"
        res = self.client.save(str(out))
        self.assertEqual(res["saved"], str(out))
        self.assertGreater(out.stat().st_size, 1_000_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)