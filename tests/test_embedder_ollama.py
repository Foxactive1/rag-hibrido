"""OllamaEmbedder com servidor falso: sem depender de Ollama real."""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from embedder import HashingEmbedder, build_embedder
from ollama_embedder import EmbedderUnavailable, OllamaEmbedder


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        inputs = payload["input"] if isinstance(payload["input"], list) else [payload["input"]]
        vectors = [[float(len(t) % 7), 1.0, 0.5, 0.25] for t in inputs]
        body = json.dumps({"embeddings": vectors}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def fake_ollama_url():
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_ollama_embedder_interface_e_dimensao(fake_ollama_url):
    embedder = OllamaEmbedder(model="fake", base_url=fake_ollama_url)
    assert embedder.dimension == 4
    assert len(embedder.embed("texto")) == 4
    assert len(embedder.embed_many(["a", "b"])) == 2


def test_ollama_fora_do_ar_erro_claro():
    embedder = OllamaEmbedder(model="fake", base_url="http://127.0.0.1:9", timeout=2)
    with pytest.raises(EmbedderUnavailable):
        embedder.embed("oi")


def test_build_embedder_padrao_hashing(monkeypatch):
    monkeypatch.delenv("EMBEDDER", raising=False)
    assert isinstance(build_embedder(), HashingEmbedder)


def test_build_embedder_ollama(monkeypatch, fake_ollama_url):
    monkeypatch.setenv("EMBEDDER", "ollama")
    monkeypatch.setenv("OLLAMA_URL", fake_ollama_url)
    monkeypatch.setenv("EMBED_MODEL", "fake")
    embedder = build_embedder()
    assert isinstance(embedder, OllamaEmbedder)
    assert embedder.dimension == 4
