"""Embedder semântico local via Ollama — módulo compartilhado.

Mesmo arquivo nos dois projetos (innova-mentor-local e rag-hibrido):
interface ``embed(texto) -> list[float]`` / ``embed_many(textos)``,
dimensão detectada na primeira chamada, erro claro se o Ollama estiver
fora do ar ou o modelo não estiver baixado.

Uso: ``ollama pull nomic-embed-text`` (768 dimensões, ~274 MB).
Configuração por ambiente: OLLAMA_URL (default http://localhost:11434)
e EMBED_MODEL (default nomic-embed-text).
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import List, Optional


class EmbedderUnavailable(RuntimeError):
    """Ollama inacessível ou modelo de embeddings ausente."""


class OllamaEmbedder:
    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None,
                 timeout: int = 60):
        self.model = model or os.environ.get("EMBED_MODEL", "nomic-embed-text")
        self.base_url = (base_url or os.environ.get("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self._dimension: Optional[int] = None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self.embed("dimensão")
        return self._dimension  # type: ignore[return-value]

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
        )
        req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code == 404 and "model" in body.lower():
                raise EmbedderUnavailable(
                    f"Modelo de embeddings '{self.model}' não encontrado no Ollama. "
                    f"Baixe com: ollama pull {self.model}"
                ) from exc
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise EmbedderUnavailable(
                f"Ollama inacessível em {self.base_url} ({exc}). "
                "Suba o Ollama ou volte ao embedder lexical."
            ) from exc

    def embed_many(self, textos: List[str]) -> List[List[float]]:
        if not textos:
            return []
        try:
            result = self._post("/api/embed", {"model": self.model, "input": textos})
            vectors = result["embeddings"]
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            # Ollama antigo: endpoint singular /api/embeddings, um por vez.
            vectors = [
                self._post("/api/embeddings", {"model": self.model, "prompt": t})["embedding"]
                for t in textos
            ]
        if self._dimension is None and vectors:
            self._dimension = len(vectors[0])
        return [[float(v) for v in vector] for vector in vectors]

    def embed(self, texto: str) -> List[float]:
        return self.embed_many([texto])[0]
