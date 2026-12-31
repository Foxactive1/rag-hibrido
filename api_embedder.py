"""Embedder semântico via API compatível com OpenAI (padrão: Jina AI).

É o caminho de produção em hospedagem sem GPU/Ollama (ex.: Render):
``EMBEDDER=api`` + ``JINA_API_KEY`` (ou ``EMBED_API_KEY``) e o app passa
a usar ``jina-embeddings-v3``, modelo multilíngue (89 idiomas, incluindo
português) com tarefas assimétricas ``retrieval.query`` para a pergunta
e ``retrieval.passage`` para os chunks indexados.

Configuração por ambiente:
- ``EMBED_API_KEY`` ou ``JINA_API_KEY``: chave do provedor (obrigatória).
- ``EMBED_API_URL``: endpoint (padrão https://api.jina.ai/v1/embeddings).
  Qualquer API compatível com OpenAI funciona; o campo ``task`` só é
  enviado para a Jina, que é quem o entende.
- ``EMBED_MODEL``: modelo (padrão jina-embeddings-v3).
- ``EMBED_DIMENSIONS``: opcional, encurta o vetor (Matryoshka na Jina).

A dimensão é conhecida para os modelos padrão e detectada na primeira
chamada nos demais. Trocar de embedder/modelo invalida o índice salvo:
o app detecta pela dimensão e re-embedda dos textos do banco na subida,
sem precisar reingerir os PDFs.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import List, Optional

_HOSTS_LOCAIS = {"localhost", "127.0.0.1", "::1"}


def _validar_api_url(url: str) -> str:
    """Falha fechado: https obrigatório; http só para host local.

    A URL vem do ambiente (EMBED_API_URL), não do usuário, mas validar o
    esquema evita que um valor mal configurado (file:, ftp:, http para
    fora) vaze a chave do provedor ou abra esquema inesperado (B310).
    """
    partes = urllib.parse.urlsplit(url)
    if partes.scheme == "https" and partes.hostname:
        return url
    if partes.scheme == "http" and partes.hostname in _HOSTS_LOCAIS:
        return url
    raise EmbedderUnavailable(
        "EMBED_API_URL inválida: use https:// (http só para localhost). "
        f"Recebido esquema/host não permitido em {url!r}."
    )

_DIMENSOES_CONHECIDAS = {
    "jina-embeddings-v3": 1024,
    "jina-embeddings-v4": 1024,
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}
_LOTE = 32  # lote menor: menos tokens por chamada, menos 429


class EmbedderUnavailable(RuntimeError):
    """API de embeddings inacessível, sem chave ou com erro do provedor."""


class ApiEmbedder:
    """Interface ``embed``/``embed_many`` igual à dos demais embedders.

    ``embed`` é a pergunta (``retrieval.query``) e ``embed_many`` são os
    documentos/chunks (``retrieval.passage``), que é como o app usa.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        api_url: Optional[str] = None,
        dimensions: Optional[int] = None,
        timeout: int = 60,
    ):
        # strip(): chave colada no painel com quebra de linha no fim
        # quebra o header Authorization com ValueError críptico.
        self.api_key = (
            api_key
            or os.environ.get("EMBED_API_KEY")
            or os.environ.get("JINA_API_KEY")
            or ""
        ).strip()
        if not self.api_key:
            raise EmbedderUnavailable(
                "EMBEDDER=api exige JINA_API_KEY (ou EMBED_API_KEY) no ambiente. "
                "Crie a chave em https://jina.ai/embeddings ou volte ao "
                "embedder lexical removendo EMBEDDER."
            )
        self.model = (model or os.environ.get("EMBED_MODEL", "jina-embeddings-v3")).strip()
        self.api_url = _validar_api_url((api_url or os.environ.get(
            "EMBED_API_URL", "https://api.jina.ai/v1/embeddings"
        )).strip())
        env_dim = os.environ.get("EMBED_DIMENSIONS")
        self.dimensions = dimensions or (int(env_dim) if env_dim else None)
        self.timeout = timeout
        self._dimension: Optional[int] = (
            self.dimensions or _DIMENSOES_CONHECIDAS.get(self.model)
        )

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self.embed("dimensão")
        return self._dimension  # type: ignore[return-value]

    # ------------------------------------------------------------------
    def _post(self, payload: dict) -> dict:
        corpo = json.dumps(payload).encode("utf-8")
        ultimo_erro: Optional[Exception] = None
        espera = 5.0
        for tentativa in range(6):
            req = urllib.request.Request(self.api_url, data=corpo, method="POST")
            req.add_header("Content-Type", "application/json")
            req.add_header("Authorization", f"Bearer {self.api_key}")
            try:
                # Esquema/host validados em _validar_api_url (https, ou
                # http só localhost); URL vem do ambiente, não do usuário.
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # nosec B310
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detalhe = exc.read().decode("utf-8", errors="replace")[:300]
                if exc.code in (401, 403):
                    raise EmbedderUnavailable(
                        f"API de embeddings recusou a chave (HTTP {exc.code}). "
                        "Confira JINA_API_KEY/EMBED_API_KEY no painel."
                    ) from exc
                if exc.code not in (429, 500, 502, 503, 504):
                    raise EmbedderUnavailable(
                        f"API de embeddings retornou HTTP {exc.code}: {detalhe}"
                    ) from exc
                ultimo_erro = exc
                # Respeita o Retry-After do provedor quando ele manda.
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                if retry_after:
                    try:
                        espera = max(espera, min(float(retry_after), 120.0))
                    except ValueError:
                        pass
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                ultimo_erro = exc
            if tentativa < 5:
                time.sleep(espera)
                espera = min(espera * 2, 60.0)
        raise EmbedderUnavailable(
            f"API de embeddings inacessível em {self.api_url} ({ultimo_erro})."
        )

    def _embed_lote(self, textos: List[str], task: str) -> List[List[float]]:
        payload: dict = {"model": self.model, "input": textos}
        if "jina.ai" in self.api_url:
            payload["task"] = task
        if self.dimensions:
            payload["dimensions"] = self.dimensions
        resultado = self._post(payload)
        dados = sorted(resultado["data"], key=lambda item: item["index"])
        vetores = [[float(v) for v in item["embedding"]] for item in dados]
        if len(vetores) != len(textos):
            raise EmbedderUnavailable(
                f"API retornou {len(vetores)} vetores para {len(textos)} textos."
            )
        if self._dimension is None and vetores:
            self._dimension = len(vetores[0])
        return vetores

    def embed_many(self, textos: List[str]) -> List[List[float]]:
        vetores: List[List[float]] = []
        for inicio in range(0, len(textos), _LOTE):
            vetores.extend(
                self._embed_lote(textos[inicio:inicio + _LOTE], "retrieval.passage")
            )
        return vetores

    def embed(self, texto: str) -> List[float]:
        return self._embed_lote([texto], "retrieval.query")[0]
