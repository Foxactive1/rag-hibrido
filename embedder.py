"""Embedder determinístico de demonstração (hashing bag-of-words).

NOVO neste pacote: sem ele, a pergunta nunca virava vetor e a busca
semântica ficava desligada (o main antigo sorteava um embedding
aleatório). Este embedder roda offline, inclusive no Termux, e serve
para demonstrar e testar o fluxo de ponta a ponta.

Limite honesto: é lexical, não semântico de verdade. Para produção,
troque por um modelo de embeddings real (API ou local) mantendo a
mesma interface ``embed(texto) -> list[float]`` e a mesma dimensão
configurada no VectorEngine.
"""
import hashlib
import math
import os
import re
import unicodedata
from typing import List, Union

from ollama_embedder import OllamaEmbedder

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(texto: str) -> List[str]:
    normalizado = unicodedata.normalize("NFKD", texto.lower())
    sem_acento = "".join(c for c in normalizado if not unicodedata.combining(c))
    return _TOKEN.findall(sem_acento)


class HashingEmbedder:
    """Bag-of-words com hashing, TF sublinear e normalização L2."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    def embed(self, texto: str) -> List[float]:
        vetor = [0.0] * self.dimension
        contagem: dict = {}
        for token in _tokens(texto):
            contagem[token] = contagem.get(token, 0) + 1
        for token, freq in contagem.items():
            # MD5 aqui não protege nada: é hashing trick (token -> índice
            # do vetor). usedforsecurity=False declara isso (Bandit B324).
            indice = int(
                hashlib.md5(token.encode("utf-8"), usedforsecurity=False).hexdigest(), 16
            ) % self.dimension
            vetor[indice] += 1.0 + math.log(freq)
        norma = math.sqrt(sum(v * v for v in vetor)) or 1.0
        return [v / norma for v in vetor]

    def embed_many(self, textos: List[str]) -> List[List[float]]:
        return [self.embed(t) for t in textos]


def build_embedder(dimension: int = 384):
    """Escolhe o embedder por ambiente.

    EMBEDDER=hashing (default): lexical, offline, demo/Termux.
    EMBEDDER=ollama: semântico local via Ollama (EMBED_MODEL, default
    nomic-embed-text; baixe com ``ollama pull nomic-embed-text``).
    EMBEDDER=api (ou jina): semântico via API, padrão Jina
    jina-embeddings-v3 com JINA_API_KEY; é o caminho de produção em
    hospedagem sem Ollama (ver api_embedder.py).
    A dimensão é a do modelo; índice salvo em outra dimensão é
    reconstruído automaticamente na carga (app.BaseConhecimento).
    """
    escolha = os.environ.get("EMBEDDER", "hashing").strip().lower()
    if escolha in ("api", "jina"):
        from api_embedder import ApiEmbedder

        return ApiEmbedder()
    if escolha == "ollama":
        embedder = OllamaEmbedder()
        _ = embedder.dimension  # falha cedo, com erro claro, se Ollama/modelo faltar
        return embedder
    return HashingEmbedder(dimension=dimension)
