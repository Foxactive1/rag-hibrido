"""Motor de busca vetorial (NumPy, cosseno, índice inteiro).

Correções:
- Imports de ``Dict``/``Any`` (faltavam: o módulo nem importava).
- A busca varre o índice INTEIRO de forma vetorizada; antes só olhava
  os primeiros ``top_k`` vetores.
- Cache próprio com chave tuple: o ``lru_cache`` anterior quebrava com
  embedding em lista (não-hashable) e prendia o ``self`` para sempre.
- Índice real: ``add_embeddings``/``load_index(path)``. O índice mock
  continua existindo, mas só como demo explícita (``load_index()`` sem
  caminho) e o QueryEngine não o carrega por cima de um índice já pronto.
- Validação de dimensão e de vetor zero.
"""
import time
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import settings
from tipos import VectorResult


class VectorEngine:
    """Motor de busca vetorial com otimizações de performance."""

    def __init__(self, dimension: int = 768):
        self.dimension = dimension
        self._lock = threading.RLock()
        self.index: Optional[np.ndarray] = None  # matriz (n, dimension) normalizada
        self.metadata_store: Dict[int, Dict[str, Any]] = {}
        self._search_cache: Dict[Tuple[Tuple[float, ...], int], List[Tuple[int, float]]] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self._load_times: List[float] = []

    # ------------------------------------------------------------------
    # Construção do índice
    # ------------------------------------------------------------------
    def add_embeddings(
        with self._lock:
            self,
            embeddings: Sequence[Sequence[float]],
            metadatas: Optional[Sequence[Dict[str, Any]]] = None,
        ) -> List[int]:
            """Adiciona vetores ao índice e devolve os ids atribuídos."""
            matriz = self._validar_matriz(embeddings)
            inicio = 0 if self.index is None else len(self.index)
            normalizada = self._normalizar(matriz)
            self.index = (
                normalizada if self.index is None else np.vstack([self.index, normalizada])
            )
            ids = list(range(inicio, inicio + len(matriz)))
            if metadatas:
                for annoy_id, meta in zip(ids, metadatas):
                    self.metadata_store[annoy_id] = dict(meta)
            self._search_cache.clear()
            return ids

    def load_index(self, index_path: Optional[str] = None) -> None:
        with self._lock:
            """Carrega índice de um .npy; sem caminho, cria o mock de demo."""
            start = time.time()
            if index_path:
                matriz = np.load(index_path)
                self.index = self._normalizar(self._validar_matriz(matriz))
            else:
                # Demo apenas: vetores aleatórios não representam documento algum.
                rng = np.random.default_rng(42)
                self.index = self._normalizar(rng.random((10_000, self.dimension)))
            self._search_cache.clear()
            self._load_times.append(time.time() - start)

    # ------------------------------------------------------------------
    # Busca
    # ------------------------------------------------------------------
    def search(
        with self._lock:
            self, embedding: Sequence[float], top_k: int = 20
        ) -> List[Tuple[int, float]]:
            """Busca vetorial com cache; score é o cosseno em [-1, 1]."""
            if self.index is None or len(self.index) == 0:
                raise ValueError("Índice não carregado")
            vetor = self._validar_vetor(embedding)

            chave = (tuple(float(x) for x in vetor), int(top_k))
            if settings.enable_caching and chave in self._search_cache:
                self._cache_hits += 1
                return list(self._search_cache[chave])
            self._cache_misses += 1

            consulta = vetor / (np.linalg.norm(vetor) or 1.0)
            scores = self.index @ consulta  # cosseno contra o índice inteiro
            k = max(1, min(int(top_k), len(scores)))
            melhores = np.argpartition(-scores, k - 1)[:k]
            melhores = melhores[np.argsort(-scores[melhores])]
            resultados = [(int(i), float(scores[i])) for i in melhores]

            if settings.enable_caching:
                if len(self._search_cache) >= settings.vector_cache_size:
                    self._search_cache.clear()
                self._search_cache[chave] = list(resultados)
            return resultados

    def batch_search(
        self, embeddings: Sequence[Sequence[float]], top_k: int = 20
    ) -> List[List[Tuple[int, float]]]:
        return [self.search(emb, top_k) for emb in embeddings]

    def search_with_metadata(
        self, embedding: Sequence[float], top_k: int = 20
    ) -> List[VectorResult]:
        hits = self.search(embedding, top_k)
        return [
            VectorResult(
                annoy_id=annoy_id,
                vector_score=score,
                embedding_distance=1.0 - score,
                metadata=self.metadata_store.get(annoy_id, {}),
            )
            for annoy_id, score in hits
        ]

    def clear_cache(self) -> None:
        self._search_cache.clear()

    def get_performance_metrics(self) -> Dict[str, Any]:
        return {
            "avg_load_time": float(np.mean(self._load_times)) if self._load_times else 0.0,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "index_size": int(len(self.index)) if self.index is not None else 0,
        }

    # ------------------------------------------------------------------
    # Validação
    # ------------------------------------------------------------------
    def _validar_vetor(self, embedding: Sequence[float]) -> np.ndarray:
        vetor = np.asarray(embedding, dtype=float)
        if vetor.shape != (self.dimension,):
            raise ValueError(
                f"Embedding com dimensão {vetor.shape}, esperado ({self.dimension},)"
            )
        if not np.all(np.isfinite(vetor)):
            raise ValueError("Embedding contém valores não finitos")
        return vetor

    def _validar_matriz(self, embeddings: Any) -> np.ndarray:
        matriz = np.asarray(embeddings, dtype=float)
        if matriz.ndim != 2 or matriz.shape[1] != self.dimension:
            raise ValueError(
                f"Matriz de embeddings com shape {matriz.shape}, "
                f"esperado (n, {self.dimension})"
            )
        if not np.all(np.isfinite(matriz)):
            raise ValueError("Embeddings contêm valores não finitos")
        return matriz

    @staticmethod
    def _normalizar(matriz: np.ndarray) -> np.ndarray:
        normas = np.linalg.norm(matriz, axis=1, keepdims=True)
        normas[normas == 0] = 1.0  # vetor zero fica zero, score 0, sem NaN
        return matriz / normas
