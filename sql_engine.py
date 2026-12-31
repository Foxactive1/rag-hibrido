"""Motor SQL (SQLite) sobre documentos com metadados JSON.

Correções:
- ``:memory:`` funciona: uma única conexão compartilhada (com lock),
  em vez de criar a tabela numa conexão e consultar em outra vazia.
- Injeção SQL fechada: chave de filtro só passa na allowlist
  ``[A-Za-z0-9_]`` e valor só escalar, sempre parametrizado. A chave
  vem da LLM, então é entrada não confiável. LIKE escapa ``% _ \\``.
- ``fetch_hybrid`` aceita ``VectorResult`` (o que o QueryEngine passa)
  ou dict, mantém o id 0, não usa a sintaxe ``JOIN (VALUES ...)``
  inválida no SQLite e grava o score vetorial no documento.
- Cache limitado, com cópia profunda na entrada e na saída: o Ranker
  muta ``doc.score`` e isso não pode contaminar o cache.
- ``add_document``/``add_documents`` para ingestão (não existia).
- Índice inútil sobre ``json_extract(metadata, '$')`` removido.
"""
import json
import logging
import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from tipos import Document, Strategy, VectorResult

_CHAVE_VALIDA = re.compile(r"^[A-Za-z0-9_]+$")
logger = logging.getLogger(__name__)
_CACHE_MAX = 256


class SQLEngine:
    """Motor SQL com query otimizada e filtros JSON seguros."""

    def __init__(self, db_path: str = ":memory:", pool_size: int = 5):
        self.db_path = db_path
        self.pool_size = pool_size  # mantido por compatibilidade de assinatura
        self._lock = threading.Lock()
        self._query_cache: Dict[str, List[Document]] = {}
        # :memory: exige a MESMA conexão sempre; arquivo pode abrir por uso.
        self._shared_conn: Optional[sqlite3.Connection] = (
            self._create_connection(check_same_thread=False)
            if db_path == ":memory:"
            else None
        )
        self._initialize_database()

    @contextmanager
    def get_connection(self):
        if self._shared_conn is not None:
            with self._lock:
                yield self._shared_conn
        else:
            conn = self._create_connection()
            try:
                yield conn
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Ingestão
    # ------------------------------------------------------------------
    def add_document(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        annoy_id: Optional[int] = None,
        document_id: Optional[int] = None,
        embedding: Optional[Sequence[float]] = None,
        embedding_model: Optional[str] = None,
    ) -> int:
        with self.get_connection() as conn:
            cursor = conn.execute(
                "INSERT INTO documents (document_id, annoy_id, text, metadata, "
                "embedding, embedding_model) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    document_id,
                    annoy_id if annoy_id is not None else document_id,
                    text,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    json.dumps(list(embedding)) if embedding is not None else None,
                    embedding_model,
                ),
            )
            conn.commit()
            novo_id = int(cursor.lastrowid)
            if annoy_id is None and document_id is None:
                conn.execute(
                    "UPDATE documents SET annoy_id = ? WHERE document_id = ?",
                    (novo_id, novo_id),
                )
                conn.commit()
            self._query_cache.clear()
            return novo_id

    def add_documents(self, documentos: Iterable[Dict[str, Any]]) -> List[int]:
        """Insere um lote em uma única transação; embeddings são preservados."""
        lote = list(documentos)
        if not lote:
            return []
        ids: List[int] = []
        with self.get_connection() as conn:
            try:
                for doc in lote:
                    document_id = doc.get("document_id")
                    annoy_id = doc.get("annoy_id")
                    if annoy_id is None:
                        # Compatibilidade: None explícito também deve usar o ID do documento.
                        # Quando ambos estão ausentes, usa valor temporário e corrige após
                        # o SQLite gerar a chave primária.
                        annoy_id = document_id if document_id is not None else -1
                    cursor = conn.execute(
                        "INSERT INTO documents (document_id, annoy_id, text, metadata, "
                        "embedding, embedding_model) VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            document_id, annoy_id, doc["text"],
                            json.dumps(doc.get("metadata") or {}, ensure_ascii=False),
                            json.dumps(list(doc["embedding"])) if doc.get("embedding") is not None else None,
                            doc.get("embedding_model"),
                        ),
                    )
                    novo_id = int(document_id if document_id is not None else cursor.lastrowid)
                    if doc.get("annoy_id") is None:
                        conn.execute(
                            "UPDATE documents SET annoy_id = ? WHERE document_id = ?",
                            (novo_id, novo_id),
                        )
                    ids.append(novo_id)
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        self._query_cache.clear()
        return ids

    # ------------------------------------------------------------------
    # Consultas
    # ------------------------------------------------------------------
    def fetch_documents(
        self,
        annoy_ids: Optional[Sequence[int]] = None,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 100,
        strict_mode: bool = False,
    ) -> List[Document]:
        query, params = self._build_query(annoy_ids, filters, limit, strict_mode)
        cache_key = self._get_query_cache_key(query, params)
        if cache_key in self._query_cache:
            return [d.model_copy(deep=True) for d in self._query_cache[cache_key]]

        with self.get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
        documents = [self._row_to_document(row, Strategy.SQL_ONLY) for row in rows]

        if 0 < len(documents) < 1000:
            if len(self._query_cache) >= _CACHE_MAX:
                self._query_cache.clear()
            self._query_cache[cache_key] = [d.model_copy(deep=True) for d in documents]
        return documents

    def fetch_all(self, limit: int = 100_000) -> List[Document]:
        """Todos os documentos, para reconstruir o índice na subida do app."""
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT document_id, annoy_id, text, metadata FROM documents "
                "ORDER BY annoy_id LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._row_to_document(row, Strategy.SQL_ONLY) for row in rows]

    def fetch_embeddings(self, embedding_model: str) -> Dict[int, List[float]]:
        """Vetores persistidos do modelo dado, por annoy_id."""
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT annoy_id, embedding FROM documents "
                "WHERE embedding_model = ? AND embedding IS NOT NULL",
                (embedding_model,),
            ).fetchall()
        return {
            int(row[0]): [float(v) for v in json.loads(row[1])] for row in rows
        }

    def save_embeddings(
        self, vetores: Dict[int, Sequence[float]], embedding_model: str
    ) -> None:
        """Grava/atualiza vetores em lote, sem tocar nos textos."""
        if not vetores:
            return
        with self.get_connection() as conn:
            conn.executemany(
                "UPDATE documents SET embedding = ?, embedding_model = ? "
                "WHERE annoy_id = ?",
                [
                    (json.dumps(list(vetor)), embedding_model, int(annoy_id))
                    for annoy_id, vetor in vetores.items()
                ],
            )
            conn.commit()

    def count(self) -> int:
        with self.get_connection() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])

    def fetch_hybrid(
        self,
        vector_results: Sequence[Union[VectorResult, Dict[str, Any]]],
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 100,
    ) -> List[Document]:
        """Documentos dos ids vetoriais que também passam nos filtros.

        Ordena pelo score vetorial e grava esse score em ``doc.score``.
        """
        scores: Dict[int, float] = {}
        for vr in vector_results or []:
            if isinstance(vr, VectorResult):
                scores[int(vr.annoy_id)] = float(vr.vector_score)
            elif isinstance(vr, dict) and vr.get("annoy_id") is not None:
                scores[int(vr["annoy_id"])] = float(vr.get("vector_score", 0.0))
        if not scores:
            return self.fetch_documents(filters=filters, limit=limit)

        documents = self.fetch_documents(
            annoy_ids=list(scores.keys()),
            filters=filters,
            limit=max(limit, len(scores)),
            strict_mode=True,
        )
        apos_filtro = len(documents)
        fallback = False
        if filters and not documents:
            # Fallback anti-zero: filtro divergente/errado do parser não
            # pode zerar candidatos vetoriais válidos (auditoria da metade
            # lexical, 2026-12-31). Sem filtro, volta o vetor puro.
            fallback = True
            documents = self.fetch_documents(
                annoy_ids=list(scores.keys()),
                filters=None,
                limit=max(limit, len(scores)),
                strict_mode=True,
            )
        # Instrumentação por metade: só contagens, sem texto/filtro/segredo.
        logger.info(
            "hibrido candidatos_vetor=%d apos_filtro=%d fallback_anti_zero=%s",
            len(scores), apos_filtro, "sim" if fallback else "nao",
        )
        for doc in documents:
            doc.retrieval_source = (
                Strategy.VECTOR_ONLY if fallback else Strategy.HYBRID
            )
            doc.score = scores.get(doc.annoy_id, 0.0)
        documents.sort(key=lambda d: d.score, reverse=True)
        return documents[:limit]

    # ------------------------------------------------------------------
    # Construção segura da query
    # ------------------------------------------------------------------
    def _build_query(
        self,
        annoy_ids: Optional[Sequence[int]],
        filters: Optional[Dict[str, Any]],
        limit: int,
        strict_mode: bool,
    ) -> Tuple[str, List[Any]]:
        conditions: List[str] = []
        params: List[Any] = []

        if annoy_ids:
            placeholders = ",".join("?" for _ in annoy_ids)
            conditions.append(f"annoy_id IN ({placeholders})")
            params.extend(int(i) for i in annoy_ids)

        for key, value in (filters or {}).items():
            self._validar_filtro(key, value)
            if strict_mode:
                conditions.append(f"json_extract(metadata, '$.{key}') = ?")
                params.append(value)
            else:
                conditions.append(
                    f"CAST(json_extract(metadata, '$.{key}') AS TEXT) LIKE ? ESCAPE '\\'"
                )
                params.append(f"%{self._escapar_like(str(value))}%")

        query = "SELECT document_id, annoy_id, text, metadata FROM documents"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " LIMIT ?"
        params.append(int(limit))
        return query, params

    @staticmethod
    def _validar_filtro(key: Any, value: Any) -> None:
        if not isinstance(key, str) or not _CHAVE_VALIDA.match(key):
            raise ValueError(f"Chave de filtro inválida: {key!r}")
        if isinstance(value, (dict, list)) or value is None:
            raise ValueError(f"Valor de filtro inválido para {key!r}: {value!r}")

    @staticmethod
    def _escapar_like(valor: str) -> str:
        return valor.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

    # ------------------------------------------------------------------
    # Infra
    # ------------------------------------------------------------------
    def _row_to_document(self, row: sqlite3.Row, retrieval_source: Strategy) -> Document:
        return Document(
            document_id=row[0],
            annoy_id=row[1],
            text=row[2],
            metadata=json.loads(row[3]) if row[3] else {},
            retrieval_source=retrieval_source,
        )

    def _initialize_database(self) -> None:
        with self.get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id INTEGER PRIMARY KEY,
                    annoy_id INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    metadata TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            colunas = {
                linha[1] for linha in conn.execute("PRAGMA table_info(documents)")
            }
            if "embedding" not in colunas:
                conn.execute("ALTER TABLE documents ADD COLUMN embedding TEXT")
            if "embedding_model" not in colunas:
                conn.execute(
                    "ALTER TABLE documents ADD COLUMN embedding_model TEXT"
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_annoy_id ON documents(annoy_id)"
            )
            conn.commit()

    def _create_connection(self, check_same_thread: bool = True) -> sqlite3.Connection:
        if self.db_path != ":memory:":
            # RAG_DB_PATH pode apontar para subpasta/disco ainda não criado
            # (ex.: /data no Render): sem isto o SQLite morre com
            # "unable to open database file" e o deploy entra em loop.
            diretorio = os.path.dirname(os.path.abspath(self.db_path))
            os.makedirs(diretorio, exist_ok=True)
        conn = sqlite3.connect(self.db_path, check_same_thread=check_same_thread)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _get_query_cache_key(query: str, params: Sequence[Any]) -> str:
        return query + ":" + json.dumps(list(params), sort_keys=True, default=str)
