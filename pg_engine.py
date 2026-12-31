"""Motor SQL sobre Postgres (Neon) com a mesma interface do SQLEngine.

Por que existe: no Render o disco é efêmero, então o SQLite local perde
os documentos ingeridos a cada restart/redeploy. Com ``DATABASE_URL``
apontando para o Neon, os documentos persistem fora do container. Os
embeddings também persistem aqui (colunas ``embedding`` JSONB +
``embedding_model``): na subida o app lê os vetores do banco e só chama
a API de embeddings para documentos novos ou troca de modelo, sem
re-embeddar a base inteira a cada restart frio.

Segurança igual à do motor SQLite: chave de filtro (que vem da LLM, logo
não confiável) só passa na allowlist ``[A-Za-z0-9_]`` e o valor vai
sempre parametrizado; ILIKE escapa ``% _ \\``.

Conexão: uma por operação, sem pool próprio. No Neon use a connection
string com ``-pooler`` no host (PgBouncer do lado deles) e
``sslmode=require``, que é como o painel entrega a URL.
"""
import json
import logging
import re
import threading
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from tipos import Document, Strategy, VectorResult

_CHAVE_VALIDA = re.compile(r"^[A-Za-z0-9_]+$")
logger = logging.getLogger(__name__)
_CACHE_MAX = 256


class NeonSQLEngine:
    """Mesma interface pública de ``SQLEngine``, sobre Postgres/Neon."""

    def __init__(self, database_url: str):
        if not database_url:
            raise ValueError("database_url vazia")
        self.database_url = database_url
        self._lock = threading.Lock()
        self._query_cache: Dict[str, List[Document]] = {}
        self._initialize_database()

    def _connect(self):
        # Import tardio: quem roda só com SQLite não precisa do psycopg.
        import psycopg

        return psycopg.connect(self.database_url, connect_timeout=15)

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
        with self._lock, self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO documents (document_id, annoy_id, text, metadata, "
                    "embedding, embedding_model) "
                    "VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s) "
                    "RETURNING document_id",
                    (
                        document_id,
                        annoy_id if annoy_id is not None else document_id,
                        text,
                        json.dumps(metadata or {}, ensure_ascii=False),
                        json.dumps(list(embedding)) if embedding is not None else None,
                        embedding_model,
                    ),
                )
                novo_id = int(cur.fetchone()[0])
                if annoy_id is None and document_id is None:
                    cur.execute(
                        "UPDATE documents SET annoy_id = %s WHERE document_id = %s",
                        (novo_id, novo_id),
                    )
            conn.commit()
        self._query_cache.clear()
        return novo_id

    def add_documents(self, documentos: Iterable[Dict[str, Any]]) -> List[int]:
        """Insere um lote atomicamente, incluindo embeddings e identidade do modelo."""
        lote = list(documentos)
        if not lote:
            return []
        ids: List[int] = []
        with self._lock, self._connect() as conn:
            with conn.cursor() as cur:
                for doc in lote:
                    document_id = doc.get("document_id")
                    annoy_id = doc.get("annoy_id")
                    if annoy_id is None:
                        annoy_id = document_id
                    cur.execute(
                        "INSERT INTO documents (document_id, annoy_id, text, metadata, "
                        "embedding, embedding_model) VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s) "
                        "RETURNING document_id",
                        (
                            document_id, annoy_id, doc["text"],
                            json.dumps(doc.get("metadata") or {}, ensure_ascii=False),
                            json.dumps(list(doc["embedding"])) if doc.get("embedding") is not None else None,
                            doc.get("embedding_model"),
                        ),
                    )
                    ids.append(int(cur.fetchone()[0]))
                    if doc.get("annoy_id") is None and document_id is None:
                        cur.execute(
                            "UPDATE documents SET annoy_id = %s WHERE document_id = %s",
                            (ids[-1], ids[-1]),
                        )
            conn.commit()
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
        cache_key = query + ":" + json.dumps(params, sort_keys=True, default=str)
        if cache_key in self._query_cache:
            return [d.model_copy(deep=True) for d in self._query_cache[cache_key]]

        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                rows = cur.fetchall()
        documents = [self._row_to_document(row, Strategy.SQL_ONLY) for row in rows]

        if 0 < len(documents) < 1000:
            if len(self._query_cache) >= _CACHE_MAX:
                self._query_cache.clear()
            self._query_cache[cache_key] = [d.model_copy(deep=True) for d in documents]
        return documents

    def fetch_all(self, limit: int = 100_000) -> List[Document]:
        """Todos os documentos, para reconstruir o índice na subida do app."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT document_id, annoy_id, text, metadata FROM documents "
                    "ORDER BY annoy_id LIMIT %s",
                    (int(limit),),
                )
                rows = cur.fetchall()
        return [self._row_to_document(row, Strategy.SQL_ONLY) for row in rows]

    def fetch_embeddings(self, embedding_model: str) -> Dict[int, List[float]]:
        """Vetores persistidos do modelo dado, por annoy_id."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT annoy_id, embedding FROM documents "
                    "WHERE embedding_model = %s AND embedding IS NOT NULL",
                    (embedding_model,),
                )
                rows = cur.fetchall()
        resultado = {}
        for annoy_id, embedding in rows:
            if isinstance(embedding, str):
                embedding = json.loads(embedding)
            resultado[int(annoy_id)] = [float(v) for v in embedding]
        return resultado

    def save_embeddings(
        self, vetores: Dict[int, Sequence[float]], embedding_model: str
    ) -> None:
        """Grava/atualiza vetores em lote, sem tocar nos textos."""
        if not vetores:
            return
        with self._lock, self._connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE documents SET embedding = %s::jsonb, "
                    "embedding_model = %s WHERE annoy_id = %s",
                    [
                        (json.dumps(list(vetor)), embedding_model, int(annoy_id))
                        for annoy_id, vetor in vetores.items()
                    ],
                )
            conn.commit()

    def count(self) -> int:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM documents")
                return int(cur.fetchone()[0])

    def fetch_hybrid(
        self,
        vector_results: Sequence[Union[VectorResult, Dict[str, Any]]],
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 100,
    ) -> List[Document]:
        """Documentos dos ids vetoriais que também passam nos filtros."""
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
            conditions.append("annoy_id = ANY(%s)")
            params.append([int(i) for i in annoy_ids])

        for key, value in (filters or {}).items():
            self._validar_filtro(key, value)
            if strict_mode:
                # ->> devolve texto; bool vira 'true'/'false' no JSONB.
                texto = ("true" if value else "false") if isinstance(value, bool) else str(value)
                conditions.append(f"metadata->>'{key}' = %s")
                params.append(texto)
            else:
                conditions.append(f"metadata->>'{key}' ILIKE %s ESCAPE '\\'")
                params.append(f"%{self._escapar_like(str(value))}%")

        query = "SELECT document_id, annoy_id, text, metadata FROM documents"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " LIMIT %s"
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
    @staticmethod
    def _row_to_document(row, retrieval_source: Strategy) -> Document:
        metadata = row[3]
        if isinstance(metadata, str):
            metadata = json.loads(metadata) if metadata else {}
        return Document(
            document_id=row[0],
            annoy_id=row[1],
            text=row[2],
            metadata=metadata or {},
            retrieval_source=retrieval_source,
        )

    def _initialize_database(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        document_id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                        annoy_id BIGINT,
                        text TEXT NOT NULL,
                        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                )
                cur.execute(
                    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS "
                    "embedding JSONB"
                )
                cur.execute(
                    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS "
                    "embedding_model TEXT"
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_documents_annoy_id "
                    "ON documents(annoy_id)"
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_documents_metadata "
                    "ON documents USING GIN (metadata)"
                )
            conn.commit()
