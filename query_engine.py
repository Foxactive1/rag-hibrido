"""Orquestrador principal: parse -> plano -> busca -> ranking -> resposta.

Correções:
- Caminho assíncrono híbrido não passa mais ``strict_mode`` a mais para
  ``fetch_hybrid`` (era TypeError em toda query híbrida, o padrão).
- ``distance_threshold`` do plano agora é aplicado aos resultados
  vetoriais (score mínimo = 1 - threshold).
- Tratador de erro monta um ``ExecutionPlan`` válido (antes ``{}``
  quebrava dentro do próprio tratador).
- Cache de parsing próprio e limitado, sem ``lru_cache`` prendendo o
  ``self``; ``clear_caches`` usa a API nova do VectorEngine.
- Índice vetorial já pronto não é sobrescrito pelo mock na construção.
- ``close()`` explícito e ``__del__`` protegido.
"""
import asyncio
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

from answer_builder import AnswerBuilder
from config import settings
from nl_parser import NLParser
from planner import QueryPlanner
from ranker import Ranker
from sql_engine import SQLEngine
from tipos import ExecutionPlan, ParsedQuery, QueryResult, Strategy, VectorResult
from vector_engine import VectorEngine

logger = logging.getLogger(__name__)

_PARSE_CACHE_MAX = 1000


class QueryEngine:
    """Orquestrador principal com DI e otimizações."""

    def __init__(
        self,
        parser: Optional[NLParser] = None,
        planner: Optional[QueryPlanner] = None,
        vector_engine: Optional[VectorEngine] = None,
        sql_engine: Optional[SQLEngine] = None,
        ranker: Optional[Ranker] = None,
        answer_builder: Optional[AnswerBuilder] = None,
        enable_async: Optional[bool] = None,
        max_workers: int = 4,
    ):
        self.parser = parser or NLParser()
        self.planner = planner or QueryPlanner()
        self.vector_engine = vector_engine or VectorEngine()
        self.sql_engine = sql_engine or SQLEngine()
        self.ranker = ranker or Ranker()
        self.answer_builder = answer_builder or AnswerBuilder()

        self.enable_async = (
            enable_async if enable_async is not None else settings.enable_async
        )
        self.max_workers = max_workers
        self.thread_pool = ThreadPoolExecutor(max_workers=max_workers)

        # Só carrega o mock de demo se nenhum índice real foi injetado.
        if self.vector_engine.index is None:
            self.vector_engine.load_index()

        self._parse_cache: Dict[str, ParsedQuery] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self._metrics_lock = threading.Lock()
        self._performance_metrics: Dict[str, Any] = {
            "total_queries": 0,
            "avg_execution_time": 0.0,
            "strategy_distribution": {},
        }

    # ------------------------------------------------------------------
    def query(self, question: str, embedding: Sequence[float]) -> QueryResult:
        start_time = time.time()
        try:
            parsed = self._parse_with_cache(question)
            plan = self.planner.plan(parsed)

            if self.enable_async:
                vector_results, sql_results = self._execute_async(embedding, plan)
            else:
                vector_results, sql_results = self._execute_sync(embedding, plan)

            ranked = self.ranker.rank(vector_results, sql_results, plan)
            ranked = self._selecionar_fontes(ranked)
            result = self.answer_builder.build(
                ranked_docs=ranked,
                question=question,
                plan=plan,
                execution_start=start_time,
            )
            self._update_metrics(plan, start_time)
            return result
        except Exception as exc:
            logger.exception("Erro ao processar query")
            return self._handle_error(exc, question, start_time)

    async def aquery(self, question: str, embedding: Sequence[float]) -> QueryResult:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self.thread_pool, lambda: self.query(question, embedding)
        )

    # ------------------------------------------------------------------
    def _selecionar_fontes(self, ranked: list) -> list:
        """MMR sobre os candidatos + expansão com chunks vizinhos.

        Vizinho é annoy_id ±1 do mesmo arquivo (arquivo_hash): o trecho
        anterior/seguinte entra no texto da fonte, sem virar fonte nova,
        para a síntese não parar no meio do raciocínio do chunk.
        """
        if not ranked:
            return ranked
        vetores = None
        indice = getattr(self.vector_engine, "index", None)
        if indice is not None:
            vetores = {
                doc.annoy_id: indice[doc.annoy_id]
                for doc in ranked
                if 0 <= doc.annoy_id < len(indice)
            }
        selecionados = self.ranker.selecionar_mmr(ranked, vetores=vetores)
        if not settings.ranking_expand_neighbors:
            return selecionados
        ids_vizinhos = sorted({
            vizinho
            for doc in selecionados
            for vizinho in (doc.annoy_id - 1, doc.annoy_id + 1)
            if vizinho >= 0
        })
        try:
            vizinhos = {
                doc.annoy_id: doc
                for doc in self.sql_engine.fetch_documents(
                    annoy_ids=ids_vizinhos, limit=len(ids_vizinhos) or 1
                )
            }
        except Exception:
            logger.exception("Falha ao buscar chunks vizinhos; seguindo sem")
            return selecionados
        for doc in selecionados:
            partes = []
            for vizinho_id in (doc.annoy_id - 1, doc.annoy_id, doc.annoy_id + 1):
                if vizinho_id == doc.annoy_id:
                    partes.append(doc.text)
                    continue
                vizinho = vizinhos.get(vizinho_id)
                if vizinho is None:
                    continue
                hash_doc = doc.metadata.get("arquivo_hash")
                if hash_doc and vizinho.metadata.get("arquivo_hash") != hash_doc:
                    continue
                partes.append(vizinho.text)
            if len(partes) > 1:
                doc.text = "\n".join(partes)[:2400]
        return selecionados

    def _parse_with_cache(self, question: str) -> ParsedQuery:
        if settings.enable_caching and question in self._parse_cache:
            self._cache_hits += 1
            return self._parse_cache[question].model_copy(deep=True)
        self._cache_misses += 1
        parsed = self.parser.parse(question)
        if settings.enable_caching:
            if len(self._parse_cache) >= _PARSE_CACHE_MAX:
                self._parse_cache.clear()
            self._parse_cache[question] = parsed.model_copy(deep=True)
        return parsed

    def _buscar_vetor(
        self, embedding: Sequence[float], plan: ExecutionPlan
    ) -> List[VectorResult]:
        resultados = self.vector_engine.search_with_metadata(
            embedding, top_k=int(plan.vector.get("top_k", settings.vector_top_k))
        )
        threshold = plan.vector.get("distance_threshold")
        if threshold is not None:
            score_minimo = 1.0 - float(threshold)
            filtrados = [r for r in resultados if r.vector_score >= score_minimo]
            # Threshold não pode deixar a síntese faminta: se filtrou
            # abaixo do número de fontes, completa com os melhores
            # restantes acima de um piso mínimo de relevância.
            minimo = settings.ranking_top_n_sources
            if len(filtrados) < minimo:
                restantes = [
                    r for r in resultados
                    if r not in filtrados and r.vector_score >= 0.1
                ]
                filtrados = (filtrados + restantes)[:minimo]
            resultados = filtrados
        return resultados

    def _buscar_sql(
        self, vector_results: List[VectorResult], plan: ExecutionPlan
    ) -> list:
        if plan.strategy == Strategy.HYBRID:
            return self.sql_engine.fetch_hybrid(
                vector_results,
                filters=plan.sql.get("filters", {}),
                limit=int(plan.sql.get("limit", settings.sql_default_limit)),
            )
        annoy_ids = [v.annoy_id for v in vector_results] if vector_results else None
        return self.sql_engine.fetch_documents(
            annoy_ids=annoy_ids,
            filters=plan.sql.get("filters", {}),
            limit=int(plan.sql.get("limit", settings.sql_default_limit)),
            strict_mode=bool(plan.sql.get("strict_mode", False)),
        )

    def _execute_sync(
        self, embedding: Sequence[float], plan: ExecutionPlan
    ) -> Tuple[List[VectorResult], list]:
        vector_results: List[VectorResult] = []
        sql_results: list = []
        if plan.vector.get("enabled"):
            vector_results = self._buscar_vetor(embedding, plan)
        if plan.sql.get("enabled"):
            sql_results = self._buscar_sql(vector_results, plan)
        return vector_results, sql_results

    def _execute_async(
        self, embedding: Sequence[float], plan: ExecutionPlan
    ) -> Tuple[List[VectorResult], list]:
        # Híbrido depende dos ids vetoriais: vetor primeiro, SQL depois.
        # SQL-only e vector-only rodam direto, sem espera desnecessária.
        if plan.strategy == Strategy.HYBRID:
            vector_future = self.thread_pool.submit(
                self._buscar_vetor, embedding, plan
            )
            vector_results = vector_future.result(timeout=30.0)
            sql_future = self.thread_pool.submit(
                self._buscar_sql, vector_results, plan
            )
            return vector_results, sql_future.result(timeout=30.0)

        vector_future = (
            self.thread_pool.submit(self._buscar_vetor, embedding, plan)
            if plan.vector.get("enabled")
            else None
        )
        sql_future = (
            self.thread_pool.submit(self._buscar_sql, [], plan)
            if plan.sql.get("enabled")
            else None
        )
        vector_results = vector_future.result(timeout=30.0) if vector_future else []
        sql_results = sql_future.result(timeout=30.0) if sql_future else []
        return vector_results, sql_results

    # ------------------------------------------------------------------
    def _update_metrics(self, plan: ExecutionPlan, start_time: float) -> None:
        exec_time = time.time() - start_time
        with self._metrics_lock:
            metrics = self._performance_metrics
            metrics["total_queries"] += 1
            metrics["avg_execution_time"] = (
                metrics["avg_execution_time"] * (metrics["total_queries"] - 1)
                + exec_time
            ) / metrics["total_queries"]
            strategy = plan.strategy.value
            metrics["strategy_distribution"][strategy] = (
                metrics["strategy_distribution"].get(strategy, 0) + 1
            )

    def _handle_error(
        self, error: Exception, question: str, start_time: float
    ) -> QueryResult:
        return QueryResult(
            answer={
                "text": f"Erro ao processar sua pergunta: {error}",
                "formatted": {"error": str(error)},
                "confidence": 0.0,
            },
            documents=[],
            execution_plan=ExecutionPlan(
                strategy=Strategy.VECTOR_ONLY,
                vector={"enabled": False},
                sql={"enabled": False},
            ),
            metrics={"error": str(error), "question": question},
            errors=[str(error)],
            execution_time_ms=max(0.0, (time.time() - start_time) * 1000),
        )

    def get_performance_report(self) -> Dict[str, Any]:
        with self._metrics_lock:
            base = {
                **self._performance_metrics,
                "strategy_distribution": dict(
                    self._performance_metrics["strategy_distribution"]
                ),
            }
        return {
            **base,
            "vector_engine": self.vector_engine.get_performance_metrics(),
            "cache_efficiency": {
                "parse_cache_hits": self._cache_hits,
                "parse_cache_misses": self._cache_misses,
            },
        }

    def clear_caches(self) -> None:
        self._parse_cache.clear()
        self.vector_engine.clear_cache()

    def close(self) -> None:
        pool = getattr(self, "thread_pool", None)
        if pool is not None:
            pool.shutdown(wait=False)
            self.thread_pool = None  # type: ignore[assignment]

    def __del__(self):  # último recurso; prefira close()
        try:
            self.close()
        except Exception:
            # Não engolir silencioso (Bandit B110): erro de fechamento
            # vira mistério em produção sem um rastro em debug.
            logger.debug("falha ao fechar QueryEngine no __del__", exc_info=True)
