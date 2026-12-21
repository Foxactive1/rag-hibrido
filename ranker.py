"""Rankeamento com fusão de fontes (vetorial + SQL).

Correções:
- ``borda_count`` e ``comb_sum`` implementados (eram referenciados e
  não existiam: o Ranker nem instanciava).
- Scores finais normalizados para [0, 1] em TODOS os métodos, para a
  confiança do AnswerBuilder ser comparável entre fusões (antes o RRF
  gerava ~0,03 e derrubava a confiança para ~0,32).
- Recência segura: sem divisão por zero nem score negativo quando o
  timestamp é o ano corrente ou futuro.
- Relevância SQL lida de ``metadata['relevance']`` (clamp 0..1) em vez
  de constante silenciosa; sem o campo, vale 1.0 (passou no filtro).
"""
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from config import settings
from tipos import Document, ExecutionPlan, Strategy, VectorResult


def _clamp01(valor: float) -> float:
    return max(0.0, min(1.0, float(valor)))


class Ranker:
    """Sistema de rankeamento com múltiplas estratégias de fusão."""

    def __init__(self, fusion_method: Optional[str] = None):
        self.fusion_method = fusion_method or settings.ranking_fusion_method
        self._fusion_strategies = {
            "weighted_sum": self._weighted_sum_fusion,
            "reciprocal_rank": self._reciprocal_rank_fusion,
            "borda_count": self._borda_count_fusion,
            "comb_sum": self._comb_sum_fusion,
        }
        if self.fusion_method not in self._fusion_strategies:
            raise ValueError(
                f"Método de fusão desconhecido: {self.fusion_method!r}. "
                f"Opções: {sorted(self._fusion_strategies)}"
            )

    def rank(
        self,
        vector_results: List[VectorResult],
        sql_results: List[Document],
        plan: ExecutionPlan,
    ) -> List[Document]:
        if not vector_results and sql_results:
            for doc in sql_results:
                if doc.score == 0.0:
                    doc.score = self._extract_document_features(doc)["sql_relevance"]
            return sorted(sql_results, key=lambda d: d.score, reverse=True)
        if not sql_results and vector_results:
            return self._rank_by_vector_only(vector_results)
        if not vector_results and not sql_results:
            return []
        fusion = self._fusion_strategies[self.fusion_method]
        return fusion(vector_results, sql_results, plan)

    # ------------------------------------------------------------------
    # Fusões (todas devolvem score em [0, 1])
    # ------------------------------------------------------------------
    def _weighted_sum_fusion(
        self,
        vector_results: List[VectorResult],
        sql_results: List[Document],
        plan: ExecutionPlan,
    ) -> List[Document]:
        vector_scores = {vr.annoy_id: vr.vector_score for vr in vector_results}
        weights = plan.vector.get("weights", {})
        sql_weight = float(weights.get("sql_weight", 0.5))
        vector_weight = float(weights.get("vector_weight", 0.5))
        total = sql_weight + vector_weight or 1.0

        for doc in sql_results:
            # Cosseno em [-1, 1] vira [0, 1] para somar com a relevância.
            vector_score = _clamp01((vector_scores.get(doc.annoy_id, 0.0) + 1.0) / 2.0)
            sql_relevance = self._extract_document_features(doc)["sql_relevance"]
            doc.score = _clamp01(
                (vector_score * vector_weight + sql_relevance * sql_weight) / total
            )
        return sorted(sql_results, key=lambda d: d.score, reverse=True)

    def _reciprocal_rank_fusion(
        self,
        vector_results: List[VectorResult],
        sql_results: List[Document],
        plan: ExecutionPlan,
    ) -> List[Document]:
        vector_ranking = {vr.annoy_id: i + 1 for i, vr in enumerate(vector_results)}
        sql_ranking = {doc.annoy_id: i + 1 for i, doc in enumerate(sql_results)}
        maximo = 2.0 / 61.0  # melhor caso: rank 1 nas duas fontes
        for doc in sql_results:
            vector_rank = vector_ranking.get(doc.annoy_id, len(vector_results) + 1)
            sql_rank = sql_ranking.get(doc.annoy_id, len(sql_results) + 1)
            rrf = 1.0 / (60 + vector_rank) + 1.0 / (60 + sql_rank)
            doc.score = _clamp01(rrf / maximo)
        return sorted(sql_results, key=lambda d: d.score, reverse=True)

    def _borda_count_fusion(
        self,
        vector_results: List[VectorResult],
        sql_results: List[Document],
        plan: ExecutionPlan,
    ) -> List[Document]:
        n_v, n_s = len(vector_results), len(sql_results)
        vector_points = {vr.annoy_id: n_v - i for i, vr in enumerate(vector_results)}
        sql_points = {doc.annoy_id: n_s - i for i, doc in enumerate(sql_results)}
        maximo = float(n_v + n_s) or 1.0
        for doc in sql_results:
            pontos = vector_points.get(doc.annoy_id, 0) + sql_points.get(doc.annoy_id, 0)
            doc.score = _clamp01(pontos / maximo)
        return sorted(sql_results, key=lambda d: d.score, reverse=True)

    def _comb_sum_fusion(
        self,
        vector_results: List[VectorResult],
        sql_results: List[Document],
        plan: ExecutionPlan,
    ) -> List[Document]:
        # CombSUM clássico: soma dos scores normalizados por fonte,
        # multiplicada pelo número de fontes em que o documento aparece.
        vector_scores = {
            vr.annoy_id: _clamp01((vr.vector_score + 1.0) / 2.0)
            for vr in vector_results
        }
        for doc in sql_results:
            fontes = 1  # está no SQL
            soma = self._extract_document_features(doc)["sql_relevance"]
            if doc.annoy_id in vector_scores:
                fontes += 1
                soma += vector_scores[doc.annoy_id]
            doc.score = _clamp01((soma / 2.0) * (fontes / 2.0) * 2.0)
        return sorted(sql_results, key=lambda d: d.score, reverse=True)

    # ------------------------------------------------------------------
    def selecionar_mmr(
        self,
        documentos: List[Document],
        vetores: Optional[Dict[int, Any]] = None,
        n: Optional[int] = None,
        lambda_: Optional[float] = None,
    ) -> List[Document]:
        """Maximal Marginal Relevance: relevância sem repetir o mesmo chunk.

        Sem MMR, as 6 fontes tendem a ser trechos quase idênticos do
        mesmo PDF. A similaridade entre documentos usa os vetores do
        índice quando disponíveis; sem vetor, cai para Jaccard de tokens.
        """
        limite = n or settings.ranking_top_n_sources
        lam = settings.ranking_mmr_lambda if lambda_ is None else lambda_
        candidatos = list(documentos)
        selecionados: List[Document] = []
        while candidatos and len(selecionados) < limite:
            melhor, melhor_valor = None, None
            for doc in candidatos:
                redundancia = max(
                    (self._similaridade(doc, sel, vetores) for sel in selecionados),
                    default=0.0,
                )
                valor = lam * doc.score - (1.0 - lam) * redundancia
                if melhor_valor is None or valor > melhor_valor:
                    melhor, melhor_valor = doc, valor
            selecionados.append(melhor)
            candidatos.remove(melhor)
        return selecionados

    @staticmethod
    def _similaridade(a: Document, b: Document, vetores) -> float:
        if vetores and a.annoy_id in vetores and b.annoy_id in vetores:
            va, vb = vetores[a.annoy_id], vetores[b.annoy_id]
            produto = float(sum(float(x) * float(y) for x, y in zip(va, vb)))
            norma = (sum(float(x) ** 2 for x in va) ** 0.5) * (
                sum(float(y) ** 2 for y in vb) ** 0.5
            )
            return _clamp01(produto / norma) if norma else 0.0
        tokens_a = set(a.text.lower().split())
        tokens_b = set(b.text.lower().split())
        uniao = tokens_a | tokens_b
        return len(tokens_a & tokens_b) / len(uniao) if uniao else 0.0

    def _rank_by_vector_only(self, vector_results: List[VectorResult]) -> List[Document]:
        return [
            Document(
                document_id=vr.annoy_id,
                annoy_id=vr.annoy_id,
                text=str(vr.metadata.get("text", f"Document {vr.annoy_id}")),
                metadata=vr.metadata,
                score=_clamp01((vr.vector_score + 1.0) / 2.0),
                retrieval_source=Strategy.VECTOR_ONLY,
            )
            for vr in sorted(vector_results, key=lambda v: v.vector_score, reverse=True)
        ]

    def _extract_document_features(self, doc: Document) -> Dict[str, float]:
        return {
            "sql_relevance": _clamp01(doc.metadata.get("relevance", 1.0)),
            "recency": self._calculate_recency_score(doc),
            "popularity": _clamp01(doc.metadata.get("popularity", 0.0)),
            "authority": _clamp01(doc.metadata.get("authority", 0.0)),
        }

    def _calculate_recency_score(self, doc: Document) -> float:
        """1.0 para documento do ano corrente, decaindo com a idade."""
        timestamp = doc.metadata.get("timestamp")
        if timestamp is None:
            return 0.5
        try:
            valor = float(timestamp)
        except (TypeError, ValueError):
            return 0.5
        ano_atual = datetime.now(timezone.utc).year
        # Aceita ano (2023) ou epoch em segundos.
        ano_doc = int(valor) if valor < 10_000 else datetime.fromtimestamp(
            valor, tz=timezone.utc
        ).year
        idade = max(0, ano_atual - ano_doc)
        return _clamp01(1.0 / (1.0 + idade))
