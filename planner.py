"""Planejador estratégico: intent + filtros viram estratégia de busca.

Correções:
- Import do ``Intent`` (faltava: ``plan()`` quebrava com NameError).
- Regras, threshold e pesos para o intent ``procedural``.
"""
from typing import Any, Dict, Optional

from config import settings
from tipos import ExecutionPlan, Intent, ParsedQuery, Strategy


class QueryPlanner:
    """Planejador estratégico com regras baseadas em contexto."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or settings.intent_priorities
        self._strategy_rules = self._load_strategy_rules()

    def _load_strategy_rules(self) -> Dict[str, Dict[str, Any]]:
        return {
            "factual": {
                "prefer_sql": True,
                "sql_limit_multiplier": 2.0,
                "vector_top_k_multiplier": 0.5,
            },
            "exploratory": {
                "prefer_sql": False,
                "sql_limit_multiplier": 0.5,
                "vector_top_k_multiplier": 2.0,
            },
            "procedural": {
                "prefer_sql": False,
                "sql_limit_multiplier": 0.75,
                "vector_top_k_multiplier": 1.5,
            },
            "general": {
                "prefer_sql": None,
                "sql_limit_multiplier": 1.0,
                "vector_top_k_multiplier": 1.0,
            },
        }

    def plan(self, parsed: ParsedQuery) -> ExecutionPlan:
        has_sql = bool(parsed.sql_filters)
        has_semantic = bool(parsed.semantic_query)

        strategy = self._determine_strategy(has_sql, has_semantic, parsed.intent)
        rules = self._strategy_rules.get(parsed.intent.value, {})

        return ExecutionPlan(
            strategy=strategy,
            vector={
                "enabled": strategy in (Strategy.HYBRID, Strategy.VECTOR_ONLY),
                "top_k": self._calculate_top_k(strategy, rules),
                "weights": self.config.get(
                    parsed.intent.value,
                    {"sql_weight": 0.5, "vector_weight": 0.5},
                ),
                # Distância máxima aceita; o QueryEngine converte para
                # score mínimo (1 - threshold) e filtra os resultados.
                "distance_threshold": self._get_distance_threshold(parsed.intent),
            },
            sql={
                "enabled": strategy in (Strategy.HYBRID, Strategy.SQL_ONLY),
                "filters": parsed.sql_filters,
                "limit": self._calculate_sql_limit(strategy, rules),
                "strict_mode": parsed.intent == Intent.FACTUAL,
                "join_strategy": self._get_join_strategy(strategy),
            },
        )

    def _determine_strategy(
        self, has_sql: bool, has_semantic: bool, intent: Intent
    ) -> Strategy:
        if not has_sql and not has_semantic:
            raise ValueError("Query must have either SQL filters or semantic content")
        if has_sql and has_semantic:
            return Strategy.HYBRID
        if has_sql:
            return Strategy.SQL_ONLY
        return Strategy.VECTOR_ONLY

    def _calculate_top_k(self, strategy: Strategy, rules: Dict[str, Any]) -> int:
        base_k = settings.vector_top_k
        multiplier = rules.get("vector_top_k_multiplier", 1.0)
        if strategy == Strategy.VECTOR_ONLY:
            return max(1, int(base_k * multiplier * 1.5))
        if strategy == Strategy.HYBRID:
            return max(1, int(base_k * multiplier))
        return base_k

    def _calculate_sql_limit(self, strategy: Strategy, rules: Dict[str, Any]) -> int:
        base_limit = settings.sql_default_limit
        multiplier = rules.get("sql_limit_multiplier", 1.0)
        if strategy == Strategy.SQL_ONLY:
            return max(1, int(base_limit * multiplier * 2.0))
        if strategy == Strategy.HYBRID:
            return max(1, int(base_limit * multiplier))
        return base_limit

    def _get_distance_threshold(self, intent: Intent) -> float:
        # Distância = 1 - cosseno. Factual exige proximidade (distância
        # pequena); exploratório aceita vizinhos mais distantes. Os
        # valores originais estavam invertidos em relação a essa leitura
        # e, como o threshold nunca era aplicado, ninguém percebeu.
        # Recalibrado para embeddings semânticos reais (Jina/Ollama):
        # cosseno útil fica entre ~0,25 e ~0,85. Os valores anteriores
        # eram da era do hashing, cujos scores inflados passavam de 0,7
        # até para documento irrelevante; com eles, pergunta factual
        # voltava com 1 fonte só em produção.
        thresholds = {
            Intent.FACTUAL: 0.75,
            Intent.EXPLORATORY: 0.9,
            Intent.PROCEDURAL: 0.85,
            Intent.GENERAL: 0.85,
        }
        return thresholds.get(intent, 0.85)

    def _get_join_strategy(self, strategy: Strategy) -> str:
        return "inner" if strategy == Strategy.HYBRID else "none"
