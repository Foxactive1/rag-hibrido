"""Tipos compartilhados do motor de busca híbrida.

Correções: validadores no estilo Pydantic v2 (``field_validator``),
``metadata`` com default, timestamp com timezone e ``ExecutionPlan``
com defaults para os blocos vector/sql.
"""
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class Intent(str, Enum):
    FACTUAL = "factual"
    EXPLORATORY = "exploratory"
    PROCEDURAL = "procedural"
    GENERAL = "general"


class Strategy(str, Enum):
    HYBRID = "hybrid"
    SQL_ONLY = "sql_only"
    VECTOR_ONLY = "vector_only"


class ParsedQuery(BaseModel):
    intent: Intent
    semantic_query: Optional[str] = None
    sql_filters: Dict[str, Any] = Field(default_factory=dict)
    entities: List[Dict[str, Any]] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)

    @field_validator("sql_filters")
    @classmethod
    def validate_filters(cls, v: Dict[str, Any]) -> Dict[str, Any]:
        # Remove valores nulos; a sanitização de chaves/valores acontece
        # no NLParser e, de novo, no SQLEngine (defesa em profundidade).
        return {k: val for k, val in v.items() if val is not None}


class VectorResult(BaseModel):
    annoy_id: int
    vector_score: float
    embedding_distance: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Document(BaseModel):
    document_id: int
    annoy_id: int
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    score: float = 0.0
    retrieval_source: Strategy
    retrieval_time: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ExecutionPlan(BaseModel):
    strategy: Strategy
    vector: Dict[str, Any] = Field(default_factory=dict)
    sql: Dict[str, Any] = Field(default_factory=dict)


class QueryResult(BaseModel):
    answer: Dict[str, Any]
    documents: List[Document]
    execution_plan: ExecutionPlan
    metrics: Dict[str, Any]
    errors: List[str] = Field(default_factory=list)
    execution_time_ms: float


class CacheKey(BaseModel):
    question_hash: str
    intent: Intent
    filters_hash: str
