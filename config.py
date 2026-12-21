"""Configurações centrais do motor de busca híbrida.

Correções em relação à versão enviada:
- Pydantic v2 (``SettingsConfigDict`` no lugar da ``class Config`` depreciada).
- Pesos para o intent ``procedural`` (existia no enum, mas não tinha regra).
- Modelos Groq atualizados: ``llama3-8b-8192`` e ``llama3-70b-8192`` foram
  desligados em 30/08/2025 e seus substitutos (``llama-3.1-8b-instant`` e
  ``llama-3.3-70b-versatile``) em 16/08/2026. Os padrões abaixo são os
  substitutos recomendados pela Groq (console.groq.com/docs/deprecations).
  Ambos continuam configuráveis por variável de ambiente.
"""
from typing import Any, Dict, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="allow")

    # Vector Search
    vector_top_k: int = Field(20, description="Número de vizinhos na busca vetorial")
    vector_cache_size: int = Field(1000, description="Tamanho do cache de buscas vetoriais")

    # SQL Engine
    sql_default_limit: int = Field(100, description="Limite padrão de documentos SQL")
    sql_strict_mode: bool = Field(True, description="Modo estrito para queries factuais")

    # Ranking
    ranking_top_n_sources: int = Field(6, description="Número de fontes retornadas")
    ranking_mmr_lambda: float = Field(
        0.7, description="MMR: peso da relevância vs diversidade (0..1)"
    )
    ranking_expand_neighbors: bool = Field(
        True, description="Juntar chunks vizinhos do mesmo arquivo à fonte"
    )
    ranking_fusion_method: str = Field("weighted_sum", description="Método de fusão de scores")

    # Performance
    enable_async: bool = Field(True, description="Habilitar execução assíncrona")
    enable_caching: bool = Field(True, description="Habilitar cache de parsing")

    # API e chaves (nunca hardcode: vêm do ambiente ou do .env)
    groq_api_key: Optional[str] = Field(None, description="Chave da API Groq")
    groq_model: str = Field(
        "openai/gpt-oss-120b", description="Modelo principal da Groq"
    )
    groq_parser_model: str = Field(
        "openai/gpt-oss-20b",
        description="Modelo leve e rápido usado só para parsing de intent",
    )
    enable_llm_synthesis: bool = Field(
        True, description="Sintetizar resposta com LLM e citações quando houver chave"
    )
    synthesis_max_tokens: int = Field(700, description="Teto de tokens da síntese")
    flask_secret_key: Optional[str] = Field(None, description="Chave secreta do Flask")
    admin_token: Optional[str] = Field(
        None,
        description="Token exigido no header X-Admin-Token para upload; "
        "sem ele, upload só é aceito de localhost",
    )

    # Rate limiting. Em produção com múltiplos workers/instâncias, configure
    # Redis compartilhado em RATELIMIT_STORAGE_URI para limites consistentes.
    rate_limit_storage_uri: str = Field("memory://", validation_alias="RATELIMIT_STORAGE_URI", description="Storage do Flask-Limiter")
    api_default_limit: str = Field("120 per minute")
    chat_rate_limit: str = Field("30 per minute")
    upload_rate_limit: str = Field("5 per hour")

    # Prioridades por intent (todos os intents do enum, incluindo procedural)
    intent_priorities: Dict[str, Dict[str, float]] = Field(
        default={
            "factual": {"sql_weight": 0.7, "vector_weight": 0.3},
            "exploratory": {"sql_weight": 0.3, "vector_weight": 0.7},
            "procedural": {"sql_weight": 0.4, "vector_weight": 0.6},
            "general": {"sql_weight": 0.5, "vector_weight": 0.5},
        }
    )


settings = Settings()
