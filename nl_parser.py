"""Parser de linguagem natural via LLM (Groq), com fallback seguro.

Correções:
- Modelo padrão atualizado (o antigo foi desligado pela Groq) e vindo do
  ``config.settings`` em vez de hardcoded.
- Sem chave/cliente, o parser NÃO quebra na construção: cai para o
  fallback determinístico (intent general). Isso permite rodar a demo
  e os testes sem API.
- Cliente injetável (testes usam um fake, sem rede).
- A saída da LLM é tratada como entrada não confiável: intent inválido
  vira ``general``, filtros só aceitam chaves ``[A-Za-z0-9_]`` e valores
  escalares. É a primeira barreira contra injeção via chave de filtro;
  o SQLEngine repete a validação.
- Confiança é uma heurística documentada, não um 0.95 fixo.
"""
import json
import logging
import os
import re
from typing import Any, Dict, Optional

from config import settings
from tipos import Intent, ParsedQuery

logger = logging.getLogger(__name__)

_CHAVE_VALIDA = re.compile(r"^[A-Za-z0-9_]+$")


def sanitizar_filtros(brutos: Any) -> Dict[str, Any]:
    """Mantém só filtros seguros: chave simples e valor escalar."""
    if not isinstance(brutos, dict):
        return {}
    limpos: Dict[str, Any] = {}
    for chave, valor in brutos.items():
        if not isinstance(chave, str) or not _CHAVE_VALIDA.match(chave):
            logger.warning("Filtro descartado, chave inválida: %r", chave)
            continue
        if valor is None or isinstance(valor, (dict, list)):
            continue
        limpos[chave] = valor
    return limpos


class NLParser:
    """Parser de linguagem natural turbinado por LLM via Groq."""

    def __init__(self, model: Optional[str] = None, client: Any = None):
        self.model = model or settings.groq_parser_model
        self.client = client
        if self.client is None:
            api_key = settings.groq_api_key or os.getenv("GROQ_API_KEY")
            if api_key:
                try:
                    from groq import Groq

                    self.client = Groq(api_key=api_key)
                except Exception as exc:  # pacote ausente etc.: segue sem LLM
                    logger.warning("Groq indisponível, usando fallback: %s", exc)
                    self.client = None

    def parse(self, question: str) -> ParsedQuery:
        """Extrai intent, consulta semântica e filtros SQL da pergunta."""
        if self.client is None:
            return self._fallback(question)

        prompt_sistema = """
        Você é um analisador de rotas de dados. Sua função é receber uma pergunta e retornar APENAS um JSON válido com a seguinte estrutura:
        {
            "intent": "factual|exploratory|procedural|general",
            "semantic_query": "A pergunta original reformulada sem as entidades específicas, otimizada para busca vetorial",
            "sql_filters": {"chave": "valor"}
        }
        Em sql_filters, extraia datas, valores ou categorias aplicáveis a um
        WHERE de SQL, com chaves simples (letras, números e underscore) e
        valores escalares. Deixe vazio {} se não houver.
        Regras de Intent:
        - factual: Busca dados exatos (ex: vendas de 2023, quantidade de itens).
        - exploratory: Busca conceitos (ex: o que é, como funciona).
        - procedural: Busca tutoriais/passo-a-passo.
        - general: qualquer outro caso.
        """

        try:
            response = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": prompt_sistema},
                    {"role": "user", "content": question},
                ],
                model=self.model,
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            dados = json.loads(response.choices[0].message.content)
            if not isinstance(dados, dict):
                raise ValueError("resposta da LLM não é um objeto JSON")

            try:
                intent = Intent(str(dados.get("intent", "general")).lower())
                intent_valido = True
            except ValueError:
                intent = Intent.GENERAL
                intent_valido = False

            semantic = dados.get("semantic_query")
            if not isinstance(semantic, str) or not semantic.strip():
                semantic = question

            filtros = sanitizar_filtros(dados.get("sql_filters", {}))

            # Heurística simples e honesta: intent reconhecido vale mais
            # que intent chutado; filtro extraído aumenta um pouco.
            confidence = 0.85 if intent_valido else 0.4
            if filtros:
                confidence = min(0.95, confidence + 0.05)

            return ParsedQuery(
                intent=intent,
                semantic_query=semantic,
                sql_filters=filtros,
                entities=[],
                confidence=confidence,
            )
        except Exception as exc:
            logger.warning("Erro no parsing LLM, usando fallback: %s", exc)
            return self._fallback(question)

    @staticmethod
    def _fallback(question: str) -> ParsedQuery:
        return ParsedQuery(
            intent=Intent.GENERAL,
            semantic_query=question,
            sql_filters={},
            entities=[],
            confidence=0.1,
        )
