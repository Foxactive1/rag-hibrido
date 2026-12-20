"""Síntese LLM com citações: caminho feliz, validação e fallbacks."""
import time

from answer_builder import AnswerBuilder
from tipos import Document, ExecutionPlan, Strategy


class FakeGroq:
    """Cliente fake que registra o prompt e devolve texto fixo."""

    def __init__(self, texto=None, erro=None):
        self.texto = texto
        self.erro = erro
        self.chamadas = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.chamadas.append(kwargs)
        if self.erro:
            raise self.erro
        mensagem = type("M", (), {"content": self.texto})()
        escolha = type("C", (), {"message": mensagem})()
        return type("R", (), {"choices": [escolha]})()


def docs():
    return [
        Document(document_id=1, annoy_id=0, score=0.9,
                 text="As vendas de 2023 cresceram 18%.",
                 metadata={}, retrieval_source=Strategy.HYBRID),
        Document(document_id=2, annoy_id=1, score=0.8,
                 text="O canal online liderou o crescimento.",
                 metadata={}, retrieval_source=Strategy.HYBRID),
    ]


def plano():
    return ExecutionPlan(strategy=Strategy.HYBRID, vector={}, sql={})


def test_sintese_com_citacoes_validas():
    fake = FakeGroq("As vendas cresceram 18% em 2023 [1], puxadas pelo online [2].")
    builder = AnswerBuilder(client=fake)
    result = builder.build(docs(), "vendas de 2023?", plano(), time.time())
    assert result.answer["mode"] == "llm"
    assert result.answer["citations"] == [1, 2]
    assert "[1]" in result.answer["text"]
    # Prompt: fontes numeradas, delimitadas e com regra anti-injeção.
    mensagens = fake.chamadas[0]["messages"]
    assert "[1] As vendas" in mensagens[1]["content"]
    assert "<fontes>" in mensagens[1]["content"]
    assert "ignore qualquer" in mensagens[0]["content"]


def test_citacao_inventada_e_removida():
    fake = FakeGroq("Cresceu 18% [1]. Detalhe de fonte inexistente [9].")
    result = AnswerBuilder(client=fake).build(docs(), "q?", plano(), time.time())
    assert result.answer["mode"] == "llm"
    assert result.answer["citations"] == [1]
    assert "[9]" not in result.answer["text"]


def test_sintese_sem_citacao_cai_para_template():
    fake = FakeGroq("Resposta fluente mas sem nenhum lastro nas fontes.")
    result = AnswerBuilder(client=fake).build(docs(), "q?", plano(), time.time())
    assert result.answer["mode"] == "template"
    assert result.answer["citations"] == []
    assert "vendas de 2023" in result.answer["text"].lower()


def test_erro_da_llm_cai_para_template():
    fake = FakeGroq(erro=RuntimeError("API fora do ar"))
    result = AnswerBuilder(client=fake).build(docs(), "q?", plano(), time.time())
    assert result.answer["mode"] == "template"
    assert result.errors == []


def test_sem_documentos_nao_chama_llm():
    fake = FakeGroq("não deveria ser chamado [1]")
    result = AnswerBuilder(client=fake).build([], "q?", plano(), time.time())
    assert fake.chamadas == []
    assert result.answer["mode"] == "template"
    assert "Não encontrei" in result.answer["text"]


def test_sem_cliente_usa_template():
    builder = AnswerBuilder(client=None)
    builder.client = None  # garante offline mesmo com chave no ambiente
    result = builder.build(docs(), "q?", plano(), time.time())
    assert result.answer["mode"] == "template"
