"""Regressão da auditoria da metade lexical (2026-12-31).

Sintoma: no híbrido, filtro de metadado divergente/errado (ex.: caixa
diferente vinda do parser LLM) zerava candidatos vetoriais válidos, sem
erro nem log — a resposta saía vazia com fonte boa na mão. O conserto
mínimo: fallback anti-zero para o vetor puro + log de contagens por
metade (sem texto, filtro ou segredo).
"""
import logging

from pg_engine import NeonSQLEngine
from sql_engine import SQLEngine
from tipos import Document, Strategy, VectorResult


def _engine_sqlite():
    engine = SQLEngine()
    engine.add_document(
        "logistica reversa", {"categoria": "logistica"},
        annoy_id=0, document_id=1,
    )
    engine.add_document(
        "vendas", {"categoria": "comercial"}, annoy_id=1, document_id=2,
    )
    return engine


def test_filtro_divergente_nao_zera_candidato_vetorial(caplog):
    engine = _engine_sqlite()
    vetor = [VectorResult(annoy_id=0, vector_score=0.9)]
    with caplog.at_level(logging.INFO, logger="sql_engine"):
        docs = engine.fetch_hybrid(
            vetor, filters={"categoria": "Logistica"}, limit=10
        )
    assert [d.document_id for d in docs] == [1]
    assert docs[0].score == 0.9
    assert docs[0].retrieval_source == Strategy.VECTOR_ONLY
    assert "candidatos_vetor=1" in caplog.text
    assert "apos_filtro=0" in caplog.text
    assert "fallback_anti_zero=sim" in caplog.text
    assert "Logistica" not in caplog.text  # valor do filtro não vaza


def test_um_filtro_errado_entre_dois_nao_zera(caplog):
    engine = _engine_sqlite()
    vetor = [VectorResult(annoy_id=0, vector_score=0.9)]
    docs = engine.fetch_hybrid(
        vetor,
        filters={"categoria": "logistica", "ano": 1999},
        limit=10,
    )
    assert [d.document_id for d in docs] == [1]


def test_filtro_que_casa_preserva_comportamento(caplog):
    engine = _engine_sqlite()
    vetor = [
        VectorResult(annoy_id=0, vector_score=0.9),
        VectorResult(annoy_id=1, vector_score=0.8),
    ]
    with caplog.at_level(logging.INFO, logger="sql_engine"):
        docs = engine.fetch_hybrid(
            vetor, filters={"categoria": "logistica"}, limit=10
        )
    assert [d.document_id for d in docs] == [1]
    assert docs[0].retrieval_source == Strategy.HYBRID
    assert "candidatos_vetor=2" in caplog.text
    assert "apos_filtro=1" in caplog.text
    assert "fallback_anti_zero=nao" in caplog.text


def test_sem_candidato_vetorial_sem_fallback():
    engine = _engine_sqlite()
    docs = engine.fetch_hybrid(
        [VectorResult(annoy_id=99, vector_score=0.9)],
        filters={"categoria": "Logistica"},
        limit=10,
    )
    assert docs == []  # id inexistente continua vazio, sem inventar fonte


def test_pg_engine_tambem_tem_fallback_e_log(caplog, monkeypatch):
    engine = NeonSQLEngine.__new__(NeonSQLEngine)
    doc = Document(
        document_id=1, annoy_id=0, text="logistica reversa",
        metadata={"categoria": "logistica"},
        retrieval_source=Strategy.HYBRID,
    )
    chamadas = []

    def fetch_fake(annoy_ids=None, filters=None, limit=100, strict_mode=False):
        chamadas.append(filters)
        return [] if filters else [doc]

    monkeypatch.setattr(engine, "fetch_documents", fetch_fake)
    with caplog.at_level(logging.INFO, logger="pg_engine"):
        docs = engine.fetch_hybrid(
            [{"annoy_id": 0, "vector_score": 0.9}],
            filters={"categoria": "Logistica"},
            limit=10,
        )
    assert [d.document_id for d in docs] == [1]
    assert docs[0].retrieval_source == Strategy.VECTOR_ONLY
    assert chamadas == [{"categoria": "Logistica"}, None]
    assert "fallback_anti_zero=sim" in caplog.text
