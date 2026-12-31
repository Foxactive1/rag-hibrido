"""Testes de regressão: cada bloqueio da análise vira um teste."""
import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pytest

from answer_builder import AnswerBuilder
from embedder import HashingEmbedder
from nl_parser import NLParser, sanitizar_filtros
from planner import QueryPlanner
from query_engine import QueryEngine
from ranker import Ranker
from sql_engine import SQLEngine
from tipos import Document, ExecutionPlan, Intent, ParsedQuery, Strategy, VectorResult
from vector_engine import VectorEngine
from vetor_hibrido import TermuxSafeVectorDB


def doc(doc_id, annoy_id, score=0.0, metadata=None, source=Strategy.HYBRID, text="texto."):
    return Document(
        document_id=doc_id,
        annoy_id=annoy_id,
        text=text,
        metadata=metadata or {},
        score=score,
        retrieval_source=source,
    )


# ----------------------------------------------------------------------
# Planner
# ----------------------------------------------------------------------
@pytest.mark.parametrize("intent", list(Intent))
def test_planner_todos_os_intents(intent):
    plan = QueryPlanner().plan(
        ParsedQuery(intent=intent, semantic_query="pergunta", sql_filters={"ano": 2023})
    )
    assert plan.strategy == Strategy.HYBRID
    assert plan.vector["weights"]["sql_weight"] > 0
    assert plan.sql["strict_mode"] == (intent == Intent.FACTUAL)


def test_planner_estrategias():
    planner = QueryPlanner()
    so_sql = planner.plan(ParsedQuery(intent=Intent.FACTUAL, sql_filters={"ano": 2023}))
    so_vetor = planner.plan(
        ParsedQuery(intent=Intent.EXPLORATORY, semantic_query="conceito")
    )
    assert so_sql.strategy == Strategy.SQL_ONLY
    assert so_vetor.strategy == Strategy.VECTOR_ONLY
    with pytest.raises(ValueError):
        planner.plan(ParsedQuery(intent=Intent.GENERAL))


# ----------------------------------------------------------------------
# Ranker
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "metodo", ["weighted_sum", "reciprocal_rank", "borda_count", "comb_sum"]
)
def test_ranker_todas_as_fusoes(metodo):
    ranker = Ranker(fusion_method=metodo)
    vetor = [VectorResult(annoy_id=0, vector_score=0.9),
             VectorResult(annoy_id=1, vector_score=0.2)]
    sql = [doc(1, 0), doc(2, 1)]
    plan = ExecutionPlan(
        strategy=Strategy.HYBRID,
        vector={"weights": {"sql_weight": 0.5, "vector_weight": 0.5}},
        sql={},
    )
    ranked = ranker.rank(vetor, sql, plan)
    assert ranked[0].annoy_id == 0
    assert all(0.0 <= d.score <= 1.0 for d in ranked)


def test_ranker_metodo_invalido():
    with pytest.raises(ValueError):
        Ranker(fusion_method="inexistente")


def test_ranker_recencia_sem_divisao_por_zero():
    ranker = Ranker()
    ano = datetime.now(timezone.utc).year
    assert ranker._calculate_recency_score(doc(1, 0, metadata={"timestamp": ano})) == 1.0
    assert ranker._calculate_recency_score(
        doc(1, 0, metadata={"timestamp": ano + 5})
    ) == 1.0
    assert 0.0 < ranker._calculate_recency_score(
        doc(1, 0, metadata={"timestamp": ano - 9})
    ) < 0.2


# ----------------------------------------------------------------------
# SQLEngine
# ----------------------------------------------------------------------
def sql_com_docs():
    engine = SQLEngine()  # :memory: precisa funcionar
    engine.add_document("vendas 2023", {"ano": 2023}, annoy_id=0, document_id=1)
    engine.add_document("vendas 2022", {"ano": 2022}, annoy_id=1, document_id=2)
    return engine


def test_sql_memory_e_filtro():
    engine = sql_com_docs()
    assert [d.document_id for d in engine.fetch_documents(
        filters={"ano": 2023}, strict_mode=True)] == [1]


def test_sql_fetch_hybrid_objetos_e_id_zero():
    engine = sql_com_docs()
    vetor = [VectorResult(annoy_id=0, vector_score=0.9),
             VectorResult(annoy_id=1, vector_score=0.8)]
    docs = engine.fetch_hybrid(vetor, filters={"ano": 2023}, limit=10)
    assert [d.document_id for d in docs] == [1]  # id 0 mantido, filtro aplicado
    assert docs[0].score == 0.9
    assert docs[0].retrieval_source == Strategy.HYBRID


def test_sql_injecao_via_chave_de_filtro_bloqueada():
    engine = sql_com_docs()
    chave_maliciosa = "ano')=2023 OR json_extract(metadata,'$.ano"
    with pytest.raises(ValueError):
        engine.fetch_documents(filters={chave_maliciosa: 999}, strict_mode=True)
    with pytest.raises(ValueError):
        engine.fetch_documents(filters={"ano": {"$gt": 0}}, strict_mode=True)


def test_sql_like_escapa_curingas():
    engine = SQLEngine()
    engine.add_document("a", {"categoria": "100%_real"}, annoy_id=0, document_id=1)
    engine.add_document("b", {"categoria": "1000Xreal"}, annoy_id=1, document_id=2)
    docs = engine.fetch_documents(filters={"categoria": "100%_real"}, strict_mode=False)
    assert [d.document_id for d in docs] == [1]


def test_sql_cache_nao_contamina_score():
    engine = sql_com_docs()
    primeira = engine.fetch_documents(filters={"ano": 2023}, strict_mode=True)
    primeira[0].score = 0.123
    segunda = engine.fetch_documents(filters={"ano": 2023}, strict_mode=True)
    assert segunda[0].score == 0.0


# ----------------------------------------------------------------------
# VectorEngine
# ----------------------------------------------------------------------
def test_vector_busca_indice_inteiro_e_cache():
    engine = VectorEngine(dimension=3)
    engine.add_embeddings([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.9, 0.1, 0]])
    # O melhor está no fim do índice; top_k pequeno não pode escondê-lo.
    resultados = engine.search([0, 0, 1], top_k=1)
    assert resultados == [(2, pytest.approx(1.0))]
    engine.search([0, 0, 1], top_k=1)  # segunda vez: cache, sem quebrar com lista
    assert engine.get_performance_metrics()["cache_hits"] == 1


def test_vector_leitura_e_escrita_concorrentes():
    engine = VectorEngine(dimension=3)
    engine.add_embeddings([[1, 0, 0]])

    def inserir_e_buscar(_):
        engine.add_embeddings([[0, 1, 0]])
        return engine.search([1, 0, 0], top_k=1)

    with ThreadPoolExecutor(max_workers=8) as pool:
        resultados = list(pool.map(inserir_e_buscar, range(40)))

    assert len(resultados) == 40
    assert len(engine.index) == 41
    assert all(resultado[0][0] == 0 for resultado in resultados)


def test_vector_dimensao_e_zero():
    engine = VectorEngine(dimension=3)
    engine.add_embeddings([[0, 0, 0], [1, 0, 0]])
    resultados = engine.search([1, 0, 0], top_k=2)
    assert resultados[0][0] == 1
    assert resultados[1][1] == 0.0  # vetor zero: score 0, sem NaN
    with pytest.raises(ValueError):
        engine.search([1, 0], top_k=1)


# ----------------------------------------------------------------------
# NLParser
# ----------------------------------------------------------------------
class _FakeGroq:
    def __init__(self, payload):
        self._payload = payload
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        conteudo = json.dumps(self._payload)
        mensagem = type("M", (), {"content": conteudo})()
        escolha = type("C", (), {"message": mensagem})()
        return type("R", (), {"choices": [escolha]})()


def test_parser_sem_chave_usa_fallback():
    parser = NLParser(client=None)
    parser.client = None  # garante offline mesmo se houver chave no ambiente
    parsed = parser.parse("qualquer pergunta")
    assert parsed.intent == Intent.GENERAL
    assert parsed.confidence == 0.1


def test_parser_sanitiza_saida_da_llm():
    fake = _FakeGroq({
        "intent": "factual",
        "semantic_query": "vendas",
        "sql_filters": {"ano": 2023, "ano')=1 OR 1=1 --": 9, "nested": {"x": 1}},
    })
    parsed = NLParser(client=fake).parse("vendas de 2023?")
    assert parsed.intent == Intent.FACTUAL
    assert parsed.sql_filters == {"ano": 2023}


def test_sanitizar_filtros():
    assert sanitizar_filtros({"a": 1, "b-c": 2, "d": [1]}) == {"a": 1}
    assert sanitizar_filtros("não é dict") == {}


# ----------------------------------------------------------------------
# AnswerBuilder
# ----------------------------------------------------------------------
def test_answer_builder_confianca_e_metricas():
    builder = AnswerBuilder()
    plan = ExecutionPlan(strategy=Strategy.HYBRID, vector={}, sql={})
    docs = [doc(1, 0, score=0.95, text="Primeira frase. Segunda frase!"),
            doc(2, 1, score=0.90, source=Strategy.SQL_ONLY)]
    result = builder.build(docs, "pergunta?", plan, time.time())
    assert 0.0 <= result.answer["confidence"] <= 1.0
    assert result.metrics["hybrid_count"] == 1
    assert result.metrics["sql_count"] == 1
    assert "Primeira frase." in result.answer["text"]  # pontuação preservada


def test_answer_builder_sem_resultados_e_templates(tmp_path):
    arquivo = tmp_path / "templates.json"
    arquivo.write_text(json.dumps({"no_results": "Nada sobre '{question}'."}),
                       encoding="utf-8")
    builder = AnswerBuilder(templates_path=str(arquivo))
    plan = ExecutionPlan(strategy=Strategy.VECTOR_ONLY, vector={}, sql={})
    result = builder.build([], "tema x", plan, time.time())
    assert result.answer["text"] == "Nada sobre 'tema x'."
    assert result.answer["confidence"] == 0.0


# ----------------------------------------------------------------------
# QueryEngine ponta a ponta
# ----------------------------------------------------------------------
def engine_demo(enable_async):
    embedder = HashingEmbedder(dimension=64)
    sql = SQLEngine()
    vetor = VectorEngine(dimension=64)
    textos = [
        "vendas de 2023 cresceram muito no canal online",
        "machine learning treina modelos com dados",
    ]
    ids = vetor.add_embeddings(embedder.embed_many(textos))
    sql.add_document(textos[0], {"ano": 2023}, annoy_id=ids[0], document_id=1)
    sql.add_document(textos[1], {"categoria": "conceito"}, annoy_id=ids[1], document_id=2)

    class ParserFixo(NLParser):
        def parse(self, question):
            return ParsedQuery(
                intent=Intent.FACTUAL,
                semantic_query=question,
                sql_filters={"ano": 2023},
                confidence=0.9,
            )

    engine = QueryEngine(
        parser=ParserFixo(client=None),
        vector_engine=vetor,
        sql_engine=sql,
        enable_async=enable_async,
    )
    return engine, embedder


@pytest.mark.parametrize("enable_async", [False, True])
def test_query_engine_hibrido_ponta_a_ponta(enable_async):
    engine, embedder = engine_demo(enable_async)
    try:
        result = engine.query(
            "vendas de 2023", embedder.embed("vendas de 2023 cresceram")
        )
        assert result.errors == []
        assert result.execution_plan.strategy == Strategy.HYBRID
        assert result.documents and result.documents[0].document_id == 1
        assert engine.get_performance_report()["total_queries"] == 1
    finally:
        engine.close()


def test_query_engine_asyncio_e_erro_tratado():
    engine, embedder = engine_demo(True)
    try:
        result = asyncio.run(engine.aquery("vendas", embedder.embed("vendas")))
        assert result.errors == []
        erro = engine._handle_error(RuntimeError("boom"), "q", time.time())
        assert erro.errors == ["boom"]
        assert erro.execution_plan.strategy == Strategy.VECTOR_ONLY
    finally:
        engine.close()


def test_query_engine_nao_sobrescreve_indice_pronto():
    engine, _ = engine_demo(True)
    try:
        assert engine.vector_engine.get_performance_metrics()["index_size"] == 2
    finally:
        engine.close()


# ----------------------------------------------------------------------
# TermuxSafeVectorDB e embedder
# ----------------------------------------------------------------------
def test_vetor_hibrido_zero_dimensao_e_persistencia(tmp_path):
    caminho = str(tmp_path / "base.json")
    db = TermuxSafeVectorDB(caminho)
    db.adicionar_documentos(["zero", "x"], [[0.0, 0.0], [1.0, 0.0]])
    assert db.buscar_similar([1.0, 0.0], top_k=1) == ["x"]
    with pytest.raises(ValueError):
        db.adicionar_documentos(["y"], [[1.0, 0.0, 0.0]])
    recarregado = TermuxSafeVectorDB(caminho)
    assert recarregado.documentos == ["zero", "x"]
    scores = recarregado.buscar_com_scores([0.0, 0.0], top_k=2)
    assert all(score == 0.0 for score, _, _ in scores)


def test_embedder_deterministico_e_similaridade():
    embedder = HashingEmbedder(dimension=64)
    a = embedder.embed("vendas de 2023 cresceram")
    b = embedder.embed("vendas cresceram em 2023")
    c = embedder.embed("receita de bolo de cenoura")
    assert a == embedder.embed("vendas de 2023 cresceram")
    cos = lambda x, y: sum(i * j for i, j in zip(x, y))
    assert cos(a, b) > cos(a, c)


def test_sql_cria_diretorio_do_banco(tmp_path):
    # Regressão Render: RAG_DB_PATH em pasta inexistente derrubava o deploy
    # com "unable to open database file".
    caminho = tmp_path / "data" / "sub" / "documents.db"
    engine = SQLEngine(db_path=str(caminho))
    engine.add_document("doc", {"ano": 2026}, annoy_id=0, document_id=1)
    assert caminho.exists()
    assert engine.count() == 1


def test_indice_nao_gravavel_nao_derruba_app(tmp_path):
    # Regressão Render: RAG_INDEX_PATH=/var/data/... sem permissão
    # derrubava o deploy no _salvar_indice. Índice é cache: app sobe.
    from app import create_app

    app = create_app(
        db_path=str(tmp_path / "documents.db"),
        index_path="/proc/rag-sem-permissao/vector_index.npy",
        seed_demo=True,
    )
    resposta = app.test_client().get("/health")
    assert resposta.status_code == 200
    assert resposta.get_json()["documentos"] == 4



def test_sql_add_documents_none_annoy_id_usa_document_id():
    engine = SQLEngine()
    ids = engine.add_documents([
        {
            "document_id": 42,
            "annoy_id": None,
            "text": "documento com fallback",
            "metadata": {"origem": "teste"},
            "embedding": [0.1, 0.2],
            "embedding_model": "teste-model",
        }
    ])
    assert ids == [42]
    docs = engine.fetch_documents(annoy_ids=[42], limit=10)
    assert len(docs) == 1
    assert docs[0].document_id == 42
    assert docs[0].annoy_id == 42


def test_sql_add_documents_sem_ids_gera_annoy_id():
    engine = SQLEngine()
    ids = engine.add_documents([
        {"text": "documento sem IDs", "metadata": {}, "embedding": [0.3]}
    ])
    assert len(ids) == 1
    docs = engine.fetch_documents(annoy_ids=ids, limit=10)
    assert len(docs) == 1
    assert docs[0].document_id == ids[0]
    assert docs[0].annoy_id == ids[0]
