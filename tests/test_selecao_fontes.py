"""MMR + vizinhos + 6 fontes: qualidade da seleção, sem rede/banco real."""
from config import settings
from ranker import Ranker
from tipos import Document, Strategy


def _doc(annoy_id, texto, score):
    return Document(document_id=annoy_id + 1, annoy_id=annoy_id, text=texto,
                    metadata={}, score=score,
                    retrieval_source=Strategy.VECTOR_ONLY)


def test_padrao_seis_fontes():
    assert settings.ranking_top_n_sources == 6


def test_mmr_evita_chunks_quase_identicos():
    docs = [
        _doc(0, "automação com ia em clínicas triagem inteligente", 0.90),
        _doc(1, "automação com ia em clínicas triagem inteligente", 0.89),
        _doc(2, "backend python fastapi postgresql apis rest", 0.80),
    ]
    selecionados = Ranker().selecionar_mmr(docs, n=2)
    assert [d.annoy_id for d in selecionados] == [0, 2]


def test_mmr_com_vetores_do_indice():
    docs = [_doc(0, "a", 0.90), _doc(1, "b", 0.89), _doc(2, "c", 0.80)]
    vetores = {0: [1.0, 0.0], 1: [0.99, 0.01], 2: [0.0, 1.0]}
    selecionados = Ranker().selecionar_mmr(docs, vetores=vetores, n=2)
    assert [d.annoy_id for d in selecionados] == [0, 2]


def test_vizinhos_do_mesmo_arquivo_entram_no_texto():
    from query_engine import QueryEngine
    from sql_engine import SQLEngine
    from vector_engine import VectorEngine

    sql = SQLEngine()
    for i, texto in enumerate(["antes", "meio", "depois", "outro arquivo"]):
        sql.add_document(texto, {"arquivo_hash": "abc" if i < 3 else "xyz"},
                         annoy_id=i, document_id=i + 1)
    engine = QueryEngine(sql_engine=sql, vector_engine=VectorEngine(),
                         enable_async=False)
    meio = _doc(1, "meio", 0.9)
    meio.metadata = {"arquivo_hash": "abc"}
    selecionados = engine._selecionar_fontes([meio])
    assert selecionados[0].text == "antes\nmeio\ndepois"
