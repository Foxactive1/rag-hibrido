"""Demo executável de ponta a ponta, offline.

Correções em relação ao main enviado:
- Nada de embedding aleatório: a pergunta é embeddada com o
  HashingEmbedder (demo lexical) e os documentos de exemplo são
  ingeridos de verdade no SQLite e no índice vetorial, com o mesmo
  ``annoy_id`` ligando as duas fontes.
- Sem ``GROQ_API_KEY``, o NLParser cai para o fallback e a demo roda
  mesmo assim; com a chave no ambiente/.env, o parsing usa a LLM.
- ``main_async`` reutiliza o mesmo engine montado (antes criava um
  QueryEngine padrão, que carregava o índice mock).
"""
import asyncio

from answer_builder import AnswerBuilder
from embedder import HashingEmbedder
from nl_parser import NLParser
from planner import QueryPlanner
from query_engine import QueryEngine
from ranker import Ranker
from sql_engine import SQLEngine
from vector_engine import VectorEngine

DIMENSION = 384

DOCUMENTOS_EXEMPLO = [
    {
        "text": "As vendas de 2023 cresceram 18% sobre o ano anterior. "
        "O canal online respondeu pela maior parte do crescimento.",
        "metadata": {"ano": 2023, "categoria": "vendas", "author": "InNovaIdeia"},
    },
    {
        "text": "Machine learning é o campo que treina modelos a partir de dados. "
        "Os modelos aprendem padrões e fazem previsões em dados novos.",
        "metadata": {"categoria": "conceito", "author": "InNovaIdeia"},
    },
    {
        "text": "Para implementar um chatbot RAG, indexe os documentos, "
        "recupere os trechos relevantes e gere a resposta com citações. "
        "Valide a recuperação antes de ligar a geração.",
        "metadata": {"categoria": "tutorial", "author": "InNovaIdeia"},
    },
    {
        "text": "Documentos sobre inteligência artificial publicados em 2022 "
        "destacam agentes, recuperação híbrida e avaliação de respostas.",
        "metadata": {"ano": 2022, "categoria": "ia", "author": "InNovaIdeia"},
    },
]


def build_engine(enable_async: bool = True) -> tuple[QueryEngine, HashingEmbedder]:
    embedder = HashingEmbedder(dimension=DIMENSION)
    sql_engine = SQLEngine(db_path=":memory:")
    vector_engine = VectorEngine(dimension=DIMENSION)

    textos = [doc["text"] for doc in DOCUMENTOS_EXEMPLO]
    ids = vector_engine.add_embeddings(
        embedder.embed_many(textos),
        metadatas=[{**doc["metadata"], "text": doc["text"]} for doc in DOCUMENTOS_EXEMPLO],
    )
    for annoy_id, doc in zip(ids, DOCUMENTOS_EXEMPLO):
        sql_engine.add_document(
            text=doc["text"],
            metadata=doc["metadata"],
            annoy_id=annoy_id,
            document_id=annoy_id + 1,
        )

    engine = QueryEngine(
        parser=NLParser(),
        planner=QueryPlanner(),
        vector_engine=vector_engine,
        sql_engine=sql_engine,
        ranker=Ranker(fusion_method="weighted_sum"),
        answer_builder=AnswerBuilder(),
        enable_async=enable_async,
        max_workers=4,
    )
    return engine, embedder


def main() -> None:
    engine, embedder = build_engine(enable_async=True)
    test_queries = [
        "Quais foram as vendas do ano 2023?",
        "Explique o conceito de machine learning",
        "Como implementar um chatbot RAG?",
        "Documentos sobre inteligência artificial publicados em 2022",
    ]
    try:
        for query in test_queries:
            print(f"\n{'=' * 60}\nQuery: {query}\n{'=' * 60}")
            result = engine.query(query, embedder.embed(query))
            print(f"Estratégia: {result.execution_plan.strategy.value}")
            print(f"Resposta: {result.answer['text'][:200]}...")
            print(f"Fontes: {len(result.documents)} documentos")
            print(f"Tempo: {result.execution_time_ms:.2f}ms")
            print(f"Confiança: {result.answer['confidence']:.2%}")
            if result.documents:
                top_doc = result.documents[0]
                print("\nTop fonte:")
                print(f"  ID: {top_doc.document_id}")
                print(f"  Score: {top_doc.score:.4f}")
                print(f"  Trecho: {top_doc.text[:150]}...")

        print(f"\n{'=' * 60}\nRELATÓRIO DE PERFORMANCE\n{'=' * 60}")
        report = engine.get_performance_report()
        print(f"Total queries: {report['total_queries']}")
        print(f"Tempo médio: {report['avg_execution_time']:.2f}s")
        print(f"Distribuição estratégias: {report['strategy_distribution']}")
    finally:
        engine.close()


async def main_async() -> None:
    """Exemplo de uso assíncrono com o mesmo engine da demo."""
    engine, embedder = build_engine(enable_async=True)
    queries = [
        "Quais foram as vendas do ano 2023?",
        "Explique o conceito de machine learning",
        "Como implementar um chatbot RAG?",
    ]
    try:
        results = await asyncio.gather(
            *[engine.aquery(q, embedder.embed(q)) for q in queries]
        )
        for i, result in enumerate(results, 1):
            print(f"Query {i}: {result.execution_time_ms:.2f}ms")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
    # asyncio.run(main_async())
