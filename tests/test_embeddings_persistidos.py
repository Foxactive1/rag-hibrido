"""Embeddings persistidos: subida lê vetores do banco, sem re-embeddar.

Regressão do 429 da Jina: cada restart frio re-embeddava a base
inteira (1.051 documentos) até estourar a cota e cair no fallback
lexical. Agora só documento novo ou troca de modelo chama o embedder.
"""
from app import BaseConhecimento, identidade_embedder
from embedder import HashingEmbedder


class EmbedderContador(HashingEmbedder):
    def __init__(self, dimension=32):
        super().__init__(dimension=dimension)
        self.chamadas = []

    def embed_many(self, textos):
        self.chamadas.append(len(textos))
        return super().embed_many(textos)


def test_subida_sem_reembeddar(tmp_path):
    db = str(tmp_path / "docs.db")
    idx = str(tmp_path / "idx.npy")
    primeiro = EmbedderContador()
    base = BaseConhecimento(db_path=db, index_path=idx, embedder=primeiro)
    base.ingerir_chunks(["automação com ia", "backend python"], {"arquivo": "x"})
    assert primeiro.chamadas == [2]

    segundo = EmbedderContador()
    base2 = BaseConhecimento(db_path=db, index_path=idx, embedder=segundo)
    assert segundo.chamadas == []  # vetores vieram do banco
    assert base2.sql.count() == 2
    assert base2.vector.index.shape == (2, 32)


def test_so_embedda_faltantes(tmp_path):
    db = str(tmp_path / "docs.db")
    idx = str(tmp_path / "idx.npy")
    base = BaseConhecimento(db_path=db, index_path=idx,
                            embedder=EmbedderContador())
    base.ingerir_chunks(["um", "dois"], {})
    # Documento sem embedding (ex.: ingerido em fallback de outro modelo)
    base.sql.add_document("três", {}, annoy_id=2, document_id=3)

    contador = EmbedderContador()
    base2 = BaseConhecimento(db_path=db, index_path=idx, embedder=contador)
    assert contador.chamadas == [1]
    assert base2.vector.index.shape == (3, 32)
    # E o faltante ficou persistido para a próxima subida
    assert len(base2.sql.fetch_embeddings(identidade_embedder(contador))) == 3


def test_troca_de_modelo_reembedda_uma_vez(tmp_path):
    db = str(tmp_path / "docs.db")
    idx = str(tmp_path / "idx.npy")
    base = BaseConhecimento(db_path=db, index_path=idx,
                            embedder=EmbedderContador(dimension=32))
    base.ingerir_chunks(["um", "dois"], {})

    outro = EmbedderContador(dimension=64)
    base2 = BaseConhecimento(db_path=db, index_path=idx, embedder=outro)
    assert outro.chamadas == [2]
    assert base2.vector.index.shape == (2, 64)


def test_progresso_parcial_sobrevive_a_falha(tmp_path):
    # Se o embedder cair no meio da migração, os grupos já embeddados
    # ficam persistidos e o próximo boot só faz o restante.
    from api_embedder import EmbedderUnavailable

    db = str(tmp_path / "docs.db")
    idx = str(tmp_path / "idx.npy")
    base = BaseConhecimento(db_path=db, index_path=idx,
                            embedder=EmbedderContador())
    base.ingerir_chunks([f"texto {i}" for i in range(130)], {})
    # Apaga os vetores para simular base antiga sem persistência
    with base.sql.get_connection() as conn:
        conn.execute("UPDATE documents SET embedding=NULL, embedding_model=NULL")
        conn.commit()

    class EmbedderQueCai(EmbedderContador):
        def embed_many(self, textos):
            if self.chamadas:
                raise EmbedderUnavailable("429 simulado")
            return super().embed_many(textos)

    try:
        BaseConhecimento(db_path=db, index_path=idx, embedder=EmbedderQueCai())
    except EmbedderUnavailable:
        pass
    persistidos = base.sql.fetch_embeddings(
        identidade_embedder(EmbedderQueCai()))
    assert len(persistidos) == 64  # primeiro grupo gravado antes da queda
