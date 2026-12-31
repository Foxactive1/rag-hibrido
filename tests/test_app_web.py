"""Testes da camada web: contrato dos templates, upload e segurança."""
import io

import pytest

from app import create_app
import ingestao
from ingestao import extrair_texto_pdf, fatiar_texto


def pdf_minimo(texto: str) -> bytes:
    """PDF válido de uma página com o texto dado (sem dependências)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({texto}) Tj ET".encode()
    objetos = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    saida = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, corpo in enumerate(objetos, 1):
        offsets.append(len(saida))
        saida += f"{i} 0 obj\n".encode() + corpo + b"\nendobj\n"
    xref = len(saida)
    saida += f"xref\n0 {len(objetos) + 1}\n".encode()
    saida += b"0000000000 65535 f \n"
    for off in offsets:
        saida += f"{off:010d} 00000 n \n".encode()
    saida += (
        f"trailer\n<< /Size {len(objetos) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF"
    ).encode()
    return bytes(saida)


@pytest.fixture()
def cliente(tmp_path):
    app = create_app(
        db_path=str(tmp_path / "docs.db"),
        index_path=str(tmp_path / "index.npy"),
        admin_token="segredo-teste",
        seed_demo=True,
    )
    app.config["TESTING"] = True
    return app.test_client()


def test_paginas_e_health(cliente):
    assert cliente.get("/").status_code == 200
    assert cliente.get("/admin").status_code == 200
    health = cliente.get("/health").get_json()
    assert health["status"] == "ok" and health["documentos"] == 4


def test_chat_contrato_do_template(cliente):
    resp = cliente.post("/api/chat", json={"mensagem": "Quais foram as vendas de 2023?"})
    assert resp.status_code == 200
    dados = resp.get_json()
    for campo in ("resposta", "estrategia_adotada", "fontes_usadas",
                  "tempo_execucao_ms"):
        assert campo in dados
    assert dados["fontes_usadas"] >= 1
    assert "2023" in dados["resposta"]


def test_chat_validacao(cliente):
    assert cliente.post("/api/chat", json={"mensagem": "  "}).status_code == 400
    assert cliente.post("/api/chat", json={}).status_code == 400
    grande = cliente.post("/api/chat", json={"mensagem": "x" * 2001})
    assert grande.status_code == 400
    assert "erro" in grande.get_json()


def _upload(cliente, conteudo, nome="doc.pdf", token="segredo-teste"):
    headers = {"X-Admin-Token": token} if token else {}
    return cliente.post(
        "/admin/upload",
        data={
            "arquivo_pdf": (io.BytesIO(conteudo), nome),
            "categoria": "suporte",
            "autor": "Equipe",
        },
        headers=headers,
        content_type="multipart/form-data",
    )


def test_upload_exige_token(cliente):
    pdf = pdf_minimo("conteudo de teste")
    assert _upload(cliente, pdf, token=None).status_code == 401
    assert _upload(cliente, pdf, token="errado").status_code == 401


def test_upload_pdf_indexa_e_chat_encontra(cliente):
    pdf = pdf_minimo("O prazo de troca do produto e de trinta dias corridos")
    resp = _upload(cliente, pdf, nome="politica.pdf")
    assert resp.status_code == 200
    dados = resp.get_json()
    assert dados["chunks_total"] == 1
    assert cliente.get("/health").get_json()["documentos"] == 5

    chat = cliente.post(
        "/api/chat", json={"mensagem": "qual o prazo de troca do produto?"}
    ).get_json()
    assert "trinta dias" in chat["resposta"]


def test_upload_repetido_nao_duplica(cliente):
    pdf = pdf_minimo("documento repetido para teste de deduplicacao")
    assert _upload(cliente, pdf).get_json()["chunks_total"] == 1
    segunda = _upload(cliente, pdf)
    assert segunda.get_json()["chunks_total"] == 0
    assert cliente.get("/health").get_json()["documentos"] == 5


def test_upload_rejeita_nao_pdf(cliente):
    assert _upload(cliente, b"texto puro", nome="doc.txt").status_code == 400
    # Extensão .pdf mas conteúdo falso: magic bytes barram.
    assert _upload(cliente, b"nao sou pdf", nome="falso.pdf").status_code == 422


def test_persistencia_entre_subidas(tmp_path):
    kwargs = dict(
        db_path=str(tmp_path / "docs.db"),
        index_path=str(tmp_path / "index.npy"),
        admin_token="t",
        seed_demo=False,
    )
    app1 = create_app(**kwargs)
    cliente1 = app1.test_client()
    _upload(cliente1, pdf_minimo("persistencia entre reinicios do servidor"), token="t")

    app2 = create_app(**kwargs)  # "reinicia": relê SQLite + índice .npy
    cliente2 = app2.test_client()
    assert cliente2.get("/health").get_json()["documentos"] == 1
    chat = cliente2.post(
        "/api/chat", json={"mensagem": "persistencia entre reinicios"}
    ).get_json()
    assert "persistencia" in chat["resposta"]


def test_ingestao_fatiamento_e_erros():
    texto = ". ".join(f"Frase numero {i} sobre vendas" for i in range(80)) + "."
    chunks = fatiar_texto(texto, tamanho=300, sobreposicao=50)
    assert len(chunks) > 3
    assert all(len(c) <= 300 for c in chunks)
    assert fatiar_texto("curto") == ["curto"]
    with pytest.raises(ValueError):
        extrair_texto_pdf(b"isto nao e pdf")


def test_pdf_rejeita_excesso_de_paginas(monkeypatch):
    monkeypatch.setattr(ingestao, "MAX_PDF_PAGES", 0)
    with pytest.raises(ValueError, match="páginas"):
        extrair_texto_pdf(pdf_minimo("conteudo"))


def test_pdf_rejeita_excesso_de_texto_extraido(monkeypatch):
    monkeypatch.setattr(ingestao, "MAX_EXTRACTED_CHARS", 3)
    with pytest.raises(ValueError, match="caracteres extraídos"):
        extrair_texto_pdf(pdf_minimo("conteudo maior que o limite"))



def test_startup_usa_hashing_quando_api_de_embeddings_falha(tmp_path, monkeypatch):
    """429 da API não pode derrubar o Flask nem apagar documentos persistidos."""
    import app as modulo_app
    from api_embedder import EmbedderUnavailable
    from embedder import HashingEmbedder
    from sql_engine import SQLEngine

    db_path = str(tmp_path / "docs.db")
    index_path = str(tmp_path / "index.npy")
    sql = SQLEngine(db_path=db_path)
    sql.add_document(
        text="A política de devolução permite troca em trinta dias.",
        metadata={"categoria": "politica"},
        annoy_id=0,
        document_id=1,
    )

    class ApiIndisponivel:
        dimension = 1024

        def embed_many(self, textos):
            raise EmbedderUnavailable(
                "API de embeddings inacessível (HTTP Error 429: Too Many Requests)"
            )

        def embed(self, texto):
            raise EmbedderUnavailable("HTTP 429: Too Many Requests")

    monkeypatch.setenv("EMBEDDER", "api")
    monkeypatch.setenv("EMBEDDER_FALLBACK", "hashing")
    monkeypatch.setattr(modulo_app, "build_embedder", lambda dimension: ApiIndisponivel())

    app = create_app(
        db_path=db_path,
        index_path=index_path,
        seed_demo=False,
    )
    base = app.extensions["rag_base"]

    assert isinstance(base.embedder, HashingEmbedder)
    assert base.sql.count() == 1
    assert base.vector.index is not None
    assert base.vector.index.shape == (1, base.embedder.dimension)
    assert app.test_client().get("/health").get_json()["documentos"] == 1

def test_chat_indexa_resultados_web_automaticamente(tmp_path, monkeypatch):
    import app as modulo_app

    monkeypatch.setenv("WEB_SEARCH_ENABLED", "true")
    monkeypatch.setenv("AAG_API_KEY", "chave-falsa-de-teste")
    resultado_web = {
        "title": "Guia de MCP",
        "url": "https://example.org/guia-mcp",
        "text": "MCP permite conectar modelos de IA a ferramentas externas.",
        "content_hash": "hash-web-teste-001",
        "source": "agentapigate_google",
    }
    monkeypatch.setattr(
        modulo_app.AgentAPIGateClient, "search",
        lambda self, query: [resultado_web],
    )
    app = create_app(
        db_path=str(tmp_path / "web.db"),
        index_path=str(tmp_path / "web.npy"),
        admin_token="teste",
        seed_demo=True,
    )
    cliente = app.test_client()
    resposta = cliente.post(
        "/api/chat", json={"mensagem": "Como funciona o protocolo MCP?"}
    )
    assert resposta.status_code == 200
    assert cliente.get("/health").get_json()["documentos"] == 5
    fontes = resposta.get_json()["fontes"]
    assert any(f.get("url") == "https://example.org/guia-mcp" for f in fontes)


def test_chat_continua_quando_pesquisa_web_falha(tmp_path, monkeypatch):
    import app as modulo_app
    from web_search_service import AgentAPIGateError

    monkeypatch.setenv("WEB_SEARCH_ENABLED", "true")
    monkeypatch.setenv("AAG_API_KEY", "chave-falsa-de-teste")

    def falhar(self, query):
        raise AgentAPIGateError("indisponível")

    monkeypatch.setattr(modulo_app.AgentAPIGateClient, "search", falhar)
    app = create_app(
        db_path=str(tmp_path / "fallback.db"),
        index_path=str(tmp_path / "fallback.npy"),
        seed_demo=True,
    )
    resposta = app.test_client().post(
        "/api/chat", json={"mensagem": "Explique machine learning"}
    )
    assert resposta.status_code == 200
    assert "resposta" in resposta.get_json()
    assert app.extensions["rag_base"].sql.count() == 4



def test_ingestao_em_lote_falha_sem_corromper_indice_ou_documentos(tmp_path):
    from app import BaseConhecimento
    from embedder import HashingEmbedder
    from sql_engine import SQLEngine

    db_path = str(tmp_path / "atomic.db")
    sql = SQLEngine(db_path=db_path)
    sql.add_document(
        text="registro preexistente",
        metadata={"categoria": "teste"},
        annoy_id=99,
        document_id=5,
    )
    base = BaseConhecimento(
        db_path=db_path,
        index_path=str(tmp_path / "atomic.npy"),
        embedder=HashingEmbedder(dimension=1024),
    )
    # O próximo ID vetorial será 0, mas o document_id calculado será 1.
    # Inserimos uma colisão para o segundo item do lote após sincronizar o índice.
    base.sql.add_document(
        text="colisao",
        metadata={"categoria": "teste"},
        annoy_id=100,
        document_id=2,
    )
    tamanho_antes = len(base.vector.index)
    total_antes = base.sql.count()

    with pytest.raises(Exception):
        base.ingerir_chunks(
            ["primeiro chunk", "segundo chunk"],
            {"categoria": "teste", "arquivo_hash": "atomic-hash"},
        )

    assert len(base.vector.index) == tamanho_antes
    assert base.sql.count() == total_antes
    assert not base.ja_ingerido("atomic-hash")
