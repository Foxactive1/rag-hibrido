"""Testes do embedder via API sem rede: urlopen fake gravando o payload.
A prova contra a Jina de verdade exige a chave do dono do projeto.
"""
import json
import os
import urllib.error

import pytest

import api_embedder
from api_embedder import ApiEmbedder, EmbedderUnavailable


class RespostaFake:
    def __init__(self, payload):
        self._corpo = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._corpo


@pytest.fixture
def chamadas(monkeypatch):
    registradas = []

    def urlopen_fake(req, timeout=None):
        payload = json.loads(req.data.decode())
        registradas.append((req.full_url, dict(req.headers), payload))
        return RespostaFake({
            "data": [
                {"index": i, "embedding": [0.1 * (i + 1)] * 1024}
                for i in range(len(payload["input"]))
            ]
        })

    monkeypatch.setattr(api_embedder.urllib.request, "urlopen", urlopen_fake)
    return registradas


def test_sem_chave_erro_claro(monkeypatch):
    monkeypatch.delenv("EMBED_API_KEY", raising=False)
    monkeypatch.delenv("JINA_API_KEY", raising=False)
    with pytest.raises(EmbedderUnavailable, match="JINA_API_KEY"):
        ApiEmbedder()


def test_query_e_passage_usam_tasks_da_jina(chamadas):
    emb = ApiEmbedder(api_key="jina_fake")
    assert emb.dimension == 1024  # conhecida, sem chamada de rede
    vetor = emb.embed("o que é Python?")
    assert len(vetor) == 1024
    emb.embed_many(["chunk um", "chunk dois"])
    tasks = [payload["task"] for _, _, payload in chamadas]
    assert tasks == ["retrieval.query", "retrieval.passage"]
    url, headers, payload = chamadas[0]
    assert url == "https://api.jina.ai/v1/embeddings"
    assert headers["Authorization"] == "Bearer jina_fake"
    assert payload["model"] == "jina-embeddings-v3"


def test_lotes_de_32(chamadas):
    emb = ApiEmbedder(api_key="jina_fake")
    vetores = emb.embed_many([f"texto {i}" for i in range(300)])
    assert len(vetores) == 300
    tamanhos = [len(payload["input"]) for _, _, payload in chamadas]
    assert tamanhos == [32] * 9 + [12]


def test_chave_recusada_erro_claro(monkeypatch):
    def urlopen_401(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 401, "unauthorized", {}, None)

    monkeypatch.setattr(api_embedder.urllib.request, "urlopen", urlopen_401)
    with pytest.raises(EmbedderUnavailable, match="recusou a chave"):
        ApiEmbedder(api_key="errada").embed("oi")


def test_build_embedder_api(monkeypatch):
    monkeypatch.setenv("EMBEDDER", "api")
    monkeypatch.setenv("JINA_API_KEY", "jina_fake")
    from embedder import build_embedder

    assert isinstance(build_embedder(), ApiEmbedder)


@pytest.mark.skipif(
    not os.getenv("JINA_API_KEY"),
    reason="sem JINA_API_KEY: integração real não executada",
)
def test_integracao_jina_real():
    emb = ApiEmbedder()
    pergunta = emb.embed("Quais projetos de automação com IA foram desenvolvidos?")
    relevante = emb.embed_many(
        ["Plataforma de automação em saúde com IA conversacional e triagem."]
    )[0]
    irrelevante = emb.embed_many(
        ["A declaração switch em C++ testa a variável contra constantes."]
    )[0]
    cos = lambda a, b: sum(x * y for x, y in zip(a, b)) / (
        (sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5)
    )
    assert cos(pergunta, relevante) > cos(pergunta, irrelevante)


def test_chave_com_quebra_de_linha_e_aparada(chamadas):
    # Regressão Render: chave colada no painel com \n no fim derrubava o
    # deploy com "Invalid header value" no Authorization.
    emb = ApiEmbedder(api_key="  jina_fake\n")
    emb.embed("oi")
    _, headers, _ = chamadas[0]
    assert headers["Authorization"] == "Bearer jina_fake"
