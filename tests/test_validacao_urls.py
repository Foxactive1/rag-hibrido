"""Triagem Bandit (B310): validação de esquema/host das URLs de embedder.

A URL vem do ambiente, não do usuário; a correção é falhar fechado para
esquema inesperado (file:, ftp:) e, na API externa, http fora de localhost
(que vazaria a chave do provedor em texto claro).
"""
import pytest

from api_embedder import ApiEmbedder, EmbedderUnavailable as ApiIndisponivel
from ollama_embedder import OllamaEmbedder, EmbedderUnavailable as OllamaIndisponivel


def test_api_aceita_https_externo():
    emb = ApiEmbedder(api_key="fake", api_url="https://api.jina.ai/v1/embeddings")
    assert emb.api_url.startswith("https://")


def test_api_aceita_http_localhost():
    emb = ApiEmbedder(api_key="fake", api_url="http://localhost:8080/v1/embeddings")
    assert emb.api_url.startswith("http://localhost")


@pytest.mark.parametrize("url", [
    "http://api.exemplo.com/v1/embeddings",   # http externo: chave em claro
    "file:///etc/passwd",
    "ftp://api.exemplo.com/embeddings",
    "api.jina.ai/v1/embeddings",              # sem esquema
])
def test_api_recusa_esquema_inseguro(url):
    with pytest.raises(ApiIndisponivel):
        ApiEmbedder(api_key="fake", api_url=url)


def test_ollama_aceita_http_local_e_https():
    assert OllamaEmbedder(base_url="http://localhost:11434").base_url.endswith("11434")
    assert OllamaEmbedder(base_url="https://ollama.exemplo.com").base_url.startswith("https://")


@pytest.mark.parametrize("url", [
    "file:///etc/passwd",
    "ftp://localhost:11434",
    "localhost:11434",                        # sem esquema
])
def test_ollama_recusa_esquema_inseguro(url):
    with pytest.raises(OllamaIndisponivel):
        OllamaEmbedder(base_url=url)
