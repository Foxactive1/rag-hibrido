import pytest
import requests

from web_search_service import AgentAPIGateClient, AgentAPIGateError


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status = payload, status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError("http error")

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def get(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.response


def test_search_sends_auth_and_query():
    session = FakeSession(FakeResponse({"data": [{
        "title": "MCP", "url": "https://example.com/mcp",
        "snippet": "Model Context Protocol"
    }]}))
    client = AgentAPIGateClient("test-key", session=session, enabled=True)
    results = client.search("MCP servers")
    assert len(results) == 1
    assert results[0]["source"] == "agentapigate_google"
    assert results[0]["url"] == "https://example.com/mcp"
    args, kwargs = session.calls[0]
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert kwargs["params"]["q"] == "MCP servers"


def test_normalize_deduplicates_and_rejects_invalid_urls():
    rows = [
        {"url": "https://example.com/a", "snippet": "A"},
        {"url": "https://example.com/a#section", "snippet": "A duplicate"},
        {"url": "javascript:alert(1)", "snippet": "unsafe"},
        {"url": "https://example.com/empty"},
    ]
    results = AgentAPIGateClient.normalize({"data": rows})
    assert len(results) == 1
    assert results[0]["url"] == "https://example.com/a"


def test_disabled_client_does_not_call_provider():
    session = FakeSession(FakeResponse({"data": []}))
    client = AgentAPIGateClient("test-key", session=session, enabled=False)
    assert client.search("query") == []
    assert session.calls == []


def test_provider_failure_is_controlled():
    session = FakeSession(FakeResponse({}, status=503))
    client = AgentAPIGateClient("test-key", session=session, enabled=True)
    with pytest.raises(AgentAPIGateError):
        client.search("query")

def test_search_uses_ttl_cache_for_repeated_query(monkeypatch):
    monkeypatch.setenv("WEB_SEARCH_CACHE_TTL", "300")
    session = FakeSession(FakeResponse({"data": [{
        "title": "MCP", "url": "https://example.com/mcp",
        "snippet": "Protocol"
    }]}))
    client = AgentAPIGateClient("test-key", session=session, enabled=True)
    first = client.search("MCP")
    second = client.search("MCP")
    assert first == second
    assert len(session.calls) == 1




@pytest.mark.parametrize("url", [
    "http://127.0.0.1/admin",
    "http://10.0.0.5/internal",
    "http://[::1]/",
    "https://user:password@example.com/private",
    "http://localhost/",
    "javascript:alert(1)",
])
def test_normalize_rejeita_destinos_locais_e_urls_com_credenciais(url):
    assert AgentAPIGateClient.normalize({
        "data": [{"url": url, "snippet": "conteúdo"}]
    }) == []


def test_search_limita_query_e_quantidade_de_resultados():
    rows = [
        {"url": f"https://example.com/{i}", "snippet": f"resultado {i}"}
        for i in range(8)
    ]
    session = FakeSession(FakeResponse({"data": rows}))
    client = AgentAPIGateClient("test-key", session=session, enabled=True, limit=3)
    results = client.search("x" * 700)
    assert len(results) == 3
    assert len(session.calls[0][1]["params"]["q"]) == 500


def test_hash_de_conteudo_muda_com_texto():
    a = AgentAPIGateClient.normalize({
        "data": [{"url": "https://example.com/a", "snippet": "texto A"}]
    })[0]
    b = AgentAPIGateClient.normalize({
        "data": [{"url": "https://example.com/a", "snippet": "texto B"}]
    })[0]
    assert a["content_hash"] != b["content_hash"]
