"""Integração opcional de pesquisa web via AgentAPIGate.

Resultados externos são tratados como dados não confiáveis, normalizados,
limitados e indexados com URL/hash para deduplicação e rastreabilidade.
"""
import hashlib
import logging
import os
import threading
import time
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)


class AgentAPIGateError(RuntimeError):
    """Falha controlada na API externa."""


class AgentAPIGateClient:
    ENDPOINT = "https://api.agentapigate.ai/v1/search/google/web"

    def __init__(self, api_key=None, session=None, timeout=(5, 15),
                 limit=5, enabled=None):
        self.api_key = api_key if api_key is not None else os.getenv("AAG_API_KEY")
        self.session = session or requests.Session()
        self.timeout = timeout
        try:
            parsed_limit = int(limit)
        except (TypeError, ValueError):
            parsed_limit = 5
        self.limit = max(1, min(parsed_limit, 10))
        try:
            self.cache_ttl = max(0, int(os.getenv("WEB_SEARCH_CACHE_TTL", "300")))
        except ValueError:
            self.cache_ttl = 300
        self._cache = {}
        self._cache_lock = threading.Lock()
        self.enabled = (
            str(os.getenv("WEB_SEARCH_ENABLED", "false")).lower() == "true"
            if enabled is None else bool(enabled)
        )

    def search(self, query):
        if not self.enabled or not self.api_key:
            return []
        cache_key = str(query).strip().lower()
        now = time.monotonic()
        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached and now - cached[0] < self.cache_ttl:
                return [dict(item) for item in cached[1]]
            if cached:
                self._cache.pop(cache_key, None)
        try:
            response = self.session.get(
                self.ENDPOINT,
                params={"q": str(query)[:500], "limit": self.limit, "format": "compact"},
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError, TypeError) as exc:
            raise AgentAPIGateError("Pesquisa web indisponível") from exc
        results = self.normalize(payload)
        if self.cache_ttl:
            with self._cache_lock:
                if len(self._cache) >= 256:
                    self._cache.clear()
                self._cache[cache_key] = (time.monotonic(), results)
        return [dict(item) for item in results]

    @classmethod
    def normalize(cls, payload):
        if not isinstance(payload, dict):
            return []
        rows = payload.get("data", [])
        if isinstance(rows, dict):
            rows = rows.get("results", rows.get("items", []))
        if not isinstance(rows, list):
            return []
        normalized, seen = [], set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            url = str(row.get("url") or row.get("link") or row.get("href") or "").strip()
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                continue
            canonical = url.split("#", 1)[0].rstrip("/")
            if canonical in seen:
                continue
            title = str(row.get("title") or row.get("name") or parsed.netloc).strip()
            text = str(
                row.get("snippet") or row.get("description") or
                row.get("content") or row.get("text") or ""
            ).strip()
            if not text:
                continue
            seen.add(canonical)
            digest = hashlib.sha256((canonical + "\\n" + text).encode("utf-8")).hexdigest()
            normalized.append({
                "title": title[:300],
                "url": canonical,
                "text": text[:6000],
                "content_hash": digest,
                "source": "agentapigate_google",
            })
        return normalized
