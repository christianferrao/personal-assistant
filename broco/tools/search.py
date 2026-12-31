"""Web search tool with a small provider interface."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlencode

from broco.config import Config
from broco.tools.http import fetch_json as default_fetch_json
from broco.tools.registry import Tool


class SearchError(RuntimeError):
    """Raised when a web search cannot be completed."""


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, max_results: int) -> list[SearchResult]: ...


class DdgsProvider:
    """Metasearch provider backed by the `ddgs` library (no API key needed)."""

    name = "ddgs"

    def __init__(
        self,
        *,
        search_fn: Callable[[str, int], list[dict[str, Any]]] | None = None,
    ) -> None:
        self._search_fn = search_fn or _default_ddgs_search

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        try:
            raw_results = self._search_fn(query, max_results)
        except Exception as exc:
            raise SearchError(f"web search failed: {exc}") from exc
        results: list[SearchResult] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            title = item.get("title")
            url = item.get("href", item.get("url"))
            snippet = item.get("body", item.get("snippet", ""))
            if not isinstance(title, str) or not isinstance(url, str):
                continue
            results.append(
                SearchResult(
                    title=title.strip(),
                    url=url.strip(),
                    snippet=str(snippet).strip()[:300],
                )
            )
            if len(results) >= max_results:
                break
        return results


def _default_ddgs_search(query: str, max_results: int) -> list[dict[str, Any]]:
    from ddgs import DDGS

    raw_results = DDGS().text(query, max_results=max_results)
    return [item for item in raw_results if isinstance(item, dict)]


class SearxngProvider:
    """SearXNG JSON API provider."""

    name = "searxng"

    def __init__(
        self,
        base_url: str,
        *,
        fetch_json: Callable[[str], Any] = default_fetch_json,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._fetch_json = fetch_json

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        params = {
            "q": query,
            "format": "json",
            "language": "en",
            "safesearch": "1",
        }
        payload = self._fetch_json(f"{self.base_url}/search?{urlencode(params)}")
        if not isinstance(payload, dict):
            raise SearchError("search provider returned an unexpected response")
        raw_results = payload.get("results")
        if not isinstance(raw_results, list):
            raise SearchError("search provider response is missing results")
        results: list[SearchResult] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            title = item.get("title")
            url = item.get("url", item.get("link"))
            snippet = item.get("content", item.get("snippet", ""))
            if not isinstance(title, str) or not isinstance(url, str):
                continue
            results.append(
                SearchResult(
                    title=title.strip(),
                    url=url.strip(),
                    snippet=str(snippet).strip()[:300],
                )
            )
            if len(results) >= max_results:
                break
        return results


class UnavailableProvider:
    """Provider used when web search is not configured or disabled."""

    name = "unavailable"

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        raise SearchError(self.reason)


def build_provider(
    config: Config,
    *,
    fetch_json: Callable[[str], Any] = default_fetch_json,
) -> SearchProvider:
    provider = config.search_provider.strip().lower()
    if provider == "ddgs":
        return DdgsProvider()
    if provider == "searxng":
        if config.searxng_url:
            return SearxngProvider(config.searxng_url, fetch_json=fetch_json)
        return UnavailableProvider(
            "web search is not configured; set BROCO_SEARXNG_URL to a SearXNG "
            "instance with JSON output enabled"
        )
    if provider == "none":
        return UnavailableProvider("web search is disabled")
    return UnavailableProvider(f"unsupported search provider: {config.search_provider}")


def make_web_search_tool(
    config: Config,
    *,
    provider: SearchProvider | None = None,
    fetch_json: Callable[[str], Any] = default_fetch_json,
) -> Tool:
    active_provider = provider if provider is not None else build_provider(
        config, fetch_json=fetch_json
    )

    def web_search(query: str, max_results: int = 5) -> dict[str, Any]:
        text = query.strip()
        if not text:
            raise SearchError("query must not be empty")
        results = active_provider.search(text, max_results)
        return {
            "query": text,
            "provider": active_provider.name,
            "results": [
                {"title": item.title, "url": item.url, "snippet": item.snippet}
                for item in results
            ],
        }

    return Tool(
        name="web_search",
        description=(
            "Search the web for current information and return titles, URLs, and "
            "snippets. Use for live or recent information; never invent search results."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query",
                },
                "max_results": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "Maximum number of results to return (default 5)",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=web_search,
    )
