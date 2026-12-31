from __future__ import annotations

from typing import Any

from broco.config import Config
from broco.tools import ToolRegistry
from broco.tools.search import (
    DdgsProvider,
    SearxngProvider,
    build_provider,
    make_web_search_tool,
)


def test_default_provider_is_ddgs() -> None:
    config = Config()
    assert config.search_provider == "ddgs"
    provider = build_provider(config)
    assert isinstance(provider, DdgsProvider)
    assert provider.name == "ddgs"


def test_ddgs_provider_success() -> None:
    calls: list[tuple[str, int]] = []

    def fake_search(query: str, max_results: int) -> list[dict[str, Any]]:
        calls.append((query, max_results))
        return [
            {"title": " One ", "href": "https://example.com/1", "body": "First"},
            {"title": "Two", "href": "https://example.com/2", "body": "x" * 400},
            {"title": "Bad"},
        ]

    provider = DdgsProvider(search_fn=fake_search)
    results = provider.search("python", 2)

    assert calls == [("python", 2)]
    assert len(results) == 2
    assert results[0].title == "One"
    assert results[0].url == "https://example.com/1"
    assert results[0].snippet == "First"
    assert len(results[1].snippet) == 300


def test_searxng_search_success() -> None:
    def fetch(url: str) -> Any:
        assert "searx.example/search?" in url
        return {
            "results": [
                {"title": "One", "url": "https://example.com/1", "content": "First"},
                {"title": "Two", "url": "https://example.com/2", "content": "x" * 400},
                {"title": "Missing URL"},
            ]
        }

    provider = SearxngProvider("https://searx.example/", fetch_json=fetch)
    registry = ToolRegistry()
    registry.register(make_web_search_tool(Config(), provider=provider))

    outcome = registry.run("web_search", {"query": "python", "max_results": 2})

    assert outcome.status == "ok"
    assert outcome.result is not None
    result = outcome.result
    assert result["query"] == "python"
    assert result["provider"] == "searxng"
    assert len(result["results"]) == 2
    assert result["results"][0] == {
        "title": "One",
        "url": "https://example.com/1",
        "snippet": "First",
    }
    assert len(result["results"][1]["snippet"]) == 300


def test_web_search_not_configured() -> None:
    registry = ToolRegistry()
    registry.register(
        make_web_search_tool(Config(search_provider="searxng"))
    )

    outcome = registry.run("web_search", {"query": "python"})

    assert outcome.status == "error"
    assert outcome.error is not None
    assert "not configured" in outcome.error


def test_ddgs_provider_error() -> None:
    def failing_search(query: str, max_results: int) -> list[dict[str, Any]]:
        raise RuntimeError("search backend down")

    provider = DdgsProvider(search_fn=failing_search)
    registry = ToolRegistry()
    registry.register(make_web_search_tool(Config(), provider=provider))

    outcome = registry.run("web_search", {"query": "python"})

    assert outcome.status == "error"
    assert outcome.error is not None
    assert "search backend down" in outcome.error


def test_web_search_disabled() -> None:
    registry = ToolRegistry()
    registry.register(make_web_search_tool(Config(search_provider="none")))

    outcome = registry.run("web_search", {"query": "python"})

    assert outcome.status == "error"
    assert outcome.error == "SearchError: web search is disabled"


def test_web_search_unsupported_provider() -> None:
    registry = ToolRegistry()
    registry.register(make_web_search_tool(Config(search_provider="bogus")))

    outcome = registry.run("web_search", {"query": "python"})

    assert outcome.status == "error"
    assert outcome.error is not None
    assert "unsupported search provider" in outcome.error


def test_web_search_provider_error() -> None:
    def fetch(url: str) -> Any:
        return {"unexpected": []}

    provider = SearxngProvider("https://searx.example", fetch_json=fetch)
    registry = ToolRegistry()
    registry.register(make_web_search_tool(Config(), provider=provider))

    outcome = registry.run("web_search", {"query": "python"})

    assert outcome.status == "error"
    assert outcome.error is not None
    assert "missing results" in outcome.error


def test_web_search_validation() -> None:
    provider = SearxngProvider("https://searx.example", fetch_json=lambda url: {})
    registry = ToolRegistry()
    registry.register(make_web_search_tool(Config(), provider=provider))

    assert registry.run("web_search", {}).status == "error"
    assert registry.run("web_search", {"query": "x", "max_results": 0}).status == "error"
    assert registry.run("web_search", {"query": "x", "max_results": 11}).status == "error"


def test_web_search_builds_searxng_provider_from_config() -> None:
    def fetch(url: str) -> Any:
        assert url.startswith("https://searx.local/search?")
        return {"results": []}

    registry = ToolRegistry()
    registry.register(
        make_web_search_tool(
            Config(search_provider="searxng", searxng_url="https://searx.local"),
            fetch_json=fetch,
        )
    )

    outcome = registry.run("web_search", {"query": "python"})

    assert outcome.status == "ok"
    assert outcome.result == {"query": "python", "provider": "searxng", "results": []}
