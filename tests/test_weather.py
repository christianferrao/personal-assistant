from __future__ import annotations

from typing import Any

from broco.config import Config
from broco.tools import ToolRegistry
from broco.tools.weather import WeatherService, make_weather_tool


def make_fake_fetch(calls: list[str]) -> Any:
    def fetch(url: str) -> Any:
        calls.append(url)
        if "geocoding-api" in url:
            return {
                "results": [
                    {
                        "name": "Paris",
                        "admin1": "Ile-de-France",
                        "country": "France",
                        "latitude": 48.85,
                        "longitude": 2.35,
                    }
                ]
            }
        if "api.open-meteo.com" in url:
            return {
                "current": {
                    "time": "2026-12-20T12:00",
                    "temperature_2m": 8.5,
                    "relative_humidity_2m": 70,
                    "apparent_temperature": 6.0,
                    "precipitation": 0.0,
                    "weather_code": 3,
                    "wind_speed_10m": 12.0,
                }
            }
        raise AssertionError(f"unexpected url: {url}")

    return fetch


def test_weather_tool_success() -> None:
    calls: list[str] = []
    registry = ToolRegistry()
    registry.register(make_weather_tool(Config(), fetch_json=make_fake_fetch(calls)))

    outcome = registry.run("weather", {"location": "Paris"})

    assert outcome.status == "ok"
    assert outcome.result == {
        "location": "Paris, Ile-de-France, France",
        "temperature_c": 8.5,
        "apparent_temperature_c": 6.0,
        "humidity_percent": 70,
        "precipitation_mm": 0.0,
        "wind_speed_kmh": 12.0,
        "condition": "Overcast",
        "observed_at": "2026-12-20T12:00",
        "source": "Open-Meteo",
    }
    assert len(calls) == 2


def test_weather_cache() -> None:
    calls: list[str] = []
    now = [0.0]
    service = WeatherService(
        fetch_json=make_fake_fetch(calls),
        ttl_seconds=600.0,
        clock=lambda: now[0],
    )

    first = service.get("Paris")
    now[0] = 100.0
    second = service.get("paris")
    now[0] = 700.0
    service.get("Paris")

    assert first == second
    assert len(calls) == 4


def test_weather_uses_configured_home_location() -> None:
    calls: list[str] = []
    registry = ToolRegistry()
    registry.register(
        make_weather_tool(
            Config(location="Paris"),
            fetch_json=make_fake_fetch(calls),
        )
    )

    outcome = registry.run("weather", {})

    assert outcome.status == "ok"
    assert len(calls) == 2


def test_weather_requires_location() -> None:
    calls: list[str] = []
    registry = ToolRegistry()
    registry.register(make_weather_tool(Config(), fetch_json=make_fake_fetch(calls)))

    outcome = registry.run("weather", {})

    assert outcome.status == "error"
    assert outcome.error is not None
    assert "location is required" in outcome.error
    assert calls == []


def test_weather_unknown_location() -> None:
    def fetch(url: str) -> Any:
        return {"results": []}

    registry = ToolRegistry()
    registry.register(make_weather_tool(Config(), fetch_json=fetch))

    outcome = registry.run("weather", {"location": "Nowhere"})

    assert outcome.status == "error"
    assert outcome.error is not None
    assert "location not found" in outcome.error


def test_weather_network_error() -> None:
    def fetch(url: str) -> Any:
        raise RuntimeError("network down")

    registry = ToolRegistry()
    registry.register(make_weather_tool(Config(), fetch_json=fetch))

    outcome = registry.run("weather", {"location": "Paris"})

    assert outcome.status == "error"
    assert outcome.error is not None
    assert "network down" in outcome.error


def test_weather_rejects_invalid_arguments() -> None:
    registry = ToolRegistry()
    registry.register(
        make_weather_tool(Config(), fetch_json=make_fake_fetch([]))
    )

    outcome = registry.run("weather", {"location": 42})

    assert outcome.status == "error"
    assert outcome.error is not None
    assert "invalid arguments" in outcome.error
