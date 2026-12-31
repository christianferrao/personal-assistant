"""Current weather tool backed by Open-Meteo (no API key required)."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlencode

from broco.config import Config
from broco.tools.http import fetch_json as default_fetch_json
from broco.tools.registry import Tool

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DEFAULT_CACHE_TTL = 600.0

WMO_DESCRIPTIONS: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


class WeatherError(RuntimeError):
    """Raised when weather data cannot be retrieved."""


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


class WeatherService:
    """Fetches and caches current weather for a location."""

    def __init__(
        self,
        *,
        fetch_json: Callable[[str], Any] = default_fetch_json,
        ttl_seconds: float = DEFAULT_CACHE_TTL,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._fetch_json = fetch_json
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def get(self, location: str) -> dict[str, Any]:
        target = location.strip()
        if not target:
            raise WeatherError("location must not be empty")
        key = target.lower()
        now = self._clock()
        cached = self._cache.get(key)
        if cached is not None and now - cached[0] < self._ttl_seconds:
            return cached[1]

        geo = self._geocode(target)
        result = self._forecast(geo)
        self._cache[key] = (now, result)
        return result

    def _geocode(self, location: str) -> dict[str, Any]:
        query = urlencode(
            {"name": location, "count": 1, "language": "en", "format": "json"}
        )
        payload = self._fetch_json(f"{GEOCODING_URL}?{query}")
        if not isinstance(payload, dict):
            raise WeatherError("geocoding service returned an unexpected response")
        results = payload.get("results")
        if not isinstance(results, list) or not results:
            raise WeatherError(f"location not found: {location}")
        first = results[0]
        if not isinstance(first, dict):
            raise WeatherError("geocoding service returned an invalid result")
        latitude = _as_number(first.get("latitude"))
        longitude = _as_number(first.get("longitude"))
        if latitude is None or longitude is None:
            raise WeatherError("geocoding service returned invalid coordinates")
        name = first.get("name")
        admin1 = first.get("admin1")
        country = first.get("country")
        display_parts = [
            part for part in (name, admin1, country) if isinstance(part, str) and part
        ]
        return {
            "latitude": latitude,
            "longitude": longitude,
            "name": ", ".join(display_parts) if display_parts else location,
        }

    def _forecast(self, geo: dict[str, Any]) -> dict[str, Any]:
        params = {
            "latitude": geo["latitude"],
            "longitude": geo["longitude"],
            "current": (
                "temperature_2m,relative_humidity_2m,apparent_temperature,"
                "precipitation,weather_code,wind_speed_10m"
            ),
            "timezone": "auto",
        }
        payload = self._fetch_json(f"{FORECAST_URL}?{urlencode(params)}")
        if not isinstance(payload, dict):
            raise WeatherError("weather service returned an unexpected response")
        current = payload.get("current")
        if not isinstance(current, dict):
            raise WeatherError("weather service returned no current conditions")
        code = current.get("weather_code")
        condition = (
            WMO_DESCRIPTIONS.get(code, "Unknown")
            if isinstance(code, int) and not isinstance(code, bool)
            else "Unknown"
        )
        return {
            "location": geo["name"],
            "temperature_c": current.get("temperature_2m"),
            "apparent_temperature_c": current.get("apparent_temperature"),
            "humidity_percent": current.get("relative_humidity_2m"),
            "precipitation_mm": current.get("precipitation"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
            "condition": condition,
            "observed_at": current.get("time"),
            "source": "Open-Meteo",
        }


def make_weather_tool(
    config: Config,
    *,
    fetch_json: Callable[[str], Any] = default_fetch_json,
    ttl_seconds: float = DEFAULT_CACHE_TTL,
    clock: Callable[[], float] = time.monotonic,
) -> Tool:
    service = WeatherService(fetch_json=fetch_json, ttl_seconds=ttl_seconds, clock=clock)

    def weather(location: str | None = None) -> dict[str, Any]:
        target = (location or "").strip() or (config.location or "").strip()
        if not target:
            raise WeatherError(
                "location is required; provide a city or set BROCO_LOCATION"
            )
        return service.get(target)

    return Tool(
        name="weather",
        description=(
            "Get the current weather for a city or place. "
            "Use for current conditions and temperature; never guess live weather."
        ),
        parameters={
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": (
                        "City or place name. Defaults to the configured home location."
                    ),
                }
            },
            "additionalProperties": False,
        },
        handler=weather,
    )
