"""Small JSON HTTP helper shared by built-in tools."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

USER_AGENT = "Broco/0.1"
DEFAULT_TOOL_TIMEOUT = 10.0


class ToolHttpError(RuntimeError):
    """Raised when a tool's HTTP request fails."""


def _http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace")
    except OSError:
        body = ""
    try:
        parsed: Any = json.loads(body)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
        return str(parsed["error"])
    return body.strip() or str(exc)


def fetch_json(url: str, timeout: float = DEFAULT_TOOL_TIMEOUT) -> Any:
    """GET a URL and decode a JSON response."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = _http_error_detail(exc)
        raise ToolHttpError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise ToolHttpError(f"request timed out for {url}") from exc
        raise ToolHttpError(f"request failed for {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise ToolHttpError(f"request timed out for {url}") from exc
    except OSError as exc:
        raise ToolHttpError(f"connection failed for {url}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ToolHttpError(f"invalid JSON from {url}") from exc
