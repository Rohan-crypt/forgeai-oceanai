"""Keyless public HTTP API tool (Open-Meteo weather lookup)."""

from __future__ import annotations

from typing import Any
import httpx


def run_public_http_api(location: str, **_: Any) -> dict[str, Any]:
    """Fetch current weather for a location using the keyless Open-Meteo API."""
    loc = location.strip()
    if not loc:
        return {"error": "Location is required."}
    try:
        geo = httpx.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": loc, "count": 1, "language": "en", "format": "json"},
            timeout=10,
        )
        geo.raise_for_status()
        geo_data = geo.json()
        results = geo_data.get("results") or []
        if not results:
            return {"error": f"Location not found: {loc}"}
        place = results[0]
        lat, lon = place["latitude"], place["longitude"]

        wx = httpx.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": lat, "longitude": lon, "current_weather": "true"},
            timeout=10,
        )
        wx.raise_for_status()
        wx_data = wx.json()
        return {
            "location": f"{place.get('name')}, {place.get('country')}",
            "latitude": lat,
            "longitude": lon,
            "current_weather": wx_data.get("current_weather", {}),
        }
    except Exception as exc:
        return {"error": f"Open-Meteo lookup failed: {exc}"}
