"""Current date/time tool in ISO-8601 format."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def run_current_date(**_: Any) -> dict[str, Any]:
    """Return current UTC and local ISO-8601 date/time."""
    now_local = datetime.now().astimezone()
    now_utc = datetime.now(timezone.utc)
    return {
        "local_iso": now_local.isoformat(timespec="seconds"),
        "utc_iso": now_utc.isoformat(timespec="seconds"),
        "date": now_local.date().isoformat(),
    }
