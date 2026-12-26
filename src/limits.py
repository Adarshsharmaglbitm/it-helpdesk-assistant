"""Protects the shared model quota: a daily question limit per visitor, and error messages safe to show."""

import json
import logging
import threading
from datetime import datetime, timezone

from src import config

DEMO_LIMIT_MESSAGE = "Demo limit reached, please try again later."
UNAVAILABLE_MESSAGE = "The assistant is unavailable right now, please try again later."
IP_MULTIPLIER = 3  # several people can share one office IP address

_lock = threading.Lock()


def friendly_error(error: Exception) -> str:
    """Log the real error for the owner and return a message with no provider details."""
    logging.getLogger(__name__).error("Model request failed", exc_info=error)
    limited = getattr(error, "status_code", None) == 429 or "rate limit" in str(error).lower()
    return DEMO_LIMIT_MESSAGE if limited else UNAVAILABLE_MESSAGE


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _load() -> dict:
    try:
        data = json.loads((config.LOG_DIR / "usage.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    return data if data.get("day") == _today() else {"day": _today(), "counts": {}}


def _keys(username: str, ip: str | None) -> list[tuple[str, int]]:
    limit = config.USER_DAILY_LIMIT
    return [(f"user:{username}", limit)] + ([(f"ip:{ip}", limit * IP_MULTIPLIER)] if ip else [])


def allowed(username: str, ip: str | None = None) -> bool:
    if config.USER_DAILY_LIMIT <= 0:  # 0 switches the limit off
        return True
    with _lock:
        counts = _load()["counts"]
    return all(counts.get(key, 0) < limit for key, limit in _keys(username, ip))


def record(username: str, ip: str | None = None) -> None:
    with _lock:
        data = _load()
        for key, _ in _keys(username, ip):
            data["counts"][key] = data["counts"].get(key, 0) + 1
        try:
            config.LOG_DIR.mkdir(parents=True, exist_ok=True)
            (config.LOG_DIR / "usage.json").write_text(json.dumps(data), encoding="utf-8")
        except OSError:
            logging.getLogger(__name__).exception("Could not save the usage count")
