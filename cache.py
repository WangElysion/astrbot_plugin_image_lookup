"""Tiny sqlite cache for reverse-image search results keyed by image hash."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any


class ReverseCache:
    """Persist successful reverse-search outcomes across sessions."""

    def __init__(
        self, path: str | Path, ttl_seconds: float = 30 * 86400, log: Any = None
    ) -> None:
        self.path = Path(path)
        self.ttl_seconds = float(ttl_seconds)
        self.log = log
        self._conn: sqlite3.Connection | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.path), timeout=5)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS image_cache ("
                "key TEXT PRIMARY KEY, created_at REAL NOT NULL, payload TEXT NOT NULL)"
            )
            self._conn.commit()
        except Exception as exc:
            self._warn(f"[image_lookup] cache disabled: {type(exc).__name__}: {exc}")
            self._conn = None

    def _warn(self, message: str) -> None:
        try:
            if self.log is not None:
                self.log.warning(message)
        except Exception:
            pass

    def set_ttl(self, ttl_seconds: float) -> None:
        try:
            self.ttl_seconds = max(0.0, float(ttl_seconds))
        except (TypeError, ValueError):
            self.ttl_seconds = 0.0

    def get(self, key: str) -> dict[str, Any] | None:
        if self._conn is None or self.ttl_seconds <= 0:
            return None
        try:
            row = self._conn.execute(
                "SELECT created_at, payload FROM image_cache WHERE key = ?", (key,)
            ).fetchone()
        except Exception as exc:
            self._warn(f"[image_lookup] cache read failed: {exc}")
            return None
        if not row:
            return None
        created, payload = row
        if time.time() - float(created) > self.ttl_seconds:
            self.delete(key)
            return None
        try:
            data = json.loads(payload)
        except Exception:
            self.delete(key)
            return None
        return data if isinstance(data, dict) else None

    def set(self, key: str, payload: dict[str, Any]) -> None:
        if self._conn is None or self.ttl_seconds <= 0:
            return
        try:
            raw = json.dumps(payload, ensure_ascii=False)
            now = time.time()
            self._conn.execute(
                "INSERT OR REPLACE INTO image_cache (key, created_at, payload) VALUES (?, ?, ?)",
                (key, now, raw),
            )
            self._conn.execute(
                "DELETE FROM image_cache WHERE created_at < ?", (now - max(self.ttl_seconds, 60.0),)
            )
            self._conn.commit()
        except Exception as exc:
            self._warn(f"[image_lookup] cache write failed: {exc}")

    def delete(self, key: str) -> None:
        if self._conn is None:
            return
        try:
            self._conn.execute("DELETE FROM image_cache WHERE key = ?", (key,))
            self._conn.commit()
        except Exception:
            pass

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
