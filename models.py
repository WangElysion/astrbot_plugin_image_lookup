"""Data models shared by the image lookup plugin."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


class EngineError(RuntimeError):
    """Raised when one image-search engine fails."""


class ImageInputError(ValueError):
    """Raised when an image cannot be prepared for searching."""


@dataclass
class PreparedImage:
    """Normalized image bytes plus fingerprints computed from the original."""

    data: bytes
    mime: str = "image/jpeg"
    filename: str = "image.jpg"
    width: int = 0
    height: int = 0
    dhash: int = 0
    content_sha256: str = ""

    @property
    def base64(self) -> str:
        import base64

        return base64.b64encode(self.data).decode("ascii")


@dataclass
class Candidate:
    """One normalized image-search candidate."""

    engine: str
    title: str = ""
    page_url: str = ""
    image_url: str = ""
    thumbnail_url: str = ""
    snippet: str = ""
    source: str = ""
    similarity: float | None = None
    score: float | None = None
    match: str = "unverified"
    hash_distance: int | None = None
    width: int | None = None
    height: int | None = None
    result_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def cache_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("result_id", None)
        return data

    @classmethod
    def from_cache_dict(cls, data: Any) -> "Candidate":
        if not isinstance(data, dict):
            return cls(engine="unknown")
        allowed = set(cls.__dataclass_fields__)
        clean = {k: v for k, v in data.items() if k in allowed and k != "result_id"}
        clean["result_id"] = ""
        if not isinstance(clean.get("meta"), dict):
            clean["meta"] = {}
        if not isinstance(clean.get("engine"), str) or not clean.get("engine"):
            clean["engine"] = "unknown"
        try:
            return cls(**clean)
        except TypeError:
            return cls(engine=str(clean.get("engine") or "unknown"))


@dataclass
class SearchOutcome:
    """Aggregated result of one search."""

    candidates: list[Candidate] = field(default_factory=list)
    engine_counts: dict[str, int] = field(default_factory=dict)
    engine_errors: dict[str, str] = field(default_factory=dict)
    elapsed: float = 0.0
    from_cache: bool = False

    def cache_dict(self) -> dict[str, Any]:
        return {
            "candidates": [c.cache_dict() for c in self.candidates],
            "engine_counts": dict(self.engine_counts),
            "engine_errors": dict(self.engine_errors),
            "elapsed": self.elapsed,
        }

    @classmethod
    def from_cache_dict(cls, data: Any) -> "SearchOutcome":
        if not isinstance(data, dict):
            return cls(from_cache=True)
        candidates = [
            Candidate.from_cache_dict(item)
            for item in (data.get("candidates") or [])
            if isinstance(item, dict)
        ]
        counts: dict[str, int] = {}
        for key, value in (data.get("engine_counts") or {}).items():
            if isinstance(value, (int, float)):
                counts[str(key)] = int(value)
        errors = {
            str(key): str(value)
            for key, value in (data.get("engine_errors") or {}).items()
        }
        try:
            elapsed = float(data.get("elapsed") or 0.0)
        except (TypeError, ValueError):
            elapsed = 0.0
        return cls(
            candidates=candidates,
            engine_counts=counts,
            engine_errors=errors,
            elapsed=elapsed,
            from_cache=True,
        )
