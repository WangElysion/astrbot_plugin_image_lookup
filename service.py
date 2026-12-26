"""Search orchestration, verification, and result selection."""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

try:
    from .engines import (
        BingImagesEngine,
        DeepSeekEngine,
        GoogleImagesEngine,
        GoogleLensEngine,
        IqdbEngine,
        SauceNaoEngine,
        YandexEngine,
    )
    from .http_utils import download_image, make_async_client
    from .image_utils import classify_distance, dhash_bytes, hamming_distance
    from .models import Candidate, EngineError, PreparedImage, SearchOutcome
except ImportError:
    from engines import (
        BingImagesEngine,
        DeepSeekEngine,
        GoogleImagesEngine,
        GoogleLensEngine,
        IqdbEngine,
        SauceNaoEngine,
        YandexEngine,
    )
    from http_utils import download_image, make_async_client
    from image_utils import classify_distance, dhash_bytes, hamming_distance
    from models import Candidate, EngineError, PreparedImage, SearchOutcome


@dataclass
class SearchSettings:
    """Resolved plugin settings for one search."""

    deepseek_keys: list[str] = field(default_factory=list)
    deepseek_base_url: str = "https://api.deepseek.com"
    serpapi_keys: list[str] = field(default_factory=list)
    saucenao_keys: list[str] = field(default_factory=list)
    proxy: str = ""
    engine_timeout: float = 40.0
    max_results_per_engine: int = 5
    max_results_total: int = 12
    verify_candidates: int = 12
    same_threshold: int = 8
    similar_threshold: int = 20
    max_download_bytes: int = 8 * 1024 * 1024
    max_input_bytes: int = 25 * 1024 * 1024
    image_max_edge: int = 1600
    image_jpeg_quality: int = 88
    allow_fake_ip: bool = True
    blocked_domains: list[str] = field(default_factory=list)
    enable_deepseek: bool = True
    enable_google_lens: bool = False
    enable_yandex: bool = True
    enable_saucenao: bool = False
    enable_iqdb: bool = True
    enable_bing_images: bool = True
    enable_google_images: bool = False
    iqdb_min_similarity: float = 70.0


def _distance_for(source_hash: int, raw: bytes) -> int:
    return hamming_distance(source_hash, dhash_bytes(raw))


class SearchService:
    """Run enabled engines, verify candidates by dHash, and merge results."""

    ENGINE_VERSION = "2026-12-27.1"

    def __init__(self, settings: SearchSettings, log: Any = None) -> None:
        self.settings = settings
        self.log = log
        self._reverse_engines: dict[str, Any] = {}
        self._text_engines: dict[str, Any] = {}
        self._reverse_notes: dict[str, str] = {}
        self._text_notes: dict[str, str] = {}
        self._setup_engines()
        self._reverse_order = {
            name: index for index, name in enumerate(self._reverse_engines)
        }

    # ------------------------------------------------------------------ setup
    def _setup_engines(self) -> None:
        s = self.settings
        if s.enable_deepseek:
            if s.deepseek_keys:
                deepseek = DeepSeekEngine(
                    s.deepseek_keys,
                    base_url=s.deepseek_base_url,
                    proxy=s.proxy,
                    timeout=s.engine_timeout,
                )
                self._reverse_engines["deepseek"] = deepseek
                self._text_engines["deepseek"] = deepseek
            else:
                note = "未配置 DeepSeek API Key（插件未填，AstrBot 网页搜索里也没有 DeepSeek Key）"
                self._reverse_notes["deepseek"] = note
                self._text_notes["deepseek"] = note
        if s.enable_google_lens:
            if s.serpapi_keys:
                self._reverse_engines["google_lens"] = GoogleLensEngine(
                    s.serpapi_keys, proxy=s.proxy, timeout=s.engine_timeout
                )
            else:
                self._reverse_notes["google_lens"] = "未配置 SerpAPI Key"
        if s.enable_yandex:
            self._reverse_engines["yandex"] = YandexEngine(
                proxy=s.proxy, timeout=s.engine_timeout
            )
        if s.enable_saucenao:
            if s.saucenao_keys:
                self._reverse_engines["saucenao"] = SauceNaoEngine(
                    s.saucenao_keys, proxy=s.proxy, timeout=s.engine_timeout
                )
            else:
                self._reverse_notes["saucenao"] = "未配置 SauceNAO API Key"
        if s.enable_iqdb:
            self._reverse_engines["iqdb"] = IqdbEngine(
                proxy=s.proxy,
                timeout=max(s.engine_timeout, 70.0),
                min_similarity=s.iqdb_min_similarity,
            )
        if s.enable_bing_images:
            self._text_engines["bing"] = BingImagesEngine(
                proxy=s.proxy, timeout=max(s.engine_timeout, 20.0)
            )
        if s.enable_google_images:
            if s.serpapi_keys:
                self._text_engines["google_images"] = GoogleImagesEngine(
                    s.serpapi_keys, proxy=s.proxy, timeout=s.engine_timeout
                )
            else:
                self._text_notes["google_images"] = "未配置 SerpAPI Key"

    # ------------------------------------------------------------------ utils
    def _info(self, message: str) -> None:
        try:
            if self.log is not None:
                self.log.info(message)
        except Exception:
            pass

    def _debug(self, message: str) -> None:
        try:
            if self.log is not None:
                self.log.debug(message)
        except Exception:
            pass

    def _scrub(self, text: Any) -> str:
        message = str(text or "")
        s = self.settings
        for key in (*s.deepseek_keys, *s.serpapi_keys, *s.saucenao_keys):
            if key:
                message = message.replace(key, "***")
        return message

    def _engine_wait_timeout(self, name: str) -> float:
        base = max(float(self.settings.engine_timeout), 10.0)
        if name == "iqdb":
            return max(base, 70.0) + 15.0
        return base + 15.0

    async def _call_engine(self, name: str, awaitable: Any) -> tuple[list[Candidate], str]:
        try:
            result = await asyncio.wait_for(
                awaitable, timeout=self._engine_wait_timeout(name)
            )
        except asyncio.TimeoutError:
            message = "超时"
        except EngineError as exc:
            message = self._scrub(str(exc) or "引擎错误")
        except Exception as exc:
            message = self._scrub(f"{type(exc).__name__}: {exc}")
        else:
            if isinstance(result, list):
                return result, ""
            message = "引擎返回格式异常"
        self._info(f"[image_lookup] engine {name} failed: {message[:180]}")
        return [], message

    def available_reverse_engines(self) -> list[str]:
        return list(self._reverse_engines.keys())

    def available_text_engines(self) -> list[str]:
        return list(self._text_engines.keys())

    def reverse_cache_key(
        self, image: PreparedImage, query: str = "", region: dict[str, Any] | None = None
    ) -> str:
        s = self.settings
        parts = {
            "v": self.ENGINE_VERSION,
            "image": image.content_sha256,
            "engines": list(self._reverse_engines.keys()),
            "same": s.same_threshold,
            "similar": s.similar_threshold,
            "per": s.max_results_per_engine,
            "total": s.max_results_total,
            "verify": s.verify_candidates,
            "blocked": sorted(s.blocked_domains),
            "query": (query or "").strip(),
            "region": region or {},
        }
        raw = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------ filters
    def _filter_candidates(self, items: list[Candidate]) -> list[Candidate]:
        s = self.settings
        blocked = [
            str(d).strip().lower().lstrip(".")
            for d in s.blocked_domains
            if str(d).strip()
        ]
        seen: set[str] = set()
        out: list[Candidate] = []
        for candidate in items:
            if not isinstance(candidate, Candidate):
                continue
            if not candidate.image_url and candidate.thumbnail_url:
                candidate.image_url = candidate.thumbnail_url
            if not candidate.thumbnail_url and candidate.image_url:
                candidate.thumbnail_url = candidate.image_url
            if not candidate.page_url and not candidate.image_url:
                continue
            if blocked and self._is_blocked(candidate, blocked):
                continue
            key = self._dedupe_key(candidate)
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(candidate)
        return out

    @staticmethod
    def _dedupe_key(candidate: Candidate) -> str:
        raw = (candidate.page_url or candidate.image_url or "").strip()
        if raw.startswith("//"):
            raw = "https:" + raw
        return raw.split("#", 1)[0].rstrip("/")

    @staticmethod
    def _is_blocked(candidate: Candidate, blocked: list[str]) -> bool:
        for url in (candidate.page_url, candidate.image_url):
            try:
                host = (urlparse(url).hostname or "").lower()
            except Exception:
                host = ""
            if not host:
                continue
            for domain in blocked:
                if host == domain or host.endswith("." + domain):
                    return True
        return False

    def _pick_for_verify(self, items: list[Candidate], limit: int) -> list[Candidate]:
        if limit <= 0:
            return []
        groups: dict[str, list[Candidate]] = {}
        for candidate in items:
            groups.setdefault(candidate.engine, []).append(candidate)
        selected: list[Candidate] = []
        index = 0
        while len(selected) < limit:
            added = False
            for name in self._reverse_engines:
                group = groups.get(name) or []
                if index < len(group):
                    selected.append(group[index])
                    added = True
                    if len(selected) >= limit:
                        break
            if not added:
                break
            index += 1
        return selected

    def _rank_key(self, candidate: Candidate) -> tuple[Any, int]:
        s = self.settings
        distance = candidate.hash_distance if candidate.hash_distance is not None else 99
        if candidate.match == "same":
            base: tuple[Any, Any] = (0, distance)
        elif candidate.match == "similar":
            base = (1, distance)
        elif candidate.match == "unverified":
            if candidate.similarity is not None and candidate.similarity >= 75:
                base = (2, -float(candidate.similarity))
            else:
                base = (3, -(float(candidate.score) if candidate.score is not None else 0.0))
        else:
            base = (4, candidate.hash_distance if candidate.hash_distance is not None else 64)
        order = self._reverse_order.get(candidate.engine, 99)
        return base, order

    def _merge_diverse(self, sorted_items: list[Candidate], total: int) -> list[Candidate]:
        if total <= 0:
            return []
        if not sorted_items:
            return []
        groups: dict[str, list[Candidate]] = {}
        for candidate in sorted_items:
            groups.setdefault(candidate.engine, []).append(candidate)
        selected: list[Candidate] = []
        index = 0
        while len(selected) < total:
            added = False
            for name in self._reverse_engines:
                group = groups.get(name) or []
                if index < len(group):
                    selected.append(group[index])
                    added = True
                    if len(selected) >= total:
                        break
            if not added:
                break
            index += 1
        selected.sort(key=self._rank_key)
        return selected

    async def _verify_candidates(self, source_hash: int, candidates: list[Candidate]) -> None:
        s = self.settings
        semaphore = asyncio.Semaphore(6)
        async with make_async_client(
            proxy=s.proxy, timeout=12.0, follow_redirects=False
        ) as client:
            async def check(candidate: Candidate) -> None:
                urls: list[str] = []
                origin = (
                    candidate.meta.get("originurl")
                    if isinstance(candidate.meta, dict)
                    else "",
                )
                for url in (candidate.image_url, candidate.thumbnail_url, origin):
                    text = str(url or "").strip()
                    if text and text not in urls:
                        urls.append(text)
                if not urls:
                    return
                async with semaphore:
                    raw: bytes | None = None
                    last_error = ""
                    for url in urls:
                        for referer in (candidate.page_url, ""):
                            try:
                                raw = await download_image(
                                    url,
                                    max_bytes=s.max_download_bytes,
                                    allow_fake_ip=s.allow_fake_ip,
                                    referer=referer,
                                    timeout=12.0,
                                    client=client,
                                )
                                break
                            except Exception as exc:
                                last_error = f"{type(exc).__name__}: {exc}"
                                continue
                        if raw:
                            break
                    if not raw:
                        candidate.meta["verify_error"] = self._scrub(last_error)[:120]
                        self._debug(
                            f"[image_lookup] verify failed engine={candidate.engine}: {self._scrub(last_error)[:120]}"
                        )
                        return
                    try:
                        distance = await asyncio.to_thread(_distance_for, source_hash, raw)
                    except Exception as exc:
                        candidate.meta["verify_error"] = self._scrub(str(exc))[:120]
                        return
                candidate.hash_distance = int(distance)
                candidate.match = classify_distance(
                    candidate.hash_distance, s.same_threshold, s.similar_threshold
                )

            await asyncio.gather(
                *(check(candidate) for candidate in candidates), return_exceptions=True
            )

    # ------------------------------------------------------------------ reverse
    async def reverse(
        self, image: PreparedImage, *, query: str = "", region: dict[str, Any] | None = None
    ) -> SearchOutcome:
        started = time.perf_counter()
        s = self.settings
        outcome = SearchOutcome(engine_errors=dict(self._reverse_notes))
        if not self._reverse_engines:
            outcome.engine_errors["config"] = "没有启用的以图搜图引擎"
            outcome.elapsed = time.perf_counter() - started
            return outcome
        names = list(self._reverse_engines.keys())
        self._reverse_order = {name: index for index, name in enumerate(names)}
        tasks = [
            self._call_engine(
                name,
                self._reverse_engines[name].reverse(
                    image,
                    query=query,
                    count=s.max_results_per_engine,
                    region=region,
                ),
            )
            for name in names
        ]
        results = await asyncio.gather(*tasks)
        raw_items: list[Candidate] = []
        for name, (items, error) in zip(names, results):
            if error:
                outcome.engine_errors[name] = error
                continue
            outcome.engine_counts[name] = len(items)
            raw_items.extend(items)
        deduped = self._filter_candidates(raw_items)
        if s.verify_candidates > 0 and deduped:
            awaited = self._pick_for_verify(deduped, s.verify_candidates)
            await self._verify_candidates(image.dhash, awaited)
        sorted_items = sorted(deduped, key=self._rank_key)
        outcome.candidates = self._merge_diverse(sorted_items, s.max_results_total)
        outcome.elapsed = time.perf_counter() - started
        self._info(
            f"[image_lookup] reverse engines={names} counts={outcome.engine_counts} "
            f"errors={outcome.engine_errors} kept={len(outcome.candidates)} "
            f"elapsed={outcome.elapsed:.2f}s"
        )
        return outcome

    # ------------------------------------------------------------------ text
    async def find(
        self, query: str, *, count: int = 5, orientation: str = "any"
    ) -> SearchOutcome:
        started = time.perf_counter()
        s = self.settings
        outcome = SearchOutcome(engine_errors=dict(self._text_notes))
        text = (query or "").strip()
        if not text:
            outcome.engine_errors["config"] = "query 不能为空"
            outcome.elapsed = time.perf_counter() - started
            return outcome
        if not self._text_engines:
            outcome.engine_errors["config"] = "没有启用的文字找图引擎"
            outcome.elapsed = time.perf_counter() - started
            return outcome
        count = max(1, min(int(count), 20))
        per_engine = max(count, s.max_results_per_engine)
        names = list(self._text_engines.keys())
        tasks = [
            self._call_engine(
                name,
                self._text_engines[name].text(
                    text, count=per_engine, orientation=orientation
                ),
            )
            for name in names
        ]
        results = await asyncio.gather(*tasks)
        raw_items: list[Candidate] = []
        for name, (items, error) in zip(names, results):
            if error:
                outcome.engine_errors[name] = error
                continue
            outcome.engine_counts[name] = len(items)
            raw_items.extend(items)
        deduped = self._filter_candidates(raw_items)
        groups: dict[str, list[Candidate]] = {}
        for candidate in deduped:
            groups.setdefault(candidate.engine, []).append(candidate)
        selected: list[Candidate] = []
        index = 0
        while len(selected) < count:
            added = False
            for name in names:
                group = groups.get(name) or []
                if index < len(group):
                    selected.append(group[index])
                    added = True
                    if len(selected) >= count:
                        break
            if not added:
                break
            index += 1
        outcome.candidates = selected
        outcome.elapsed = time.perf_counter() - started
        self._info(
            f"[image_lookup] find engines={names} counts={outcome.engine_counts} "
            f"errors={outcome.engine_errors} kept={len(outcome.candidates)} "
            f"elapsed={outcome.elapsed:.2f}s"
        )
        return outcome
