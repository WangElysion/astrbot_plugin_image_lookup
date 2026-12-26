"""Image search engine adapters for reverse and text-to-image search."""
from __future__ import annotations

import html as html_lib
import json
import re
import time
from typing import Any
from urllib.parse import urlparse

import httpx

try:
    from .http_utils import make_async_client, normalize_url
    from .image_utils import shrink_jpeg
    from .models import Candidate, EngineError, PreparedImage
except ImportError:
    from http_utils import make_async_client, normalize_url
    from image_utils import shrink_jpeg
    from models import Candidate, EngineError, PreparedImage

SERPAPI_SEARCH_URL = "https://serpapi.com/search"
SERPAPI_IMAGE_URL = "https://serpapi.com/image"
DEEPSEEK_SEARCH_PATH = "/v1/tools/search"
YANDEX_HOSTS = ("https://yandex.ru", "https://yandex.com.tr", "https://yandex.com")
SAUCENAO_URL = "https://saucenao.com/search.php"
IQDB_URL = "https://iqdb.org/"
BING_IMAGES_URL = "https://www.bing.com/images/async"


def _clean(value: Any, limit: int = 200) -> str:
    if value is None:
        return ""
    text = re.sub(r"<[^>]+>", " ", str(value))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def _http_url(value: Any) -> str:
    text = normalize_url(value)
    if text.startswith("http://") or text.startswith("https://"):
        return text
    return ""


def _host(value: Any) -> str:
    try:
        return (urlparse(str(value or "")).hostname or "").lower()
    except Exception:
        return ""


def _error_text(response: Any, keys: list[str] | tuple[str, ...] = ()) -> str:
    message = ""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            for field in ("error", "message", "msg"):
                value = payload.get(field)
                if isinstance(value, dict):
                    value = value.get("message") or value.get("msg") or ""
                if value:
                    message = str(value)
                    break
    except Exception:
        pass
    if not message:
        try:
            message = str(response.text or "")
        except Exception:
            message = ""
    message = re.sub(r"\s+", " ", message).strip()[:200]
    for key in keys or ():
        if key and key in message:
            message = message.replace(key, "***")
    if not message:
        try:
            message = f"HTTP {response.status_code}"
        except Exception:
            message = "请求失败"
    return message


# ---------------------------------------------------------------------------
# DeepSeek Search API
# ---------------------------------------------------------------------------

def parse_deepseek_results(payload: Any, engine_name: str = "deepseek") -> list[Candidate]:
    if not isinstance(payload, dict):
        return []
    items = payload.get("results")
    if not isinstance(items, list):
        return []
    out: list[Candidate] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        image = item.get("image") if isinstance(item.get("image"), dict) else {}
        origin = _http_url(image.get("originurl"))
        image_url = _http_url(image.get("url")) or origin or _http_url(image.get("thumbnail_url"))
        thumbnail = _http_url(image.get("thumbnail_url")) or image_url
        page_url = _http_url(item.get("url")) or _http_url(item.get("link"))
        title = _clean(item.get("title"), 200)
        snippet = _clean(item.get("snippet") or item.get("summary"), 240)
        if not page_url and not image_url:
            continue
        raw_score = item.get("rerank_score")
        score = float(raw_score) if isinstance(raw_score, (int, float)) else None
        meta: dict[str, Any] = {}
        if origin:
            meta["originurl"] = origin
        if image.get("image_alt"):
            meta["image_alt"] = _clean(image.get("image_alt"), 120)
        out.append(
            Candidate(
                engine=engine_name,
                title=title,
                page_url=page_url,
                image_url=image_url,
                thumbnail_url=thumbnail,
                snippet=snippet,
                source=_clean(item.get("site_name"), 80) or _host(page_url),
                score=score,
                meta=meta,
            )
        )
    return out


class DeepSeekEngine:
    name = "deepseek"

    def __init__(
        self,
        keys: list[str],
        *,
        base_url: str = "https://api.deepseek.com",
        proxy: str = "",
        timeout: float = 30.0,
    ) -> None:
        self.keys = [str(k).strip() for k in keys if str(k).strip()]
        self.base_url = (base_url or "https://api.deepseek.com").rstrip("/")
        self.proxy = proxy
        self.timeout = float(timeout)

    def _endpoint(self) -> str:
        base = self.base_url
        if base.endswith("/v1"):
            base = base[:-3]
        return base + DEEPSEEK_SEARCH_PATH

    async def _request(self, body: dict[str, Any]) -> dict[str, Any]:
        if not self.keys:
            raise EngineError("DeepSeek 未配置 API Key")
        endpoint = self._endpoint()
        last = "DeepSeek 请求失败"
        async with make_async_client(
            proxy=self.proxy, timeout=self.timeout, follow_redirects=True
        ) as client:
            for key in self.keys:
                headers = {
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                }
                try:
                    response = await client.post(endpoint, headers=headers, json=body)
                except httpx.HTTPError as exc:
                    raise EngineError(f"DeepSeek 网络错误：{type(exc).__name__}") from exc
                if response.status_code in (401, 403, 429):
                    last = f"DeepSeek HTTP {response.status_code}（Key 不可用或限流）"
                    continue
                if response.status_code >= 400:
                    raise EngineError(
                        f"DeepSeek HTTP {response.status_code}：{_error_text(response, self.keys)}"
                    )
                try:
                    payload = response.json()
                except Exception as exc:
                    raise EngineError("DeepSeek 返回非 JSON") from exc
                if not isinstance(payload, dict):
                    raise EngineError("DeepSeek 返回格式异常")
                if payload.get("error"):
                    raise EngineError("DeepSeek 错误：" + _clean(payload.get("error"), 160))
                return payload
        raise EngineError(last)

    async def reverse(
        self,
        image: PreparedImage,
        *,
        query: str = "",
        count: int = 5,
        region: dict[str, Any] | None = None,
    ) -> list[Candidate]:
        count = max(1, min(int(count), 50))
        payload: dict[str, Any] = {
            "type": "image_to_image",
            "image": {"base64": image.base64},
            "count": count,
        }
        text = (query or "").strip()
        if text:
            payload["query"] = text[:10000]
        if isinstance(region, dict) and region:
            payload["image"]["region"] = region
        data = await self._request(payload)
        return parse_deepseek_results(data)[:count]

    async def text(
        self, query: str, *, count: int = 5, orientation: str = "any"
    ) -> list[Candidate]:
        text = (query or "").strip()
        if not text:
            raise EngineError("DeepSeek 文本搜图需要 query")
        payload = {
            "type": "text_to_image",
            "query": text[:10000],
            "count": max(1, min(int(count), 50)),
        }
        data = await self._request(payload)
        return parse_deepseek_results(data)[: max(1, min(int(count), 50))]


# ---------------------------------------------------------------------------
# Yandex
# ---------------------------------------------------------------------------

def parse_yandex_sites(page: str) -> list[dict[str, Any]] | None:
    for pattern in (
        r'<div[^>]*id="ImagesApp-[^"]*"[^>]*data-state="(.*?)"',
        r'<div[^>]*class="[^"]*Root[^"]*"[^>]*data-state="(.*?)"',
    ):
        match = re.search(pattern, page or "", re.S)
        if not match:
            continue
        try:
            state = json.loads(html_lib.unescape(match.group(1)))
        except Exception:
            continue
        sites = ((state.get("initialState") or {}).get("cbirSites") or {}).get("sites")
        if isinstance(sites, list):
            return [s for s in sites if isinstance(s, dict)]
    return None


def yandex_candidates(sites: list[dict[str, Any]], limit: int = 5) -> list[Candidate]:
    out: list[Candidate] = []
    for site in sites:
        original = site.get("originalImage") if isinstance(site.get("originalImage"), dict) else {}
        thumb_obj = site.get("thumb") if isinstance(site.get("thumb"), dict) else {}
        image_url = _http_url(original.get("url")) or _http_url(thumb_obj.get("url"))
        thumbnail = _http_url(thumb_obj.get("url"))
        page_url = _http_url(site.get("url"))
        title = _clean(site.get("title"), 200)
        if not page_url and not image_url:
            continue
        out.append(
            Candidate(
                engine="yandex",
                title=title,
                page_url=page_url,
                image_url=image_url or thumbnail,
                thumbnail_url=thumbnail or image_url,
                snippet=_clean(site.get("description"), 160),
                source=_clean(site.get("domain"), 80) or _host(page_url),
            )
        )
        if len(out) >= limit:
            break
    return out


class YandexEngine:
    name = "yandex"

    def __init__(self, *, proxy: str = "", timeout: float = 35.0) -> None:
        self.proxy = proxy
        self.timeout = float(timeout)

    async def reverse(
        self,
        image: PreparedImage,
        *,
        query: str = "",
        count: int = 5,
        region: dict[str, Any] | None = None,
    ) -> list[Candidate]:
        deadline = time.monotonic() + max(5.0, self.timeout)
        errors: list[str] = []
        for host in YANDEX_HOSTS:
            remaining = deadline - time.monotonic()
            if remaining <= 2.0:
                break
            try:
                async with make_async_client(
                    proxy=self.proxy,
                    timeout=remaining,
                    follow_redirects=True,
                    headers={"Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8,ru;q=0.7"},
                ) as client:
                    response = await client.post(
                        f"{host}/images/search",
                        params={"rpt": "imageview", "cbir_page": "sites"},
                        data={"prg": "1"},
                        files={"upfile": ("blob", image.data, "image/jpeg")},
                    )
                if response.status_code != 200:
                    errors.append(f"{_host(host)} HTTP {response.status_code}")
                    continue
                sites = parse_yandex_sites(response.text)
                if sites is None:
                    errors.append(f"{_host(host)} 页面结构异常或空壳")
                    continue
                return yandex_candidates(sites, count)
            except httpx.TimeoutException:
                errors.append(f"{_host(host)} 超时")
                continue
            except httpx.HTTPError as exc:
                errors.append(f"{_host(host)} {type(exc).__name__}")
                continue
            except Exception as exc:
                errors.append(f"{_host(host)} {type(exc).__name__}")
                continue
        raise EngineError("Yandex 失败：" + ("；".join(errors[-3:]) or "请求超时"))

    async def text(
        self, query: str, *, count: int = 5, orientation: str = "any"
    ) -> list[Candidate]:
        return []


# ---------------------------------------------------------------------------
# IQDB
# ---------------------------------------------------------------------------

_IQDB_BLOCK_RE = re.compile(r"<table\b[\s\S]*?</table>", re.I)
_IQDB_SIM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*similarity", re.I)
_IQDB_LINK_RE = re.compile(
    r"""<td[^>]*class=['"]image['"][^>]*>\s*<a\s+href=["']([^"']+)["']""", re.I
)
_IQDB_THUMB_RE = re.compile(r"""<img\s+[^>]*src=["']([^"']+)["']""", re.I)
_IQDB_SITE_RE = re.compile(
    r"""class=['"]service-icon['"][^>]*>\s*([^<]{1,40}?)\s*</td>""", re.I
)
_IQDB_TAGS_RE = re.compile(r"""(?:title|alt)=["']([^"']{1,200})["']""", re.I)


def parse_iqdb_results(page: str, *, min_similarity: float = 70.0) -> list[Candidate]:
    out: list[Candidate] = []
    for block in _IQDB_BLOCK_RE.findall(page or ""):
        sim = _IQDB_SIM_RE.search(block)
        link = _IQDB_LINK_RE.search(block)
        if not sim or not link:
            continue
        try:
            similarity = float(sim.group(1))
        except ValueError:
            continue
        if similarity < min_similarity:
            continue
        page_url = _http_url(link.group(1).strip())
        if page_url.startswith("/"):
            page_url = "https://iqdb.org" + page_url
        if not page_url:
            continue
        thumb = _IQDB_THUMB_RE.search(block)
        image_url = _http_url(thumb.group(1).strip()) if thumb else ""
        site = _IQDB_SITE_RE.search(block)
        title = (site.group(1) if site else "").strip()
        if not title:
            tags = _IQDB_TAGS_RE.search(block)
            title = (tags.group(1) if tags else "").strip()
        out.append(
            Candidate(
                engine="iqdb",
                title=_clean(title, 120),
                page_url=page_url,
                image_url=image_url,
                thumbnail_url=image_url,
                snippet=f"IQDB 相似度 {similarity:g}%（booru 库命中，仅作线索）",
                source="iqdb.org",
                similarity=similarity,
            )
        )
    return out


class IqdbEngine:
    name = "iqdb"

    def __init__(
        self, *, proxy: str = "", timeout: float = 70.0, min_similarity: float = 70.0
    ) -> None:
        self.proxy = proxy
        self.timeout = max(float(timeout), 70.0)
        self.min_similarity = float(min_similarity)

    async def reverse(
        self,
        image: PreparedImage,
        *,
        query: str = "",
        count: int = 5,
        region: dict[str, Any] | None = None,
    ) -> list[Candidate]:
        try:
            async with make_async_client(
                proxy=self.proxy, timeout=self.timeout, follow_redirects=True
            ) as client:
                response = await client.post(
                    IQDB_URL,
                    files={"file": ("image.jpg", image.data, "image/jpeg")},
                )
            if response.status_code != 200:
                raise EngineError(f"IQDB HTTP {response.status_code}")
            return parse_iqdb_results(
                response.text, min_similarity=self.min_similarity
            )[: max(1, int(count))]
        except EngineError:
            raise
        except httpx.TimeoutException as exc:
            raise EngineError("IQDB 超时") from exc
        except httpx.HTTPError as exc:
            raise EngineError(f"IQDB 网络错误：{type(exc).__name__}") from exc

    async def text(
        self, query: str, *, count: int = 5, orientation: str = "any"
    ) -> list[Candidate]:
        return []


# ---------------------------------------------------------------------------
# SauceNAO
# ---------------------------------------------------------------------------

def _saucenao_page_url(detail: dict[str, Any]) -> str:
    if detail.get("pixiv_id"):
        return f"https://www.pixiv.net/artworks/{detail['pixiv_id']}"
    if detail.get("pawoo_id"):
        return f"https://pawoo.net/@{detail.get('pawoo_user_acct', '')}/{detail['pawoo_id']}"
    if detail.get("getchu_id"):
        return f"https://www.getchu.com/soft.phtml?id={detail['getchu_id']}"
    source = str(detail.get("source") or "").strip()
    if source.lower().startswith(("http://", "https://")):
        return source
    urls = detail.get("ext_urls") or []
    for url in urls if isinstance(urls, list) else []:
        text = str(url or "").strip()
        if text.lower().startswith(("http://", "https://")):
            return text
    return ""


def _saucenao_author(detail: dict[str, Any]) -> str:
    for field in (
        "author",
        "member_name",
        "creator",
        "twitter_user_handle",
        "author_name",
        "user_name",
        "artist",
        "company",
    ):
        value = detail.get(field)
        if value:
            if isinstance(value, list):
                return ", ".join(str(x) for x in value)
            return str(value)
    return ""


def _saucenao_title(detail: dict[str, Any]) -> str:
    for field in ("title", "material", "jp_name", "eng_name"):
        value = detail.get(field)
        if value:
            return _clean(value, 200)
    source = str(detail.get("source") or "").strip()
    if source and not source.lower().startswith(("http://", "https://")):
        return _clean(source, 200)
    return ""


def parse_saucenao_results(payload: Any, engine_name: str = "saucenao") -> list[Candidate]:
    if not isinstance(payload, dict):
        return []
    items = payload.get("results")
    if not isinstance(items, list):
        return []
    out: list[Candidate] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        header = item.get("header") if isinstance(item.get("header"), dict) else {}
        detail = item.get("data") if isinstance(item.get("data"), dict) else {}
        raw_similarity = header.get("similarity")
        try:
            similarity = float(raw_similarity)
        except (TypeError, ValueError):
            similarity = None
        page_url = _saucenao_page_url(detail)
        thumb = _http_url(header.get("thumbnail"))
        title = _saucenao_title(detail)
        author = _saucenao_author(detail)
        if not page_url and not thumb:
            continue
        parts: list[str] = []
        if header.get("index_name"):
            parts.append(_clean(header.get("index_name"), 60))
        if author:
            parts.append(f"作者: {_clean(author, 80)}")
        if similarity is not None:
            parts.append(f"相似度 {similarity:g}%")
        out.append(
            Candidate(
                engine=engine_name,
                title=title or (f"来源: {_clean(detail.get('source'), 80)}" if detail.get("source") else ""),
                page_url=page_url,
                image_url=thumb,
                thumbnail_url=thumb,
                snippet="；".join(parts)[:240],
                source="saucenao",
                similarity=similarity,
                meta={"author": author, "index_name": str(header.get("index_name") or "")},
            )
        )
    return out


class SauceNaoEngine:
    name = "saucenao"

    def __init__(
        self, keys: list[str], *, proxy: str = "", timeout: float = 40.0
    ) -> None:
        self.keys = [str(k).strip() for k in keys if str(k).strip()]
        self.proxy = proxy
        self.timeout = float(timeout)

    async def reverse(
        self,
        image: PreparedImage,
        *,
        query: str = "",
        count: int = 5,
        region: dict[str, Any] | None = None,
    ) -> list[Candidate]:
        if not self.keys:
            raise EngineError("SauceNAO 未配置 API Key")
        last = "SauceNAO 请求失败"
        async with make_async_client(
            proxy=self.proxy, timeout=self.timeout, follow_redirects=True
        ) as client:
            for key in self.keys:
                data = {
                    "output_type": "2",
                    "db": "999",
                    "numres": str(max(8, min(int(count) * 2, 20))),
                    "minsim": "30",
                    "api_key": key,
                }
                try:
                    response = await client.post(
                        SAUCENAO_URL,
                        data=data,
                        files={"file": ("image.jpg", image.data, "image/jpeg")},
                    )
                except httpx.HTTPError as exc:
                    raise EngineError(f"SauceNAO 网络错误：{type(exc).__name__}") from exc
                if response.status_code in (401, 403, 429):
                    last = f"SauceNAO HTTP {response.status_code}：{_error_text(response, self.keys)}"
                    continue
                if response.status_code >= 400:
                    raise EngineError(
                        f"SauceNAO HTTP {response.status_code}：{_error_text(response, self.keys)}"
                    )
                try:
                    payload = response.json()
                except Exception as exc:
                    raise EngineError("SauceNAO 返回非 JSON") from exc
                header = payload.get("header") if isinstance(payload, dict) else None
                if isinstance(header, dict) and header.get("status") not in (None, 0, "0"):
                    last = _clean(header.get("message"), 160) or "SauceNAO 返回错误"
                    continue
                return parse_saucenao_results(payload)[: max(1, int(count))]
        raise EngineError(last)

    async def text(
        self, query: str, *, count: int = 5, orientation: str = "any"
    ) -> list[Candidate]:
        return []


# ---------------------------------------------------------------------------
# Google Lens / Google Images (SerpAPI)
# ---------------------------------------------------------------------------

def parse_google_lens_results(
    payload: Any, engine_name: str = "google_lens"
) -> list[Candidate]:
    if not isinstance(payload, dict):
        return []
    out: list[Candidate] = []
    seen: set[str] = set()
    for group in ("exact_matches", "visual_matches"):
        items = payload.get(group)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            page_url = _http_url(item.get("link") or item.get("source_url"))
            image_url = _http_url(item.get("image")) or _http_url(item.get("thumbnail"))
            thumbnail = _http_url(item.get("thumbnail"))
            title = _clean(item.get("title") or item.get("source") or item.get("snippet"), 200)
            if not page_url and not image_url:
                continue
            key = page_url or image_url
            if key in seen:
                continue
            seen.add(key)
            out.append(
                Candidate(
                    engine=engine_name,
                    title=title,
                    page_url=page_url,
                    image_url=image_url,
                    thumbnail_url=thumbnail or image_url,
                    snippet=_clean(item.get("snippet"), 160),
                    source=_clean(item.get("source"), 80) or _host(page_url),
                    meta={"group": group},
                )
            )
    return out


class GoogleLensEngine:
    name = "google_lens"

    def __init__(
        self, keys: list[str], *, proxy: str = "", timeout: float = 40.0
    ) -> None:
        self.keys = [str(k).strip() for k in keys if str(k).strip()]
        self.proxy = proxy
        self.timeout = float(timeout)

    async def reverse(
        self,
        image: PreparedImage,
        *,
        query: str = "",
        count: int = 5,
        region: dict[str, Any] | None = None,
    ) -> list[Candidate]:
        if not self.keys:
            raise EngineError("Google Lens 未配置 SerpAPI Key")
        jpeg = image.data
        if len(jpeg) > 500 * 1024:
            jpeg = shrink_jpeg(image.data, 480 * 1024)
        if not jpeg:
            raise EngineError("Google Lens 上传图片压缩失败")
        last = "Google Lens 请求失败"
        async with make_async_client(
            proxy=self.proxy, timeout=self.timeout, follow_redirects=True
        ) as client:
            for key in self.keys:
                try:
                    upload = await client.post(
                        SERPAPI_IMAGE_URL,
                        data={"api_key": key},
                        files={"image": ("upload.jpg", jpeg, "image/jpeg")},
                    )
                except httpx.HTTPError as exc:
                    raise EngineError(f"SerpAPI 上传网络错误：{type(exc).__name__}") from exc
                if upload.status_code in (401, 403, 429):
                    last = f"SerpAPI HTTP {upload.status_code}：{_error_text(upload, self.keys)}"
                    continue
                if upload.status_code >= 400:
                    raise EngineError(
                        f"SerpAPI 上传失败 HTTP {upload.status_code}：{_error_text(upload, self.keys)}"
                    )
                try:
                    upload_payload = upload.json()
                except Exception as exc:
                    raise EngineError("SerpAPI 上传返回非 JSON") from exc
                image_id = upload_payload.get("image_id") if isinstance(upload_payload, dict) else None
                if not image_id:
                    raise EngineError("SerpAPI 上传未返回 image_id")
                try:
                    search = await client.get(
                        SERPAPI_SEARCH_URL,
                        params={
                            "engine": "google_lens",
                            "api_key": key,
                            "image_id": image_id,
                            "type": "all",
                        },
                    )
                except httpx.HTTPError as exc:
                    raise EngineError(f"Google Lens 网络错误：{type(exc).__name__}") from exc
                if search.status_code in (401, 403, 429):
                    last = f"SerpAPI HTTP {search.status_code}：{_error_text(search, self.keys)}"
                    continue
                if search.status_code >= 400:
                    raise EngineError(
                        f"Google Lens HTTP {search.status_code}：{_error_text(search, self.keys)}"
                    )
                try:
                    payload = search.json()
                except Exception as exc:
                    raise EngineError("Google Lens 返回非 JSON") from exc
                if isinstance(payload, dict) and payload.get("error"):
                    message = _clean(payload.get("error"), 160)
                    lowered = message.lower()
                    if "no results" in lowered or "hasn't returned any results" in lowered:
                        return []
                    raise EngineError(f"Google Lens：{message}")
                return parse_google_lens_results(payload)[: max(1, int(count))]
        raise EngineError(last)

    async def text(
        self, query: str, *, count: int = 5, orientation: str = "any"
    ) -> list[Candidate]:
        return []


def parse_google_images_results(
    payload: Any, engine_name: str = "google_images"
) -> list[Candidate]:
    if not isinstance(payload, dict):
        return []
    items = payload.get("images_results")
    if not isinstance(items, list):
        return []
    out: list[Candidate] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        page_url = _http_url(item.get("link") or item.get("source_link") or item.get("source"))
        image_url = _http_url(item.get("original")) or _http_url(item.get("thumbnail"))
        thumbnail = _http_url(item.get("thumbnail"))
        if not page_url and not image_url:
            continue
        title = _clean(item.get("title"), 200)
        width = item.get("original_width") if isinstance(item.get("original_width"), int) else None
        height = item.get("original_height") if isinstance(item.get("original_height"), int) else None
        out.append(
            Candidate(
                engine=engine_name,
                title=title,
                page_url=page_url,
                image_url=image_url,
                thumbnail_url=thumbnail or image_url,
                snippet=_clean(item.get("snippet"), 160),
                source=_clean(item.get("source"), 80) or _host(page_url),
                width=width,
                height=height,
            )
        )
    return out


class GoogleImagesEngine:
    name = "google_images"

    def __init__(
        self, keys: list[str], *, proxy: str = "", timeout: float = 40.0
    ) -> None:
        self.keys = [str(k).strip() for k in keys if str(k).strip()]
        self.proxy = proxy
        self.timeout = float(timeout)

    async def reverse(
        self,
        image: PreparedImage,
        *,
        query: str = "",
        count: int = 5,
        region: dict[str, Any] | None = None,
    ) -> list[Candidate]:
        return []

    async def text(
        self, query: str, *, count: int = 5, orientation: str = "any"
    ) -> list[Candidate]:
        if not self.keys:
            raise EngineError("Google Images 未配置 SerpAPI Key")
        last = "Google Images 请求失败"
        async with make_async_client(
            proxy=self.proxy, timeout=self.timeout, follow_redirects=True
        ) as client:
            for key in self.keys:
                try:
                    response = await client.get(
                        SERPAPI_SEARCH_URL,
                        params={
                            "engine": "google_images",
                            "q": query,
                            "api_key": key,
                            "hl": "zh-cn",
                            "gl": "cn",
                        },
                    )
                except httpx.HTTPError as exc:
                    raise EngineError(f"Google Images 网络错误：{type(exc).__name__}") from exc
                if response.status_code in (401, 403, 429):
                    last = f"SerpAPI HTTP {response.status_code}：{_error_text(response, self.keys)}"
                    continue
                if response.status_code >= 400:
                    raise EngineError(
                        f"Google Images HTTP {response.status_code}：{_error_text(response, self.keys)}"
                    )
                try:
                    payload = response.json()
                except Exception as exc:
                    raise EngineError("Google Images 返回非 JSON") from exc
                if isinstance(payload, dict) and payload.get("error"):
                    message = _clean(payload.get("error"), 160)
                    lowered = message.lower()
                    if "no results" in lowered or "hasn't returned any results" in lowered:
                        return []
                    raise EngineError(f"Google Images：{message}")
                return parse_google_images_results(payload)[: max(1, int(count))]
        raise EngineError(last)


# ---------------------------------------------------------------------------
# Bing Images (text to image)
# ---------------------------------------------------------------------------

_BING_ANCHOR_RE = re.compile(r"<a\b[^>]*>", re.I)
_BING_M_ATTR_RE = re.compile(r'\bm="([^"]*)"|\bm=\'([^\']*)\'')


def parse_bing_images(page: str, limit: int = 20) -> list[Candidate]:
    out: list[Candidate] = []
    for tag in _BING_ANCHOR_RE.findall(page or ""):
        if "iusc" not in tag:
            continue
        match = _BING_M_ATTR_RE.search(tag)
        if not match:
            continue
        raw = match.group(1) if match.group(1) is not None else match.group(2)
        try:
            data = json.loads(html_lib.unescape(raw))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        image_url = _http_url(data.get("murl"))
        thumbnail = _http_url(data.get("turl"))
        page_url = _http_url(data.get("purl"))
        title = _clean(data.get("t") or data.get("desc"), 200)
        if not page_url and not image_url:
            continue
        out.append(
            Candidate(
                engine="bing",
                title=title,
                page_url=page_url,
                image_url=image_url or thumbnail,
                thumbnail_url=thumbnail or image_url,
                snippet=_clean(data.get("desc"), 160),
                source=_host(page_url),
                meta={"md5": str(data.get("md5") or "")},
            )
        )
        if len(out) >= limit:
            break
    return out


_ORIENTATION_QFT = {
    "landscape": "+filterui:aspect-wide",
    "portrait": "+filterui:aspect-tall",
    "square": "+filterui:aspect-square",
}


class BingImagesEngine:
    name = "bing"

    def __init__(self, *, proxy: str = "", timeout: float = 25.0) -> None:
        self.proxy = proxy
        self.timeout = float(timeout)

    async def reverse(
        self,
        image: PreparedImage,
        *,
        query: str = "",
        count: int = 5,
        region: dict[str, Any] | None = None,
    ) -> list[Candidate]:
        return []

    async def text(
        self, query: str, *, count: int = 5, orientation: str = "any"
    ) -> list[Candidate]:
        text = (query or "").strip()
        if not text:
            raise EngineError("Bing 文本搜图需要 query")
        params: dict[str, Any] = {
            "q": text,
            "first": 0,
            "count": max(5, min(int(count) * 2, 35)),
            "mmasync": 1,
        }
        qft = _ORIENTATION_QFT.get((orientation or "any").lower())
        if qft:
            params["qft"] = qft
        try:
            async with make_async_client(
                proxy=self.proxy,
                timeout=self.timeout,
                follow_redirects=True,
                headers={"Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"},
            ) as client:
                response = await client.get(BING_IMAGES_URL, params=params)
        except httpx.TimeoutException as exc:
            raise EngineError("Bing 图片搜索超时") from exc
        except httpx.HTTPError as exc:
            raise EngineError(f"Bing 网络错误：{type(exc).__name__}") from exc
        if response.status_code != 200:
            raise EngineError(f"Bing HTTP {response.status_code}")
        candidates = parse_bing_images(response.text, limit=max(5, int(count) * 2))
        if not candidates and "captcha" in response.text.lower():
            raise EngineError("Bing 返回验证页")
        return candidates[: max(1, int(count))]
