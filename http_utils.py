"""HTTP helpers with SSRF guard and bounded image downloads."""
from __future__ import annotations

import asyncio
import ipaddress
import socket
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
_FAKE_IP_NET = ipaddress.ip_network("198.18.0.0/15")
_DIRECT_VALUES = {"direct", "直连", "none", "off"}


class UrlSecurityError(ValueError):
    """Raised when a URL is not a safe public HTTP(S) image address."""


def normalize_url(value: Any) -> str:
    text = str(value or "").strip()
    if text.startswith("//"):
        text = "https:" + text
    return text


def _is_public_ip(address: str, allow_fake_ip: bool) -> bool:
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return False
    if (
        allow_fake_ip
        and isinstance(ip, ipaddress.IPv4Address)
        and ip in _FAKE_IP_NET
    ):
        return True
    return bool(ip.is_global)


async def ensure_public_http_url(url: Any, *, allow_fake_ip: bool = True) -> str:
    """Validate scheme, host, and resolved addresses before a request."""
    text = normalize_url(url)
    try:
        parsed = urlparse(text)
        port = parsed.port
    except ValueError as exc:
        raise UrlSecurityError("图片地址格式不正确") from exc
    if parsed.scheme not in ("http", "https"):
        raise UrlSecurityError("仅支持 http/https 图片地址")
    if not parsed.hostname:
        raise UrlSecurityError("图片地址缺少主机名")
    if parsed.username or parsed.password:
        raise UrlSecurityError("图片地址不能包含用户名或密码")
    host = parsed.hostname.lower()
    if host == "localhost" or host.endswith(".localhost"):
        raise UrlSecurityError("不允许访问本机地址")
    port = port or (443 if parsed.scheme == "https" else 80)
    literal = False
    try:
        ipaddress.ip_address(host)
        literal = True
    except ValueError:
        literal = False
    if literal:
        addresses = [host]
    else:
        loop = asyncio.get_running_loop()
        try:
            infos = await asyncio.wait_for(
                loop.getaddrinfo(host, port, type=socket.SOCK_STREAM), timeout=5.0
            )
        except Exception as exc:
            raise UrlSecurityError("图片地址域名解析失败") from exc
        addresses = []
        for info in infos or []:
            try:
                address = info[4][0]
            except Exception:
                continue
            if address:
                addresses.append(str(address))
        if not addresses:
            raise UrlSecurityError("图片地址域名解析失败")
    if not all(_is_public_ip(addr, allow_fake_ip) for addr in addresses):
        raise UrlSecurityError("图片地址指向非公网地址，已拒绝")
    return text


def make_async_client(
    *,
    proxy: str = "",
    timeout: float = 20.0,
    follow_redirects: bool = True,
    headers: dict[str, str] | None = None,
) -> httpx.AsyncClient:
    """Build an AsyncClient that honors env proxy unless overridden."""
    timeout = max(1.0, float(timeout))
    merged_headers = {"User-Agent": USER_AGENT}
    if headers:
        merged_headers.update(headers)
    kwargs: dict[str, Any] = {
        "timeout": httpx.Timeout(timeout, connect=min(10.0, timeout)),
        "follow_redirects": follow_redirects,
        "headers": merged_headers,
    }
    proxy_value = str(proxy or "").strip()
    direct = proxy_value.lower() in _DIRECT_VALUES
    kwargs["trust_env"] = not direct
    if proxy_value and not direct:
        kwargs["proxy"] = proxy_value
    try:
        return httpx.AsyncClient(**kwargs)
    except TypeError:
        if "proxy" in kwargs:
            kwargs["proxies"] = kwargs.pop("proxy")
        else:
            kwargs.pop("proxies", None)
        return httpx.AsyncClient(**kwargs)


async def download_image(
    url: str,
    *,
    max_bytes: int,
    allow_fake_ip: bool = True,
    referer: str = "",
    timeout: float = 12.0,
    proxy: str = "",
    client: httpx.AsyncClient | None = None,
    max_redirects: int = 3,
) -> bytes:
    """Download image bytes with redirect validation and a hard size cap."""
    current = normalize_url(url)
    headers = {
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    if referer:
        headers["Referer"] = referer
    own_client = client is None
    if own_client:
        client = make_async_client(
            proxy=proxy, timeout=timeout, follow_redirects=False, headers=headers
        )
    try:
        for _ in range(max_redirects + 1):
            current = await ensure_public_http_url(
                current, allow_fake_ip=allow_fake_ip
            )
            async with client.stream("GET", current, headers=headers) as response:
                status = response.status_code
                if status in (301, 302, 303, 307, 308):
                    location = response.headers.get("location")
                    if not location:
                        raise ValueError(f"HTTP {status} 重定向缺少地址")
                    current = urljoin(current, location)
                    continue
                if status != 200:
                    raise ValueError(f"HTTP {status}")
                content_type = (response.headers.get("content-type") or "").lower()
                if content_type.startswith("text/") or "html" in content_type:
                    raise ValueError("返回内容不是图片")
                chunks: list[bytes] = []
                total = 0
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError("图片超过大小限制")
                    chunks.append(chunk)
                data = b"".join(chunks)
                if not data:
                    raise ValueError("图片内容为空")
                return data
        raise ValueError("图片重定向次数过多")
    except httpx.TimeoutException as exc:
        raise ValueError("下载超时") from exc
    except httpx.HTTPError as exc:
        raise ValueError(f"下载失败：{type(exc).__name__}") from exc
    finally:
        if own_client:
            await client.aclose()
