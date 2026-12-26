"""AstrBot plugin: multi-engine image lookup with LLM tools."""
from __future__ import annotations

import asyncio
import math
import os
import re
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.message_components import Image, Reply
from astrbot.api.star import Context, Star, StarTools

try:
    from astrbot.api import FunctionTool
except Exception:  # pragma: no cover - older AstrBot layout
    from astrbot.api.provider import FunctionTool  # type: ignore

try:
    from .cache import ReverseCache
    from .formatting import format_find, format_reverse
    from .http_utils import download_image, make_async_client
    from .image_utils import prepare_image
    from .models import Candidate, ImageInputError, PreparedImage, SearchOutcome
    from .service import SearchService, SearchSettings
except ImportError:  # pragma: no cover - top-level module import
    from cache import ReverseCache
    from formatting import format_find, format_reverse
    from http_utils import download_image, make_async_client
    from image_utils import prepare_image
    from models import Candidate, ImageInputError, PreparedImage, SearchOutcome
    from service import SearchService, SearchSettings

PLUGIN_NAME = "astrbot_plugin_image_lookup"
PLUGIN_VERSION = "0.1.0"
RESULT_TTL_SECONDS = 3600
RECENT_MAX_IMAGES = 12
RECENT_MAX_SESSIONS = 100
TEMP_MAX_AGE_SECONDS = 3600
MAX_SEND_HARD_LIMIT = 10

REVERSE_DESC = (
    "以图搜图（后台任务）：用一张图片找来源、原帖、出处、作者或相似图片。"
    "当用户想知道某张图片的来源/出处/原图/原作者，或想找与它相似的图时调用。"
    "图片自动取用：当前消息里的图片 → 引用消息里的图片 → 本会话最近 5 分钟内收到的图片；"
    "也可用 image_url 指定公网图片地址。多引擎检索（DeepSeek、Yandex、IQDB，可选 Google Lens、SauceNAO），"
    "返回候选来源页与指纹一致性判断。"
    "调用后任务在后台执行并立即返回；完成后结果会自动回到会话，本轮先简短告诉用户正在搜索，不要编造结果。"
    "不要用于：普通文字资料检索；只凭文字想找某主题的图片（用 find_image）；用户只是夸图好看或聊图片内容、并未要求来源/相似图时不要调用。"
)

REVERSE_PARAMS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "可选的辅助检索文本（如用户提到的角色、主题或风格）；没有就留空。",
        },
        "image_source": {
            "type": "string",
            "enum": ["auto", "current", "quoted", "recent"],
            "description": "取图来源：auto 依次尝试当前消息、引用消息、最近图片；也可显式指定 current/quoted/recent。默认 auto。",
        },
        "image_index": {
            "type": "integer",
            "description": "所选来源有多张图片时取第几张（从 1 开始，默认 1）。",
        },
        "image_url": {
            "type": "string",
            "description": "可选：直接用公网 http/https 图片 URL 搜索，优先级高于从消息取图。",
        },
        "region": {
            "type": "object",
            "description": "可选：只搜索图片中的某个区域（相对坐标 0~1）；仅 DeepSeek 引擎使用。",
            "properties": {
                "x_min": {"type": "number"},
                "y_min": {"type": "number"},
                "x_max": {"type": "number"},
                "y_max": {"type": "number"},
            },
        },
        "force": {
            "type": "boolean",
            "description": "忽略缓存强制重搜（用户说“重搜/重新查/再找一遍”时设为 true）。",
        },
    },
    "required": [],
}

FIND_DESC = (
    "按文字描述找图（找照片、插图、素材）。当用户想要某个主题、人物、物品、场景或风格的图片，或需要配图时调用，例如“找一张99A坦克的照片”。"
    "返回候选图片的编号、标题和来源页。它不会直接发送图片。"
    "是否发图由你判断：用户明确想看图、要图、要求配图时，再调用 send_image(image_ids=[…]) 并填入这里返回的编号；"
    "如果只是核实某个东西长什么样、找线索或补充信息，不必发图，直接根据标题和来源页回答。"
    "不要用于找文字资料、网页或新闻（用文字搜索工具）；不要用于以图搜图（用 reverse_image_search）。"
)

FIND_PARAMS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "图片搜索关键词，尽量简短具体（如 99A主战坦克、赛博朋克城市夜景）。",
        },
        "count": {
            "type": "integer",
            "description": "希望返回的候选数量（默认 5，最大 10）。",
        },
        "orientation": {
            "type": "string",
            "enum": ["any", "landscape", "portrait", "square"],
            "description": "可选：图片方向偏好（横图/竖图/方图/不限）。",
        },
    },
    "required": ["query"],
}

SEND_DESC = (
    "把最近一次 find_image 或 reverse_image_search 结果中的图片发送到当前会话。"
    "image_ids 填那些结果中方括号里的编号，如 [“img_3”] 或 [“img_3”, “img_4”]；一次最多发送插件配置的上限（默认 3 张）。"
    "只在用户明确想看图片、要图、要求配图时调用；只是核实信息、总结来源或找线索时不要调用。"
)

SEND_PARAMS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "image_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": "要发送的图片编号列表，如 [“img_3”]；必须来自最近的搜图结果。",
        },
    },
    "required": ["image_ids"],
}


class ImageLookupPlugin(Star):
    """Multi-engine image lookup with LLM tools and session-scoped results."""

    def __init__(self, context: Context, config: Any = None) -> None:
        super().__init__(context)
        self.config = config if config is not None else {}
        self._tools: dict[str, Any] = {}
        self._recent: dict[str, list[dict[str, Any]]] = {}
        self._results: dict[str, dict[str, dict[str, Any]]] = {}
        self._result_counter: dict[str, int] = {}
        try:
            data_dir = Path(StarTools.get_data_dir(PLUGIN_NAME))
        except Exception:
            data_dir = Path(__file__).resolve().parent / "data"
        self.data_dir = data_dir
        try:
            self.temp_dir = data_dir.parent.parent / "temp" / PLUGIN_NAME
            self.temp_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            self.temp_dir = data_dir / "temp"
            try:
                self.temp_dir.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
        self._cache: ReverseCache | None = None
        try:
            self._cache = ReverseCache(
                self.data_dir / "reverse_cache.sqlite",
                ttl_seconds=self._int_cfg("cache_days", 30, 0, 3650) * 86400,
                log=logger,
            )
        except Exception as exc:
            logger.warning(f"[image_lookup] cache init failed: {type(exc).__name__}: {exc}")
        self._register_tools()

    # ------------------------------------------------------------------ lifecycle
    async def initialize(self) -> None:
        logger.info(
            f"[image_lookup] initialized v{PLUGIN_VERSION} tools={sorted(self._tools)} "
            f"data_dir={self.data_dir} temp_dir={self.temp_dir}"
        )

    async def terminate(self) -> None:
        if self._cache is not None:
            self._cache.close()
            self._cache = None
        logger.info("[image_lookup] terminated")

    # ------------------------------------------------------------------ config
    def _cfg(self, key: str, default: Any = None) -> Any:
        cfg = self.config
        value = None
        try:
            if isinstance(cfg, Mapping):
                value = cfg.get(key)
            elif hasattr(cfg, "get"):
                try:
                    value = cfg.get(key, None)
                except TypeError:
                    value = cfg.get(key)
        except Exception:
            value = None
        if value is None:
            try:
                value = getattr(cfg, key, None)
            except Exception:
                value = None
        if value is None or value == "":
            return default
        return value

    def _int_cfg(self, key: str, default: int, lo: int | None = None, hi: int | None = None) -> int:
        try:
            value = int(self._cfg(key, default))
        except (TypeError, ValueError):
            value = int(default)
        if lo is not None:
            value = max(lo, value)
        if hi is not None:
            value = min(hi, value)
        return value

    def _float_cfg(self, key: str, default: float, lo: float | None = None, hi: float | None = None) -> float:
        try:
            value = float(self._cfg(key, default))
        except (TypeError, ValueError):
            value = float(default)
        if lo is not None:
            value = max(lo, value)
        if hi is not None:
            value = min(hi, value)
        return value

    def _bool_cfg(self, key: str, default: bool) -> bool:
        value = self._cfg(key, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        text = str(value).strip().lower()
        if text in ("1", "true", "yes", "on", "是", "开"):
            return True
        if text in ("0", "false", "no", "off", "否", "关"):
            return False
        return bool(default)

    @staticmethod
    def _split_secrets(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, (list, tuple, set)):
            out: list[str] = []
            for item in value:
                for secret in ImageLookupPlugin._split_secrets(item):
                    if secret not in out:
                        out.append(secret)
            return out
        out = []
        for part in re.split(r"[\s,;]+", str(value)):
            part = part.strip()
            if part and part not in out:
                out.append(part)
        return out

    def _runtime_keys(self, umo: str | None, key_name: str, env_name: str) -> list[str]:
        keys: list[str] = []
        configs: list[Any] = []
        try:
            if umo:
                configs.append(self.context.get_config(umo=umo))
        except Exception:
            pass
        try:
            configs.append(self.context.get_config())
        except Exception:
            pass
        for cfg in configs:
            if not cfg:
                continue
            try:
                settings = cfg.get("provider_settings") or {}
                if hasattr(settings, "get"):
                    keys.extend(self._split_secrets(settings.get(key_name)))
            except Exception:
                pass
            try:
                keys.extend(self._split_secrets(cfg.get(key_name)))
            except Exception:
                pass
            if key_name == "websearch_deepseek_key" and not keys:
                try:
                    sources = cfg.get("provider_sources") or []
                    if isinstance(sources, list):
                        for source in sources:
                            if isinstance(source, dict) and str(source.get("id") or "") == "deepseek":
                                keys.extend(self._split_secrets(source.get("key")))
                except Exception:
                    pass
        env_value = os.environ.get(env_name) or ""
        keys.extend(self._split_secrets(env_value))
        deduped: list[str] = []
        for key in keys:
            if key and key not in deduped:
                deduped.append(key)
        return deduped

    def _make_settings(self, umo: str | None) -> SearchSettings:
        deepseek_keys = self._split_secrets(self._cfg("deepseek_api_key", ""))
        if not deepseek_keys:
            deepseek_keys = self._runtime_keys(umo, "websearch_deepseek_key", "DEEPSEEK_API_KEY")
        serpapi_keys = self._split_secrets(self._cfg("serpapi_key", ""))
        if not serpapi_keys:
            serpapi_keys = self._runtime_keys(umo, "websearch_serpapi_key", "SERPAPI_KEY")
        saucenao_keys = self._split_secrets(self._cfg("saucenao_key", ""))
        blocked = [
            part.strip().lower().lstrip(".")
            for part in re.split(r"[\s,;]+", str(self._cfg("blocked_domains", "")))
            if part.strip()
        ]
        same = self._int_cfg("hash_same_threshold", 8, 0, 64)
        similar = max(same, self._int_cfg("hash_similar_threshold", 20, 0, 64))
        return SearchSettings(
            deepseek_keys=deepseek_keys,
            deepseek_base_url=str(self._cfg("deepseek_base_url", "https://api.deepseek.com") or "https://api.deepseek.com"),
            serpapi_keys=serpapi_keys,
            saucenao_keys=saucenao_keys,
            proxy=str(self._cfg("proxy", "") or ""),
            engine_timeout=self._float_cfg("engine_timeout_seconds", 40.0, 5.0, 120.0),
            max_results_per_engine=self._int_cfg("max_results_per_engine", 5, 1, 20),
            max_results_total=self._int_cfg("max_results_total", 12, 1, 30),
            verify_candidates=self._int_cfg("verify_candidates", 12, 0, 30),
            same_threshold=same,
            similar_threshold=similar,
            max_download_bytes=self._int_cfg("download_max_mb", 8, 1, 32) * 1024 * 1024,
            max_input_bytes=self._int_cfg("max_input_mb", 25, 1, 64) * 1024 * 1024,
            image_max_edge=self._int_cfg("image_max_edge", 1600, 256, 4096),
            image_jpeg_quality=self._int_cfg("image_jpeg_quality", 88, 40, 95),
            allow_fake_ip=self._bool_cfg("allow_fake_ip", True),
            blocked_domains=blocked,
            enable_deepseek=self._bool_cfg("enable_deepseek", True),
            enable_google_lens=self._bool_cfg("enable_google_lens", False),
            enable_yandex=self._bool_cfg("enable_yandex", True),
            enable_saucenao=self._bool_cfg("enable_saucenao", False),
            enable_iqdb=self._bool_cfg("enable_iqdb", True),
            enable_bing_images=self._bool_cfg("enable_bing_images", True),
            enable_google_images=self._bool_cfg("enable_google_images", False),
            iqdb_min_similarity=self._float_cfg("iqdb_min_similarity", 70.0, 0.0, 100.0),
        )

    # ------------------------------------------------------------------ tools
    def _make_tool_handler(self, tool_name: str):
        async def _handler(*args: Any, **kwargs: Any) -> str:
            event: Any = None
            for arg in args:
                if isinstance(arg, AstrMessageEvent) or hasattr(arg, "unified_msg_origin"):
                    event = arg
                    break
            if event is None and args:
                event = args[-1]
            return await self._handle_tool(tool_name, event, kwargs)

        _handler.__name__ = f"image_lookup_{tool_name}_handler"
        return _handler

    def _register_tools(self) -> None:
        reverse_tool = FunctionTool(
            name="reverse_image_search",
            description=REVERSE_DESC,
            parameters=REVERSE_PARAMS,
            handler=self._make_tool_handler("reverse_image_search"),
            is_background_task=True,
            execution_timeout=300.0,
        )
        find_tool = FunctionTool(
            name="find_image",
            description=FIND_DESC,
            parameters=FIND_PARAMS,
            handler=self._make_tool_handler("find_image"),
            execution_timeout=90.0,
        )
        send_tool = FunctionTool(
            name="send_image",
            description=SEND_DESC,
            parameters=SEND_PARAMS,
            handler=self._make_tool_handler("send_image"),
            execution_timeout=90.0,
        )
        tools = (reverse_tool, find_tool, send_tool)
        for tool in tools:
            try:
                tool.handler_module_path = __name__
            except Exception:
                pass
            self._tools[tool.name] = tool
        try:
            self.context.add_llm_tools(*tools)
            logger.info(f"[image_lookup] registered tools: {[tool.name for tool in tools]}")
        except Exception as exc:
            logger.error(f"[image_lookup] register tools failed: {type(exc).__name__}: {exc}")

    async def _handle_tool(self, tool_name: str, event: Any, kwargs: dict[str, Any]) -> str:
        try:
            if tool_name == "reverse_image_search":
                return await self._handle_reverse(event, kwargs)
            if tool_name == "find_image":
                return await self._handle_find(event, kwargs)
            if tool_name == "send_image":
                return await self._handle_send(event, kwargs)
            return f"未知工具：{tool_name}"
        except Exception as exc:
            logger.error(
                f"[image_lookup] tool {tool_name} failed: {type(exc).__name__}: {exc}",
                exc_info=True,
            )
            return f"搜图工具内部错误：{type(exc).__name__}"

    # ------------------------------------------------------------------ event images
    @staticmethod
    def _event_umo(event: Any) -> str:
        try:
            return str(getattr(event, "unified_msg_origin", "") or "")
        except Exception:
            return ""

    @staticmethod
    def _event_components(event: Any) -> list[Any]:
        if event is None:
            return []
        getter = getattr(event, "get_messages", None)
        if callable(getter):
            try:
                components = getter()
                if components:
                    return list(components)
            except Exception:
                pass
        message = getattr(getattr(event, "message_obj", None), "message", None)
        if message is None:
            message = getattr(getattr(event, "message_obj", None), "message_chain", None)
        try:
            return list(message or [])
        except Exception:
            return []

    def _current_images(self, event: Any) -> list[Any]:
        return [c for c in self._event_components(event) if isinstance(c, Image)]

    def _quoted_images(self, event: Any) -> list[Any]:
        out: list[Any] = []
        for component in self._event_components(event):
            if isinstance(component, Reply):
                try:
                    chain = list(getattr(component, "chain", None) or [])
                except Exception:
                    chain = []
                out.extend(item for item in chain if isinstance(item, Image))
        return out

    def _recent_ttl(self) -> int:
        return self._int_cfg("recent_image_ttl_seconds", 300, 30, 3600)

    def _prune_recent(self, umo: str | None = None) -> None:
        ttl = self._recent_ttl()
        cutoff = time.time() - ttl
        names = [umo] if umo else list(self._recent)
        for name in names:
            entries = self._recent.get(name)
            if not entries:
                continue
            kept = [e for e in entries if float(e.get("ts", 0.0)) >= cutoff]
            if kept:
                self._recent[name] = kept
            else:
                self._recent.pop(name, None)
        if not umo and len(self._recent) > RECENT_MAX_SESSIONS:
            overflow = len(self._recent) - RECENT_MAX_SESSIONS
            for name in list(self._recent)[:overflow]:
                self._recent.pop(name, None)

    def _remember_event_images(self, event: Any) -> None:
        umo = self._event_umo(event)
        if not umo:
            return
        images = self._current_images(event) + self._quoted_images(event)
        if not images:
            return
        self._prune_recent(umo)
        entries = self._recent.setdefault(umo, [])
        known = {id(entry.get("image")) for entry in entries}
        now = time.time()
        for image in images:
            if id(image) in known:
                continue
            entries.append({"ts": now, "image": image})
            known.add(id(image))
        if len(entries) > RECENT_MAX_IMAGES:
            del entries[:-RECENT_MAX_IMAGES]

    def _recent_images(self, umo: str) -> list[Any]:
        self._prune_recent(umo)
        entries = self._recent.get(umo) or []
        images: list[Any] = []
        for entry in reversed(entries):
            image = entry.get("image")
            if isinstance(image, Image):
                images.append(image)
        return images

    @filter.on_llm_request()
    async def on_llm_request(self, event: AstrMessageEvent, req: Any = None) -> None:
        try:
            self._remember_event_images(event)
        except Exception as exc:
            logger.debug(f"[image_lookup] remember images failed: {type(exc).__name__}: {exc}")
        try:
            self._append_tool_hint(req)
        except Exception as exc:
            logger.debug(f"[image_lookup] append tool hint failed: {type(exc).__name__}: {exc}")

    def _append_tool_hint(self, req: Any) -> None:
        """Append a short per-request reminder so the model uses the image tools."""
        if req is None:
            return
        prompt = getattr(req, "system_prompt", None)
        if not isinstance(prompt, str) or "<image_lookup_tools>" in prompt:
            return
        toolset = getattr(req, "func_tool", None)
        tools = getattr(toolset, "tools", None) or []
        try:
            names = {str(getattr(tool, "name", "") or "") for tool in tools}
        except Exception:
            return
        wanted = {"reverse_image_search", "find_image", "send_image"}
        if not (names & wanted):
            return
        lines = ["<image_lookup_tools>"]
        if "reverse_image_search" in names:
            lines.append("- reverse_image_search：以图搜图/找来源/找相似图（后台任务，结果会自动回到会话）。")
        if "find_image" in names:
            lines.append("- find_image：按文字描述找图，返回带 img_N 编号的候选，不会自动发图。")
        if "send_image" in names:
            lines.append("- send_image：把候选编号对应的图片发到当前会话；用户明确想看/要图时才用，只核实信息不必发。")
            if "find_image" in names or "reverse_image_search" in names:
                lines.append("找到候选后若用户想看，直接调用 send_image（image_ids 填 img_N 这样的编号）。")
        lines.append("</image_lookup_tools>")
        try:
            req.system_prompt = prompt + "\n" + "\n".join(lines)
        except Exception:
            pass

    # ------------------------------------------------------------------ image input
    @staticmethod
    def _parse_region(value: Any) -> dict[str, float] | None:
        if value is None or value == "" or value == {}:
            return None
        if not isinstance(value, Mapping):
            raise ValueError("需要对象 {x_min, y_min, x_max, y_max}")
        try:
            x_min = float(value.get("x_min", 0.0))
            y_min = float(value.get("y_min", 0.0))
            x_max = float(value.get("x_max", 1.0))
            y_max = float(value.get("y_max", 1.0))
        except (TypeError, ValueError) as exc:
            raise ValueError("坐标必须是数字") from exc
        if not all(math.isfinite(v) for v in (x_min, y_min, x_max, y_max)):
            raise ValueError("坐标必须是有限数字")
        if not (0.0 <= x_min < x_max <= 1.0 and 0.0 <= y_min < y_max <= 1.0):
            raise ValueError("需满足 0<=x_min<x_max<=1 且 0<=y_min<y_max<=1")
        return {"x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max}

    async def _prepare_input_image(
        self, event: Any, kwargs: dict[str, Any], settings: SearchSettings
    ) -> PreparedImage:
        image_url = str(kwargs.get("image_url") or "").strip()
        max_input_mb = settings.max_input_bytes // (1024 * 1024)
        if image_url:
            try:
                async with make_async_client(
                    proxy=settings.proxy, timeout=15.0, follow_redirects=False
                ) as client:
                    raw = await download_image(
                        image_url,
                        max_bytes=settings.max_input_bytes,
                        allow_fake_ip=settings.allow_fake_ip,
                        timeout=15.0,
                        client=client,
                    )
            except Exception as exc:
                raise ImageInputError(f"image_url 下载失败：{exc}") from exc
            return await asyncio.to_thread(
                prepare_image,
                raw,
                max_side=settings.image_max_edge,
                jpeg_quality=settings.image_jpeg_quality,
            )
        source = str(kwargs.get("image_source") or "auto").strip().lower() or "auto"
        if source not in ("auto", "current", "quoted", "recent"):
            raise ImageInputError("image_source 只能是 auto/current/quoted/recent")
        try:
            index = int(kwargs.get("image_index") or 1)
        except (TypeError, ValueError):
            index = 1
        index = max(1, index)
        umo = self._event_umo(event)
        order = ("current", "quoted", "recent") if source == "auto" else (source,)
        chosen: list[Any] = []
        chosen_name = ""
        for name in order:
            if name == "current":
                candidates = self._current_images(event)
            elif name == "quoted":
                candidates = self._quoted_images(event)
            else:
                candidates = self._recent_images(umo) if umo else []
            if candidates:
                chosen = candidates
                chosen_name = name
                break
        if not chosen:
            ttl = self._recent_ttl()
            raise ImageInputError(
                f"当前消息、引用消息和最近 {ttl} 秒内都没有可用图片；请让用户发送图片、引用带图消息，或提供公网图片 URL"
            )
        if index > len(chosen):
            raise ImageInputError(f"{chosen_name} 来源只有 {len(chosen)} 张图片，image_index={index} 超出范围")
        component = chosen[index - 1]
        try:
            file_path = Path(await component.convert_to_file_path())
        except Exception as exc:
            raise ImageInputError(f"图片读取失败：{type(exc).__name__}") from exc
        try:
            if not file_path.is_file():
                raise ImageInputError("图片文件不存在")
            size = file_path.stat().st_size
            if size > settings.max_input_bytes:
                raise ImageInputError(f"图片超过 {max_input_mb} MiB 上限")
            raw = await asyncio.to_thread(file_path.read_bytes)
        except ImageInputError:
            raise
        except OSError as exc:
            raise ImageInputError(f"图片文件读取失败：{type(exc).__name__}") from exc
        return await asyncio.to_thread(
            prepare_image,
            raw,
            max_side=settings.image_max_edge,
            jpeg_quality=settings.image_jpeg_quality,
        )

    # ------------------------------------------------------------------ result store
    def _prune_results(self, umo: str) -> None:
        store = self._results.get(umo)
        if not store:
            return
        cutoff = time.time() - RESULT_TTL_SECONDS
        for result_id in list(store):
            entry = store.get(result_id)
            if not entry or float(entry.get("ts", 0.0)) < cutoff:
                store.pop(result_id, None)
        if not store:
            self._results.pop(umo, None)

    def _register_results(self, umo: str, candidates: list[Candidate]) -> None:
        if not umo or not candidates:
            return
        self._prune_results(umo)
        store = self._results.setdefault(umo, {})
        for candidate in candidates:
            counter = self._result_counter.get(umo, 0) + 1
            self._result_counter[umo] = counter
            result_id = f"img_{counter}"
            candidate.result_id = result_id
            store[result_id] = {"candidate": candidate, "ts": time.time()}
        while len(store) > 300:
            oldest = min(store, key=lambda key: float(store[key].get("ts", 0.0)))
            store.pop(oldest, None)

    def _lookup_result(self, umo: str, result_id: str) -> Candidate | None:
        self._prune_results(umo)
        entry = (self._results.get(umo) or {}).get(result_id)
        if not entry:
            return None
        candidate = entry.get("candidate")
        return candidate if isinstance(candidate, Candidate) else None

    # ------------------------------------------------------------------ reverse
    async def _handle_reverse(self, event: Any, kwargs: dict[str, Any]) -> str:
        if event is None:
            return "搜图失败：没有消息上下文"
        umo = self._event_umo(event)
        settings = self._make_settings(umo or None)
        query = str(kwargs.get("query") or "").strip()[:10000]
        try:
            region = self._parse_region(kwargs.get("region"))
        except ValueError as exc:
            return f"region 参数无效：{exc}。可以不传 region 搜索整张图。"
        force = self._bool_cfg_value(kwargs.get("force"), False)
        try:
            image = await self._prepare_input_image(event, kwargs, settings)
        except ImageInputError as exc:
            return f"无法进行以图搜图：{exc}"
        service = SearchService(settings, logger)
        cache = self._cache
        cache_days = self._int_cfg("cache_days", 30, 0, 3650)
        use_cache = self._bool_cfg("cache_enabled", True) and cache_days > 0 and cache is not None
        cache_key = service.reverse_cache_key(image, query, region) if use_cache else ""
        outcome: SearchOutcome | None = None
        if use_cache and cache is not None:
            cache.set_ttl(cache_days * 86400)
            if not force:
                payload = cache.get(cache_key)
                if isinstance(payload, dict):
                    cached = SearchOutcome.from_cache_dict(payload)
                    if cached.candidates:
                        outcome = cached
        if outcome is None:
            outcome = await service.reverse(image, query=query, region=region)
            if outcome.candidates and use_cache and cache is not None and cache_key:
                cache.set(cache_key, outcome.cache_dict())
        self._register_results(umo, outcome.candidates)
        text = format_reverse(
            outcome,
            same_threshold=settings.same_threshold,
            similar_threshold=settings.similar_threshold,
            max_items=settings.max_results_total,
        )
        logger.info(
            f"[image_lookup] reverse done umo={umo} engines={list(outcome.engine_counts)} "
            f"errors={list(outcome.engine_errors)} kept={len(outcome.candidates)} "
            f"cached={outcome.from_cache} elapsed={outcome.elapsed:.2f}s"
        )
        return text

    @staticmethod
    def _bool_cfg_value(value: Any, default: bool) -> bool:
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        text = str(value).strip().lower()
        if text in ("1", "true", "yes", "on", "是"):
            return True
        if text in ("0", "false", "no", "off", "否"):
            return False
        return default

    # ------------------------------------------------------------------ find
    async def _handle_find(self, event: Any, kwargs: dict[str, Any]) -> str:
        if event is None:
            return "找图失败：没有消息上下文"
        umo = self._event_umo(event)
        settings = self._make_settings(umo or None)
        query = str(kwargs.get("query") or "").strip()
        if not query:
            return "find_image 需要 query（图片搜索关键词）"
        default_count = self._int_cfg("find_default_count", 5, 1, 10)
        try:
            requested = int(kwargs.get("count") or default_count)
        except (TypeError, ValueError):
            requested = default_count
        count = max(1, min(requested, 10))
        orientation = str(kwargs.get("orientation") or "any").strip().lower()
        if orientation not in ("any", "landscape", "portrait", "square"):
            orientation = "any"
        service = SearchService(settings, logger)
        outcome = await service.find(query, count=count, orientation=orientation)
        self._register_results(umo, outcome.candidates)
        text = format_find(outcome, max_items=count)
        logger.info(
            f"[image_lookup] find done umo={umo} query={query[:60]!r} "
            f"engines={list(outcome.engine_counts)} errors={list(outcome.engine_errors)} "
            f"kept={len(outcome.candidates)} elapsed={outcome.elapsed:.2f}s"
        )
        return text

    # ------------------------------------------------------------------ send
    @staticmethod
    def _coerce_ids(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            items = re.split(r"[\s,;]+", value)
        elif isinstance(value, (list, tuple, set)):
            items = [str(item) for item in value]
        else:
            items = [str(value)]
        out: list[str] = []
        for item in items:
            text = str(item).strip()
            if text and text not in out:
                out.append(text)
        return out

    def _write_temp_image(self, data: bytes, result_id: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", result_id)[:40] or "img"
        path = self.temp_dir / f"{safe}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}.jpg"
        path.write_bytes(data)
        return str(path)

    def _cleanup_temp(self) -> None:
        try:
            cutoff = time.time() - TEMP_MAX_AGE_SECONDS
            for path in self.temp_dir.iterdir():
                try:
                    if path.is_file() and path.stat().st_mtime < cutoff:
                        path.unlink()
                except Exception:
                    continue
        except Exception:
            pass

    async def _handle_send(self, event: Any, kwargs: dict[str, Any]) -> str:
        if event is None:
            return "发图失败：没有消息上下文"
        umo = self._event_umo(event)
        print_ids = self._coerce_ids(kwargs.get("image_ids"))
        if not print_ids and kwargs.get("image_id"):
            print_ids = self._coerce_ids(kwargs.get("image_id"))
        if not print_ids:
            return "send_image 需要 image_ids（最近一次搜图结果里的编号，如 [\"img_3\"]）"
        settings = self._make_settings(umo or None)
        cap = self._int_cfg("max_send_images", 3, 1, MAX_SEND_HARD_LIMIT)
        wanted = print_ids[:cap]
        candidates: list[tuple[str, Candidate]] = []
        missing: list[str] = []
        for result_id in wanted:
            candidate = self._lookup_result(umo, result_id)
            if candidate is None:
                missing.append(result_id)
            else:
                candidates.append((result_id, candidate))
        if not candidates:
            labels = ", ".join(missing) if missing else ", ".join(wanted)
            return f"没有找到这些编号对应的图片（可能已过期或编号有误）：{labels}。请重新搜索后再发图。"
        self._cleanup_temp()
        sent: list[str] = []
        failed: list[str] = []
        components: list[Any] = []
        async with make_async_client(
            proxy=settings.proxy, timeout=15.0, follow_redirects=False
        ) as client:
            for result_id, candidate in candidates:
                urls: list[str] = []
                for url in (
                    candidate.image_url,
                    candidate.thumbnail_url,
                    candidate.meta.get("originurl") if isinstance(candidate.meta, dict) else "",
                ):
                    text = str(url or "").strip()
                    if text and text not in urls:
                        urls.append(text)
                raw: bytes | None = None
                last_error = ""
                for url in urls:
                    try:
                        raw = await download_image(
                            url,
                            max_bytes=settings.max_download_bytes,
                            allow_fake_ip=settings.allow_fake_ip,
                            referer=candidate.page_url,
                            timeout=15.0,
                            client=client,
                        )
                        break
                    except Exception as exc:
                        last_error = str(exc)
                        continue
                if not raw:
                    failed.append(f"{result_id}（{last_error or '没有可下载的图片地址'}）")
                    continue
                try:
                    prepared = await asyncio.to_thread(
                        prepare_image,
                        raw,
                        max_side=settings.image_max_edge,
                        jpeg_quality=settings.image_jpeg_quality,
                    )
                    file_path = self._write_temp_image(prepared.data, result_id)
                    components.append(Image.fromFileSystem(file_path))
                    sent.append(result_id)
                except Exception as exc:
                    failed.append(f"{result_id}（{type(exc).__name__}）")
        notes: list[str] = []
        if components:
            try:
                await event.send(MessageChain(chain=components))
            except Exception as exc:
                logger.warning(f"[image_lookup] send images failed: {type(exc).__name__}: {exc}")
                return f"下载到 {len(components)} 张图片，但发送到会话失败（{type(exc).__name__}）。"
            notes.append(f"已发送 {len(sent)} 张图片到当前会话：{', '.join(sent)}。")
        if missing:
            notes.append(f"未知或已过期编号：{', '.join(missing)}。")
        if failed:
            notes.append(f"未发送：{'；'.join(failed)}。")
        return " ".join(notes) if notes else "没有发送任何图片。"
