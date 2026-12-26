"""Human-readable tool-result formatting for the LLM."""
from __future__ import annotations

import re
from typing import Any

try:
    from .models import Candidate, SearchOutcome
except ImportError:
    from models import Candidate, SearchOutcome

_MATCH_LABELS = {
    "same": "指纹一致（同一张图）",
    "similar": "指纹相似（疑似相似图）",
    "different": "指纹不符",
    "unverified": "未做指纹比对",
}


def _short(value: Any, limit: int = 160) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) > limit:
        return text[: limit - 1] + "…"
    return text


def engine_summary(outcome: SearchOutcome) -> str:
    parts: list[str] = []
    for name, count in outcome.engine_counts.items():
        parts.append(f"{name} {count} 条")
    for name, error in outcome.engine_errors.items():
        parts.append(f"{name} 失败（{_short(error, 70)}）")
    return "；".join(parts) if parts else "无可用引擎"


def format_reverse(
    outcome: SearchOutcome,
    *,
    same_threshold: int = 8,
    similar_threshold: int = 20,
    max_items: int = 12,
) -> str:
    lines: list[str] = []
    header = "以图搜图结果" + ("（缓存命中）" if outcome.from_cache else f"（{outcome.elapsed:.1f}s）")
    lines.append(header)
    lines.append(f"引擎：{engine_summary(outcome)}")
    candidates = outcome.candidates or []
    if not candidates:
        lines.append("没有找到可用候选。")
        lines.append("可以换一张更清晰、更大的图，或稍后重试；缺 Key/被限流的引擎看上面的失败原因。")
        return "\n".join(lines)
    counts = {"same": 0, "similar": 0, "different": 0, "unverified": 0}
    for candidate in candidates:
        counts[candidate.match if candidate.match in counts else "unverified"] += 1
    lines.append(
        f"指纹判定（列出的候选）：同一张 {counts['same']}，相似 {counts['similar']}，"
        f"不符 {counts['different']}，未验证 {counts['unverified']}"
        f"（dHash 距离 ≤{same_threshold} 视为同一张，≤{similar_threshold} 视为相似）。"
    )
    lines.append(
        "注意：指纹一致只说明候选图与原图非常接近，不等于一定是原帖或原作者；请结合来源页判断，并如实说明不确定性。"
    )
    shown = candidates[:max_items]
    for index, candidate in enumerate(shown, 1):
        label = _MATCH_LABELS.get(candidate.match, candidate.match or "未知")
        if candidate.hash_distance is not None:
            label += f"，距离 {candidate.hash_distance}"
        if candidate.similarity is not None:
            label += f"，引擎相似度 {candidate.similarity:g}%"
        result_id = candidate.result_id or "?"
        title = _short(candidate.title, 120) or "（无标题）"
        lines.append(
            f"{index}. [{result_id}] {candidate.engine} | {label} | {title}"
        )
        if candidate.page_url:
            lines.append(f"   来源页：{_short(candidate.page_url, 320)}")
        if candidate.snippet:
            lines.append(f"   摘要：{_short(candidate.snippet, 120)}")
        if candidate.meta.get("verify_error"):
            lines.append(f"   指纹比对失败：{_short(candidate.meta.get('verify_error'), 80)}")
    if len(candidates) > len(shown):
        lines.append(f"另有 {len(candidates) - len(shown)} 条候选未列出。")
    lines.append(
        "如果用户想看看某张候选图，调用 send_image(image_ids=[“...”])；只核对来源或信息时不要发图。"
    )
    text = "\n".join(lines)
    return text[:9000]


def format_find(
    outcome: SearchOutcome,
    *,
    max_items: int = 10,
) -> str:
    lines: list[str] = []
    lines.append(f"按描述找图结果（{outcome.elapsed:.1f}s）")
    lines.append(f"引擎：{engine_summary(outcome)}")
    candidates = outcome.candidates or []
    if not candidates:
        lines.append("没有找到可用的图片候选。")
        lines.append("可以换更短、更具体的搜索词再试。")
        return "\n".join(lines)
    for index, candidate in enumerate(candidates[:max_items], 1):
        result_id = candidate.result_id or "?"
        title = _short(candidate.title, 120) or "（无标题）"
        lines.append(f"{index}. [{result_id}] {candidate.engine} | {title}")
        if candidate.page_url:
            lines.append(f"   来源页：{_short(candidate.page_url, 320)}")
        if candidate.snippet:
            lines.append(f"   摘要：{_short(candidate.snippet, 120)}")
        if candidate.width and candidate.height:
            lines.append(f"   尺寸：{candidate.width}x{candidate.height}")
    lines.append(
        "以上只是搜索候选，未逐张验证内容是否准确。需要把图片发给用户时，调用 send_image(image_ids=[“...”])；"
        "如果用户只是想确认某个东西长什么样、核实信息或补充线索，不要发图，直接根据标题和来源回答。"
    )
    text = "\n".join(lines)
    return text[:9000]
