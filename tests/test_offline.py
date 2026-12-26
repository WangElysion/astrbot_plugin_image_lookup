#!/usr/bin/env python3
"""Offline tests for astrbot_plugin_image_lookup. No network or AstrBot needed."""
from __future__ import annotations

import html
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image

import cache as cache_mod
import engines
import formatting
import image_utils
from models import Candidate, SearchOutcome


def expect(condition, message=""):
    if not condition:
        raise AssertionError(message)


def _gradient(width=200, height=100):
    img = Image.new("RGB", (width, height))
    pixels = img.load()
    for y in range(height):
        for x in range(width):
            pixels[x, y] = (x % 256, (y * 3) % 256, (x + y) % 256)
    return img


def _png_bytes(img):
    import io

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def test_dhash_scale_stable():
    img = Image.new("RGB", (200, 100), (255, 255, 255))
    pixels = img.load()
    for y in range(100):
        for x in range(200):
            value = 255 if ((x // 20) + (y // 20)) % 2 == 0 else 0
            pixels[x, y] = (value, value // 2, 255 - value)
    a = image_utils.dhash_image(img)
    b = image_utils.dhash_image(img.resize((50, 25)))
    expect(image_utils.hamming_distance(a, b) <= 6, "resized image dHash drifted too far")
    other = image_utils.dhash_image(Image.new("RGB", (200, 100), (255, 255, 255)))
    expect(image_utils.hamming_distance(a, other) > 10, "different image hash too close")


def test_prepare_image():
    raw = _png_bytes(_gradient(1200, 600))
    prepared = image_utils.prepare_image(raw, max_side=800, jpeg_quality=85)
    expect(prepared.mime == "image/jpeg", "mime")
    expect(prepared.data[:3] == b"\xff\xd8\xff", "not jpeg")
    expect(prepared.width == 1200 and prepared.height == 600, "original size preserved")
    expect(len(prepared.content_sha256) == 64, "sha256")
    expect(prepared.dhash != 0, "dhash expected non-zero for gradient")
    expect(len(prepared.base64) > 10, "base64")


def test_deepseek_parser():
    payload = {
        "type": "text_to_image",
        "results": [
            {
                "title": "Tank photo",
                "url": "https://example.com/page",
                "snippet": "A tank",
                "summary": "Long summary",
                "site_name": "Example",
                "rerank_score": 2.5,
                "image": {
                    "originurl": "https://example.com/origin.jpg",
                    "url": "https://cdn.deepseek.example/temp.jpg",
                    "thumbnail_url": "https://cdn.deepseek.example/thumb.jpg",
                },
            }
        ],
    }
    items = engines.parse_deepseek_results(payload)
    expect(len(items) == 1, "count")
    expect(items[0].page_url == "https://example.com/page", "page")
    expect(items[0].image_url.endswith("temp.jpg"), "image url")
    expect(items[0].score == 2.5, "score")
    expect(items[0].source == "Example", "source")


def test_bing_parser():
    data = {
        "murl": "https://example.com/a.jpg",
        "turl": "https://example.com/t.jpg",
        "purl": "https://example.com/post",
        "t": "Example &amp; Title",
        "desc": "Desc",
    }
    tag = f'<a class="iusc" m="{html.escape(json.dumps(data), quote=True)}">'
    items = engines.parse_bing_images(tag, limit=5)
    expect(len(items) == 1, "bing count")
    expect(items[0].title == "Example &amp; Title", "title not decoded")
    expect(items[0].page_url == "https://example.com/post", "page")


def test_yandex_parser():
    state = {
        "initialState": {
            "cbirSites": {
                "sites": [
                    {
                        "url": "https://example.com/page",
                        "title": "Example",
                        "domain": "example.com",
                        "description": "Desc",
                        "originalImage": {"url": "https://example.com/img.jpg"},
                        "thumb": {"url": "https://example.com/thumb.jpg"},
                    }
                ]
            }
        }
    }
    page = (
        '<div id="ImagesApp-1" data-state="'
        + html.escape(json.dumps(state), quote=True)
        + '"></div>'
    )
    sites = engines.parse_yandex_sites(page)
    expect(sites is not None and len(sites) == 1, "sites")
    items = engines.yandex_candidates(sites, limit=5)
    expect(len(items) == 1, "candidates")
    expect(items[0].image_url == "https://example.com/img.jpg", "image")
    expect(items[0].thumbnail_url == "https://example.com/thumb.jpg", "thumb")


def test_iqdb_parser():
    page = """<table><tr>
    <td class='image'><a href='https://example.com/post'><img src='https://example.com/i.jpg'></a></td>
    <td class='service-icon'>Example</td><td>85.5% similarity</td></tr></table>"""
    items = engines.parse_iqdb_results(page, min_similarity=70)
    expect(len(items) == 1, "iqdb count")
    expect(items[0].similarity == 85.5, "similarity")
    expect(items[0].page_url == "https://example.com/post", "page")
    expect(len(engines.parse_iqdb_results(page, min_similarity=90)) == 0, "threshold")


def test_saucenao_parser():
    payload = {
        "results": [
            {
                "header": {"similarity": "92.5", "thumbnail": "https://example.com/t.jpg", "index_name": "Pixiv"},
                "data": {"title": "Art", "pixiv_id": 123, "member_name": "Author"},
            }
        ]
    }
    items = engines.parse_saucenao_results(payload)
    expect(len(items) == 1, "saucenao count")
    expect(items[0].page_url == "https://www.pixiv.net/artworks/123", "page")
    expect("Author" in items[0].snippet, "author")


def test_google_parsers():
    lens = {
        "visual_matches": [
            {
                "title": "Match",
                "link": "https://example.com/page",
                "image": "https://example.com/i.jpg",
                "thumbnail": "https://example.com/t.jpg",
                "source": "Example",
            }
        ]
    }
    items = engines.parse_google_lens_results(lens)
    expect(len(items) == 1 and items[0].engine == "google_lens", "lens")
    images = {
        "images_results": [
            {
                "title": "Pic",
                "link": "https://example.com/page",
                "original": "https://example.com/o.jpg",
                "thumbnail": "https://example.com/t.jpg",
                "original_width": 1920,
                "original_height": 1080,
                "source": "example.com",
            }
        ]
    }
    items = engines.parse_google_images_results(images)
    expect(len(items) == 1 and items[0].width == 1920, "google images")


def test_formatting():
    candidate = Candidate(
        engine="deepseek",
        title="Example",
        page_url="https://example.com/page",
        image_url="https://example.com/i.jpg",
        match="same",
        hash_distance=2,
        result_id="img_1",
    )
    outcome = SearchOutcome(
        candidates=[candidate],
        engine_counts={"deepseek": 1},
        engine_errors={"yandex": "超时"},
        elapsed=1.2,
    )
    text = formatting.format_reverse(outcome)
    expect("[img_1]" in text and "指纹一致" in text, "reverse format")
    expect("send_image" in text and "超时" in text, "guidance")
    find_text = formatting.format_find(outcome)
    expect("[img_1]" in find_text and "send_image" in find_text, "find format")
    expect("不会直接发送" not in find_text, "unexpected wording")


def test_cache_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        store = cache_mod.ReverseCache(Path(tmp) / "cache.sqlite", ttl_seconds=3600)
        expect(store.get("missing") is None, "missing")
        store.set("k", {"candidates": [{"engine": "x"}]})
        expect(store.get("k")["candidates"][0]["engine"] == "x", "roundtrip")
        store.set_ttl(0)
        expect(store.get("k") is None, "ttl zero disables reads")
        store.close()


def test_candidate_cache_dict():
    c = Candidate(engine="x", title="t", meta={"a": 1}, result_id="img_9")
    payload = c.cache_dict()
    expect("result_id" not in payload, "result_id leaked")
    restored = Candidate.from_cache_dict(payload)
    expect(restored.engine == "x" and restored.meta == {"a": 1}, "restore")
    expect(Candidate.from_cache_dict({"engine": "x", "bad_field": 1}).engine == "x", "unknown field")


def test_prepare_invalid_image():
    try:
        image_utils.prepare_image(b"not an image")
    except image_utils.ImageInputError:
        pass
    else:
        raise AssertionError("invalid image should raise")


def main():
    tests = [(name, value) for name, value in globals().items() if name.startswith("test_") and callable(value)]
    passed = 0
    failed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print("PASS", name)
        except Exception as exc:
            failed += 1
            print("FAIL", name, type(exc).__name__, exc)
    print(f"{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
