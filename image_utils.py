"""Image preparation and perceptual fingerprints for image lookup."""
from __future__ import annotations

import hashlib
import io
from typing import Any

try:
    from .models import ImageInputError, PreparedImage
except ImportError:
    from models import ImageInputError, PreparedImage

_HASH_SIZE = 8


def _pil():
    try:
        from PIL import Image, ImageOps
    except Exception as exc:  # pragma: no cover - depends on host environment
        raise ImageInputError("缺少 Pillow，无法处理图片") from exc
    return Image, ImageOps


def _resampling(name: str):
    Image, _ = _pil()
    resampling = getattr(Image, "Resampling", Image)
    return getattr(resampling, name)


def _white_background(Image: Any, img: Any) -> Any:
    """Flatten transparency onto white and convert to RGB."""
    if img.mode == "P":
        img = img.convert("RGBA")
    if img.mode in ("RGBA", "LA"):
        rgba = img.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.split()[-1])
        return canvas
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def dhash_image(img: Any) -> int:
    """Return a 64-bit difference hash for an open Pillow image."""
    small = img.convert("L").resize(
        (_HASH_SIZE + 1, _HASH_SIZE), _resampling("LANCZOS")
    )
    pixels = small.tobytes()
    value = 0
    width = _HASH_SIZE + 1
    for row in range(_HASH_SIZE):
        base = row * width
        for col in range(_HASH_SIZE):
            left = pixels[base + col]
            right = pixels[base + col + 1]
            value = (value << 1) | (1 if left > right else 0)
    return value


def dhash_bytes(raw: bytes) -> int:
    """Compute a dHash from encoded image bytes."""
    Image, ImageOps = _pil()
    with Image.open(io.BytesIO(raw)) as src:
        src.seek(0)
        img = ImageOps.exif_transpose(src)
        img.load()
        return dhash_image(img)


def hamming_distance(a: int, b: int) -> int:
    return int(a ^ b).bit_count()


def classify_distance(
    distance: int | None, same_threshold: int, similar_threshold: int
) -> str:
    if distance is None:
        return "unverified"
    if distance <= same_threshold:
        return "same"
    if distance <= similar_threshold:
        return "similar"
    return "different"


def _jpeg_bytes(img: Any, quality: int) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality, optimize=True)
    return buffer.getvalue()


def prepare_image(
    raw: bytes,
    *,
    max_side: int = 1600,
    jpeg_quality: int = 88,
    max_bytes: int | None = None,
) -> PreparedImage:
    """Decode, fingerprint, and normalize an image to JPEG bytes."""
    if not raw:
        raise ImageInputError("图片内容为空")
    Image, ImageOps = _pil()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        with Image.open(io.BytesIO(raw)) as src:
            src.seek(0)
            src.load()
            img = ImageOps.exif_transpose(src)
            img.load()
            width, height = img.size
            if width < 1 or height < 1:
                raise ImageInputError("图片尺寸无效")
            fingerprint = dhash_image(img)
            max_side = max(256, min(int(max_side), 4096))
            rgb = _white_background(Image, img)
            if max(rgb.size) > max_side:
                ratio = max_side / float(max(rgb.size))
                rgb = rgb.resize(
                    (max(1, int(rgb.width * ratio)), max(1, int(rgb.height * ratio))),
                    _resampling("LANCZOS"),
                )
            base_quality = max(40, min(int(jpeg_quality), 95))
            out = b""
            for quality in dict.fromkeys((base_quality, 80, 70, 60, 50)):
                out = _jpeg_bytes(rgb, quality)
                if max_bytes is None or len(out) <= max_bytes:
                    break
            if max_bytes is not None and len(out) > max_bytes:
                raise ImageInputError("图片压缩后仍超过大小限制")
    except ImageInputError:
        raise
    except Exception as exc:
        raise ImageInputError(f"无法读取图片：{exc}") from exc
    return PreparedImage(
        data=out,
        mime="image/jpeg",
        filename="image.jpg",
        width=width,
        height=height,
        dhash=fingerprint,
        content_sha256=digest,
    )


def shrink_jpeg(raw: bytes, limit_bytes: int, max_side: int = 1600) -> bytes:
    """Re-encode an image until its JPEG fits under limit_bytes, or return b""."""
    if not raw or limit_bytes <= 0:
        return b""
    try:
        Image, ImageOps = _pil()
        with Image.open(io.BytesIO(raw)) as src:
            src.seek(0)
            src.load()
            img = ImageOps.exif_transpose(src)
            img.load()
            rgb = _white_background(Image, img)
            for side in dict.fromkeys((max_side, 1200, 1000, 800, 640, 480)):
                work = rgb
                if max(work.size) > side:
                    ratio = side / float(max(work.size))
                    work = work.resize(
                        (max(1, int(work.width * ratio)), max(1, int(work.height * ratio))),
                        _resampling("LANCZOS"),
                    )
                for quality in (88, 80, 72, 64, 56, 48):
                    data = _jpeg_bytes(work, quality)
                    if len(data) <= limit_bytes:
                        return data
    except Exception:
        return b""
    return b""
