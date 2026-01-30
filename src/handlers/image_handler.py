"""Image handling utilities for Slack bot."""

import base64
import time
import requests
from io import BytesIO
from typing import Optional

try:
    from PIL import Image
except ImportError:
    Image = None

from src.config import SLACK_BOT_TOKEN, OLLAMA_BASE_URL, MAX_IMAGE_BYTES, MAX_INLINE_IMAGES


# Vision capability cache
_vision_cache: dict[str, tuple[float, bool]] = {}


def _is_vision_model(model: str, cache_ttl: int = 3600) -> bool:
    """Check once per TTL whether the configured model can handle images.

    We rely on Ollama's /api/show metadata. The result is cached to avoid
    extra calls on every message.
    """
    now = time.time()
    cached = _vision_cache.get(model)
    if cached and now - cached[0] < cache_ttl:
        return cached[1]

    is_vision = False
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/show", json={"name": model}, timeout=10
        )
        resp.raise_for_status()
        data = resp.json() or {}
        details = data.get("details", {}) or {}
        model_info = data.get("model_info", {}) or {}

        def _caps_from(value) -> set[str]:
            if isinstance(value, str):
                return {value.lower()}
            try:
                return {str(v).lower() for v in value}
            except TypeError:
                return set()

        capabilities: set[str] = set()
        capabilities |= _caps_from(details.get("capabilities"))
        capabilities |= _caps_from(data.get("capabilities"))
        capabilities |= _caps_from(model_info.get("capabilities"))
        if "vision" in capabilities:
            is_vision = True

        # Some models expose modality info instead of family names
        modality = model_info.get("modalities") or model_info.get("modality")
        if isinstance(modality, str):
            modality = [modality]
        if isinstance(modality, (list, tuple)):
            for m in modality:
                if str(m).lower() in {"vision", "image", "images", "multimodal"}:
                    is_vision = True
                    break

        # Some providers set an explicit boolean flag
        if details.get("vision") is True:
            is_vision = True
    except Exception:
        # Fail closed: if metadata can't be fetched, assume non-vision
        is_vision = False

    _vision_cache[model] = (now, is_vision)
    return is_vision


def _extract_image_urls(messages: list[dict], max_images: int = MAX_INLINE_IMAGES) -> list[str]:
    """Collect recent image URLs from Slack messages, newest first."""
    urls: list[str] = []
    seen: set[str] = set()

    # Newest messages last in list? fetch_thread_messages sorts oldest->newest.
    # We iterate reversed to prefer the latest attachments.
    for m in reversed(messages):
        for f in m.get("files", []) or []:
            mime = (f.get("mimetype") or "").lower()
            if not mime.startswith("image/"):
                continue
            url = f.get("url_private_download") or f.get("url_private")
            if not url or url in seen:
                continue
            urls.append(url)
            seen.add(url)
            if len(urls) >= max_images:
                return urls
    return urls


def _download_slack_image_as_data_url(url: str) -> Optional[str]:
    """Slack画像を取得し、Ollamaが扱えるデータURL（base64）で返す。

    可能な限り PNG/JPEG に整形して返す。サイズ超過や取得失敗時は None。
    """
    headers = {"Authorization": f"Bearer {SLACK_BOT_TOKEN}"}
    try:
        with requests.get(url, headers=headers, timeout=20, stream=True) as r:
            r.raise_for_status()
            content_type = (r.headers.get("Content-Type") or "image/png").lower()
            buf = bytearray()
            for chunk in r.iter_content(chunk_size=65536):
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > MAX_IMAGE_BYTES:
                    # 元画像が大きすぎる
                    return None

            raw = bytes(buf)

            # Ollamaは PNG/JPEG を推奨。WebP/GIF/HEIC 等は PNG に変換する。
            if content_type in {"image/png", "image/jpeg", "image/jpg"}:
                data_b64 = base64.b64encode(raw).decode("ascii")
                safe_ct = "image/png" if content_type == "image/png" else "image/jpeg"
                return f"data:{safe_ct};base64,{data_b64}"

            # Pillowが無ければ、そのまま渡してサーバ側で失敗した場合はスキップ
            if Image is None:
                try:
                    data_b64 = base64.b64encode(raw).decode("ascii")
                    return f"data:{content_type};base64,{data_b64}"
                except Exception:
                    return None

            # 変換処理（先頭フレームをPNG/JPEGへ）
            try:
                with Image.open(BytesIO(raw)) as im:
                    # アニメーションがあっても先頭フレームのみ使用
                    if getattr(im, "is_animated", False):
                        im.seek(0)

                    # カラーモードを安全側に統一
                    if im.mode not in ("RGB", "RGBA"):
                        im = im.convert("RGB")

                    # サイズが極端に大きい場合は縮小（最大辺2048）
                    max_side = 2048
                    w, h = im.size
                    if max(w, h) > max_side:
                        scale = max_side / float(max(w, h))
                        im = im.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

                    # まずPNGで試す
                    out = BytesIO()
                    im.save(out, format="PNG", optimize=True)
                    out_bytes = out.getvalue()
                    out_ct = "image/png"

                    # まだ大きければJPEGで再試行
                    if len(out_bytes) > MAX_IMAGE_BYTES:
                        out = BytesIO()
                        im.convert("RGB").save(out, format="JPEG", quality=85, optimize=True)
                        out_bytes = out.getvalue()
                        out_ct = "image/jpeg"

                    if len(out_bytes) > MAX_IMAGE_BYTES:
                        # それでも大きい場合は諦める
                        return None

                    data_b64 = base64.b64encode(out_bytes).decode("ascii")
                    return f"data:{out_ct};base64,{data_b64}"
            except Exception:
                return None
    except Exception:
        return None


def prepare_image_payload(messages: list[dict]) -> list[str]:
    """Fetch up to N images from messages and return data URLs."""
    urls = _extract_image_urls(messages)
    data_urls: list[str] = []
    for url in urls:
        data_url = _download_slack_image_as_data_url(url)
        if data_url:
            data_urls.append(data_url)
    return data_urls


def message_has_image_files(message: dict) -> bool:
    """Check if a message has any image files."""
    for f in message.get("files", []) or []:
        mime = (f.get("mimetype") or "").lower()
        if mime.startswith("image/"):
            return True
    return False
