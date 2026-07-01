from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_BASE_URL = "https://app.nz"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 app-comfy/0.1"
)

ENDPOINTS = {
    "chat": "/v1/chat/completions",
    "image": "/v1/images/generations",
    "video": "/v1/videos/generations",
    "video_edit": "/v1/videos/edits",
    "video_extension": "/v1/videos/extensions",
    "music": "/v1/music/generations",
    "3d": "/v1/3d/generations",
    "speech": "/v1/audio/speech",
    "transcription": "/v1/audio/transcriptions",
    "embeddings": "/v1/embeddings",
}

MEDIA_EXTENSIONS = {
    "image": (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"),
    "audio": (".mp3", ".wav", ".ogg", ".opus", ".flac", ".aac", ".m4a"),
    "video": (".mp4", ".webm", ".mov", ".mkv", ".avi"),
    "3d": (".glb", ".gltf", ".obj", ".fbx", ".stl", ".ply", ".usdz"),
}

CONTENT_TYPE_EXTENSIONS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/flac": ".flac",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "model/gltf-binary": ".glb",
    "model/gltf+json": ".gltf",
    "application/octet-stream": ".bin",
}


class AppNZError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, body: bytes | None = None):
        self.status = status
        self.body = body or b""
        super().__init__(message)


def normalize_base_url(base_url: str | None) -> str:
    value = (base_url or DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
    return value.rstrip("/")


def endpoint_path(endpoint: str, custom_path: str = "") -> str:
    endpoint = (endpoint or "").strip()
    if endpoint == "custom":
        path = (custom_path or "").strip()
        if not path:
            raise AppNZError("custom_path is required when endpoint is custom")
        return path if path.startswith("/") else "/" + path
    if endpoint not in ENDPOINTS:
        raise AppNZError(f"unknown endpoint: {endpoint}")
    return ENDPOINTS[endpoint]


def api_key(explicit: str = "") -> str:
    explicit = (explicit or "").strip()
    if explicit:
        return explicit
    for name in ("APP_API_KEY", "APPNZ_API_KEY", "OPENPATHS_API_KEY"):
        value = os.getenv(name, "").strip()
        if value:
            return value
    raise AppNZError("Set APP_API_KEY, APPNZ_API_KEY, or pass api_key on the node")


def parse_json_object(raw: str, field_name: str = "params_json") -> dict[str, Any]:
    raw = (raw or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AppNZError(f"{field_name} is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise AppNZError(f"{field_name} must be a JSON object")
    return parsed


def compact_body(body: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in body.items() if v is not None and v != ""}


def merge_params(defaults: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    body = compact_body(dict(defaults))
    body.update(params)
    return compact_body(body)


def json_dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)


def request(
    base_url: str,
    path: str,
    *,
    method: str = "POST",
    key: str = "",
    body: Any = None,
    raw_body: bytes | None = None,
    content_type: str = "application/json",
    timeout: int = 300,
    auth: bool = True,
) -> tuple[int, str, bytes, dict[str, str]]:
    url = normalize_base_url(base_url) + path
    data: bytes | None = None
    if raw_body is not None:
        data = raw_body
    elif body is not None:
        data = json.dumps(body).encode("utf-8")

    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("User-Agent", os.getenv("APPNZ_USER_AGENT", DEFAULT_USER_AGENT))
    req.add_header("Accept", "application/json, audio/*, image/*, video/*, model/*, */*")
    if data is not None and content_type:
        req.add_header("Content-Type", content_type)
    if auth:
        req.add_header("Authorization", "Bearer " + api_key(key))

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, resp.headers.get("Content-Type", ""), resp.read(), headers
    except urllib.error.HTTPError as exc:
        payload = exc.read()
        detail = payload.decode("utf-8", errors="replace")[:2000]
        raise AppNZError(f"app.nz returned HTTP {exc.code}: {detail}", exc.code, payload) from exc
    except urllib.error.URLError as exc:
        raise AppNZError(f"app.nz request failed: {exc}") from exc


def request_json(
    base_url: str,
    path: str,
    *,
    method: str = "POST",
    key: str = "",
    body: Any = None,
    timeout: int = 300,
) -> dict[str, Any]:
    _, content_type, payload, _ = request(base_url, path, method=method, key=key, body=body, timeout=timeout)
    parsed = response_json(content_type, payload)
    if not isinstance(parsed, dict):
        raise AppNZError("app.nz returned JSON, but not a JSON object")
    return parsed


def response_json(content_type: str, payload: bytes) -> Any:
    text = payload.decode("utf-8", errors="replace")
    if "json" not in (content_type or "").lower() and not text.strip().startswith(("{", "[")):
        raise AppNZError(f"expected JSON response, got {content_type or 'unknown content type'}")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise AppNZError(f"response is not valid JSON: {exc}") from exc


def list_models(base_url: str, key: str = "", provider: str = "", query: str = "", timeout: int = 60) -> dict[str, Any]:
    params = {}
    if provider.strip():
        params["provider"] = provider.strip()
    if query.strip():
        params["q"] = query.strip()
    suffix = "?" + urllib.parse.urlencode(params) if params else ""
    return request_json(base_url, "/api/gateway/models" + suffix, method="GET", key=key, timeout=timeout)


def first_chat_text(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                content = message["content"]
                if content:
                    return content
                reasoning = message.get("reasoning_content")
                if isinstance(reasoning, str):
                    return reasoning
            if isinstance(first.get("text"), str):
                return first["text"]
    if isinstance(data.get("text"), str):
        return data["text"]
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    return ""


def media_url_candidates(data: Any, media_kind: str | None = None) -> list[str]:
    extensions: tuple[str, ...]
    if media_kind in MEDIA_EXTENSIONS:
        extensions = MEDIA_EXTENSIONS[media_kind]
    else:
        extensions = tuple(ext for group in MEDIA_EXTENSIONS.values() for ext in group)

    urls: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for key in (
                "url",
                "audio_url",
                "video_url",
                "image_url",
                "file_url",
                "model_url",
                "mesh_url",
                "download_url",
            ):
                found = value.get(key)
                if isinstance(found, str):
                    consider(found)
            for nested in value.values():
                walk(nested)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str):
            consider(value)

    def consider(value: str) -> None:
        candidate = value.strip()
        lower = candidate.lower().split("?", 1)[0]
        if candidate.startswith("data:"):
            urls.append(candidate)
            return
        if not (candidate.startswith("http://") or candidate.startswith("https://")):
            return
        if lower.endswith(extensions):
            urls.append(candidate)

    walk(data)
    seen = set()
    unique = []
    for url in urls:
        if url not in seen:
            seen.add(url)
            unique.append(url)
    return unique


def first_b64_json(data: Any) -> str:
    if isinstance(data, dict):
        value = data.get("b64_json")
        if isinstance(value, str) and value.strip():
            return value.strip()
        for nested in data.values():
            found = first_b64_json(nested)
            if found:
                return found
    if isinstance(data, list):
        for item in data:
            found = first_b64_json(item)
            if found:
                return found
    return ""


def data_uri_to_bytes(uri: str) -> tuple[bytes, str]:
    match = re.match(r"^data:([^;,]+)?(;base64)?,(.*)$", uri, re.DOTALL)
    if not match:
        raise AppNZError("invalid data URI")
    mime = match.group(1) or "application/octet-stream"
    is_b64 = bool(match.group(2))
    payload = match.group(3)
    if is_b64:
        return base64.b64decode(payload), mime
    return urllib.parse.unquote_to_bytes(payload), mime


def extension_for(content_type: str = "", url: str = "", fallback: str = ".bin") -> str:
    media_type = (content_type or "").split(";", 1)[0].strip().lower()
    if media_type in CONTENT_TYPE_EXTENSIONS:
        return CONTENT_TYPE_EXTENSIONS[media_type]
    guessed = mimetypes.guess_extension(media_type) if media_type else None
    if guessed:
        return guessed
    path = urllib.parse.urlparse(url).path
    ext = Path(path).suffix
    if ext:
        return ext
    return fallback


def output_path(directory: str | Path, prefix: str, suffix: str) -> Path:
    safe_prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", prefix).strip("._") or "appnz"
    suffix = suffix if suffix.startswith(".") else "." + suffix
    Path(directory).mkdir(parents=True, exist_ok=True)
    return Path(directory) / f"{safe_prefix}_{int(time.time() * 1000)}{suffix}"


def save_bytes(data: bytes, directory: str | Path, prefix: str, suffix: str) -> str:
    path = output_path(directory, prefix, suffix)
    path.write_bytes(data)
    return str(path)


def download_url(url: str, directory: str | Path, prefix: str, timeout: int = 300) -> str:
    req = urllib.request.Request(url, method="GET")
    req.add_header("User-Agent", os.getenv("APPNZ_USER_AGENT", DEFAULT_USER_AGENT))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        content_type = resp.headers.get("Content-Type", "")
        payload = resp.read()
    return save_bytes(payload, directory, prefix, extension_for(content_type, url))
