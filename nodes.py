from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

from . import appnz_client as client


def _output_dir() -> str:
    try:
        import folder_paths  # type: ignore

        return folder_paths.get_output_directory()
    except Exception:
        path = Path(__file__).parent / "output"
        path.mkdir(parents=True, exist_ok=True)
        return str(path)


def _api_key_value(api_key: str = "") -> str:
    return (api_key or "").strip()


def _params(params_json: str) -> dict[str, Any]:
    return client.parse_json_object(params_json)


def _image_to_data_uri(image: Any) -> str:
    if image is None:
        return ""
    import numpy as np
    from PIL import Image

    frame = image
    if hasattr(frame, "detach"):
        frame = frame.detach().cpu().numpy()
    if getattr(frame, "ndim", 0) == 4:
        frame = frame[0]
    arr = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _image_tensor_from_bytes(data: bytes):
    import numpy as np
    import torch
    from PIL import Image

    img = Image.open(io.BytesIO(data)).convert("RGB")
    arr = np.asarray(img).astype("float32") / 255.0
    return torch.from_numpy(arr)[None,]


def _media_from_json(data: dict[str, Any], media_kind: str, prefix: str, timeout: int) -> tuple[str, str]:
    directory = _output_dir()

    b64 = client.first_b64_json(data)
    if b64 and media_kind == "image":
        payload = base64.b64decode(b64)
        return client.save_bytes(payload, directory, prefix, ".png"), ""

    raw_audio = _first_string_key(data, "audio")
    if raw_audio and media_kind == "audio":
        try:
            payload = base64.b64decode(raw_audio)
            return client.save_bytes(payload, directory, prefix, ".mp3"), ""
        except Exception:
            pass

    urls = client.media_url_candidates(data, media_kind)
    if not urls:
        return "", ""
    first = urls[0]
    if first.startswith("data:"):
        payload, mime = client.data_uri_to_bytes(first)
        return client.save_bytes(payload, directory, prefix, client.extension_for(mime)), ""
    return client.download_url(first, directory, prefix, timeout), first


def _first_string_key(data: Any, key: str) -> str:
    if isinstance(data, dict):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        for nested in data.values():
            found = _first_string_key(nested, key)
            if found:
                return found
    if isinstance(data, list):
        for item in data:
            found = _first_string_key(item, key)
            if found:
                return found
    return ""


def _body_for_endpoint(endpoint: str, model: str, prompt: str, params: dict[str, Any], image: Any = None) -> dict[str, Any]:
    image_data_uri = _image_to_data_uri(image) if image is not None else ""

    if endpoint == "chat":
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
        }
    elif endpoint == "speech":
        body = {"model": model, "input": prompt}
    elif endpoint == "embeddings":
        body = {"model": model, "input": prompt}
    else:
        body = {"model": model, "prompt": prompt}

    if image_data_uri and endpoint in {"image", "video", "video_edit", "video_extension", "3d", "custom"}:
        body.setdefault("image_url", image_data_uri)
    return client.merge_params(body, params)


class AppNZModels:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_url": ("STRING", {"default": client.DEFAULT_BASE_URL}),
                "provider": ("STRING", {"default": ""}),
                "query": ("STRING", {"default": ""}),
                "modality": (
                    ["all", "chat", "image", "video", "speech", "transcription", "3d", "music", "embeddings", "forecast"],
                ),
                "timeout": ("INT", {"default": 60, "min": 1, "max": 600, "step": 1}),
                "api_key": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("models_json", "model_ids")
    FUNCTION = "run"
    CATEGORY = "app.nz"

    def run(self, base_url: str, provider: str, query: str, modality: str, timeout: int, api_key: str):
        data = client.list_models(base_url, _api_key_value(api_key), provider, query, timeout)
        models = data.get("models", [])
        if modality and modality != "all":
            models = [m for m in models if isinstance(m, dict) and m.get("modality") == modality]
            data = dict(data)
            data["models"] = models
            data["total"] = len(models)
        ids = [m.get("id", "") for m in models if isinstance(m, dict) and m.get("id")]
        return (client.json_dumps(data), "\n".join(ids))


class AppNZRawRequest:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_url": ("STRING", {"default": client.DEFAULT_BASE_URL}),
                "endpoint": (
                    [
                        "chat",
                        "image",
                        "video",
                        "video_edit",
                        "video_extension",
                        "music",
                        "3d",
                        "speech",
                        "transcription",
                        "embeddings",
                        "custom",
                    ],
                ),
                "custom_path": ("STRING", {"default": ""}),
                "model": ("STRING", {"default": "app/auto"}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "params_json": ("STRING", {"default": "{}", "multiline": True}),
                "timeout": ("INT", {"default": 300, "min": 1, "max": 1200, "step": 1}),
                "api_key": ("STRING", {"default": ""}),
            },
            "optional": {
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("response_json", "media_path", "text")
    FUNCTION = "run"
    CATEGORY = "app.nz"

    def run(
        self,
        base_url: str,
        endpoint: str,
        custom_path: str,
        model: str,
        prompt: str,
        params_json: str,
        timeout: int,
        api_key: str,
        image=None,
    ):
        params = _params(params_json)
        path = client.endpoint_path(endpoint, custom_path)

        if endpoint == "speech":
            body = _body_for_endpoint(endpoint, model, prompt, params, image)
            _, content_type, payload, _ = client.request(
                base_url, path, key=_api_key_value(api_key), body=body, timeout=timeout
            )
            if "json" in (content_type or "").lower():
                data = client.response_json(content_type, payload)
                media_path, _ = _media_from_json(data, "audio", "appnz_speech", timeout)
                return (client.json_dumps(data), media_path, "")
            suffix = client.extension_for(content_type, fallback=".mp3")
            media_path = client.save_bytes(payload, _output_dir(), "appnz_speech", suffix)
            return (client.json_dumps({"content_type": content_type, "path": media_path}), media_path, "")

        if endpoint == "transcription":
            file_path = str(params.pop("file_path", "")).strip()
            if not file_path:
                raise client.AppNZError("transcription raw requests require params_json.file_path")
            content_type = str(params.pop("content_type", "")).strip() or "audio/webm"
            query = {}
            for key_name in ("language", "prompt"):
                if key_name in params:
                    query[key_name] = str(params.pop(key_name))
            suffix = "?" + client.urllib.parse.urlencode(query) if query else ""
            payload = Path(file_path).read_bytes()
            _, ctype, response, _ = client.request(
                base_url,
                path + suffix,
                key=_api_key_value(api_key),
                raw_body=payload,
                content_type=content_type,
                timeout=timeout,
            )
            data = client.response_json(ctype, response)
            return (client.json_dumps(data), "", _first_string_key(data, "text"))

        body = _body_for_endpoint(endpoint, model, prompt, params, image)
        data = client.request_json(base_url, path, key=_api_key_value(api_key), body=body, timeout=timeout)
        media_kind = {"image": "image", "video": "video", "video_edit": "video", "video_extension": "video", "music": "audio", "3d": "3d"}.get(endpoint)
        media_path, _ = _media_from_json(data, media_kind, "appnz_media", timeout) if media_kind else ("", "")
        return (client.json_dumps(data), media_path, client.first_chat_text(data))


class AppNZChat:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_url": ("STRING", {"default": client.DEFAULT_BASE_URL}),
                "model": ("STRING", {"default": "app/auto"}),
                "system": ("STRING", {"default": "", "multiline": True}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "params_json": ("STRING", {"default": "{}", "multiline": True}),
                "timeout": ("INT", {"default": 300, "min": 1, "max": 1200, "step": 1}),
                "api_key": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "response_json")
    FUNCTION = "run"
    CATEGORY = "app.nz"

    def run(self, base_url: str, model: str, system: str, prompt: str, params_json: str, timeout: int, api_key: str):
        params = _params(params_json)
        messages = []
        if system.strip():
            messages.append({"role": "system", "content": system.strip()})
        messages.append({"role": "user", "content": prompt})
        body = client.merge_params({"model": model, "messages": messages}, params)
        data = client.request_json(base_url, client.ENDPOINTS["chat"], key=_api_key_value(api_key), body=body, timeout=timeout)
        return (client.first_chat_text(data), client.json_dumps(data))


class AppNZImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_url": ("STRING", {"default": client.DEFAULT_BASE_URL}),
                "model": ("STRING", {"default": "app/auto-image"}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "size": (["auto", "1024x1024", "1024x1792", "1792x1024", "768x1344", "1344x768"],),
                "n": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
                "params_json": ("STRING", {"default": "{}", "multiline": True}),
                "timeout": ("INT", {"default": 300, "min": 1, "max": 1200, "step": 1}),
                "api_key": ("STRING", {"default": ""}),
            },
            "optional": {
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "image_path", "response_json")
    FUNCTION = "run"
    CATEGORY = "app.nz"

    def run(self, base_url: str, model: str, prompt: str, size: str, n: int, params_json: str, timeout: int, api_key: str, image=None):
        params = _params(params_json)
        defaults: dict[str, Any] = {"model": model, "prompt": prompt, "n": n}
        if size != "auto":
            defaults["size"] = size
        body = _body_for_endpoint("image", model, prompt, client.merge_params(defaults, params), image)
        data = client.request_json(base_url, client.ENDPOINTS["image"], key=_api_key_value(api_key), body=body, timeout=timeout)

        b64 = client.first_b64_json(data)
        if b64:
            payload = base64.b64decode(b64)
            path = client.save_bytes(payload, _output_dir(), "appnz_image", ".png")
            return (_image_tensor_from_bytes(payload), path, client.json_dumps(data))

        urls = client.media_url_candidates(data, "image")
        if not urls:
            raise client.AppNZError("image response did not contain a URL or b64_json")
        first = urls[0]
        if first.startswith("data:"):
            payload, mime = client.data_uri_to_bytes(first)
            path = client.save_bytes(payload, _output_dir(), "appnz_image", client.extension_for(mime, fallback=".png"))
        else:
            path = client.download_url(first, _output_dir(), "appnz_image", timeout)
            payload = Path(path).read_bytes()
        return (_image_tensor_from_bytes(payload), path, client.json_dumps(data))


class AppNZMedia:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_url": ("STRING", {"default": client.DEFAULT_BASE_URL}),
                "endpoint": (["video", "video_edit", "video_extension", "music", "3d"],),
                "model": ("STRING", {"default": "app/auto-video"}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "params_json": ("STRING", {"default": "{}", "multiline": True}),
                "timeout": ("INT", {"default": 600, "min": 1, "max": 1800, "step": 1}),
                "api_key": ("STRING", {"default": ""}),
            },
            "optional": {
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("media_path", "media_url", "response_json")
    FUNCTION = "run"
    CATEGORY = "app.nz"

    def run(self, base_url: str, endpoint: str, model: str, prompt: str, params_json: str, timeout: int, api_key: str, image=None):
        params = _params(params_json)
        body = _body_for_endpoint(endpoint, model, prompt, params, image)
        data = client.request_json(base_url, client.ENDPOINTS[endpoint], key=_api_key_value(api_key), body=body, timeout=timeout)
        media_kind = {"music": "audio", "3d": "3d"}.get(endpoint, "video")
        media_path, media_url = _media_from_json(data, media_kind, f"appnz_{endpoint}", timeout)
        return (media_path, media_url, client.json_dumps(data))


class AppNZSpeech:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_url": ("STRING", {"default": client.DEFAULT_BASE_URL}),
                "model": ("STRING", {"default": "gemini-3.1-flash-tts-preview"}),
                "text": ("STRING", {"default": "", "multiline": True}),
                "voice": ("STRING", {"default": "Algieba"}),
                "response_format": (["mp3", "wav", "opus", "flac", "aac"],),
                "params_json": ("STRING", {"default": "{}", "multiline": True}),
                "timeout": ("INT", {"default": 300, "min": 1, "max": 1200, "step": 1}),
                "api_key": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("audio_path", "response_json")
    FUNCTION = "run"
    CATEGORY = "app.nz"

    def run(self, base_url: str, model: str, text: str, voice: str, response_format: str, params_json: str, timeout: int, api_key: str):
        params = _params(params_json)
        body = client.merge_params(
            {"model": model, "input": text, "voice": voice, "response_format": response_format},
            params,
        )
        _, content_type, payload, _ = client.request(
            base_url, client.ENDPOINTS["speech"], key=_api_key_value(api_key), body=body, timeout=timeout
        )
        if "json" in (content_type or "").lower():
            data = client.response_json(content_type, payload)
            media_path, _ = _media_from_json(data, "audio", "appnz_speech", timeout)
            return (media_path, client.json_dumps(data))
        suffix = client.extension_for(content_type, fallback="." + response_format)
        media_path = client.save_bytes(payload, _output_dir(), "appnz_speech", suffix)
        return (media_path, client.json_dumps({"content_type": content_type, "path": media_path}))


class AppNZTranscribeAudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_url": ("STRING", {"default": client.DEFAULT_BASE_URL}),
                "audio_path": ("STRING", {"default": ""}),
                "content_type": ("STRING", {"default": "audio/webm"}),
                "language": ("STRING", {"default": ""}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "timeout": ("INT", {"default": 120, "min": 1, "max": 600, "step": 1}),
                "api_key": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "response_json")
    FUNCTION = "run"
    CATEGORY = "app.nz"

    def run(self, base_url: str, audio_path: str, content_type: str, language: str, prompt: str, timeout: int, api_key: str):
        path = Path(audio_path)
        if not path.exists():
            raise client.AppNZError(f"audio_path does not exist: {audio_path}")
        query = {}
        if language.strip():
            query["language"] = language.strip()
        if prompt.strip():
            query["prompt"] = prompt.strip()
        suffix = "?" + client.urllib.parse.urlencode(query) if query else ""
        _, ctype, payload, _ = client.request(
            base_url,
            client.ENDPOINTS["transcription"] + suffix,
            key=_api_key_value(api_key),
            raw_body=path.read_bytes(),
            content_type=content_type or "audio/webm",
            timeout=timeout,
        )
        data = client.response_json(ctype, payload)
        return (_first_string_key(data, "text"), client.json_dumps(data))


class AppNZVideoStyleTransfer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_url": ("STRING", {"default": client.DEFAULT_BASE_URL}),
                "model": ("STRING", {"default": "app/auto-video"}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "video_url": ("STRING", {"default": ""}),
                "style_image_url": ("STRING", {"default": ""}),
                "params_json": ("STRING", {"default": "{}", "multiline": True}),
                "timeout": ("INT", {"default": 900, "min": 1, "max": 1800, "step": 1}),
                "api_key": ("STRING", {"default": ""}),
            },
            "optional": {
                "style_image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_path", "video_url", "response_json")
    FUNCTION = "run"
    CATEGORY = "app.nz"

    def run(
        self,
        base_url: str,
        model: str,
        prompt: str,
        video_url: str,
        style_image_url: str,
        params_json: str,
        timeout: int,
        api_key: str,
        style_image=None,
    ):
        params = _params(params_json)
        body: dict[str, Any] = {"model": model, "prompt": prompt}
        if video_url.strip():
            body["video_url"] = video_url.strip()
            body["video_urls"] = [video_url.strip()]
        if style_image_url.strip():
            body["image_url"] = style_image_url.strip()
        elif style_image is not None:
            body["image_url"] = _image_to_data_uri(style_image)
        body = client.merge_params(body, params)
        data = client.request_json(base_url, client.ENDPOINTS["video_edit"], key=_api_key_value(api_key), body=body, timeout=timeout)
        media_path, media_url = _media_from_json(data, "video", "appnz_video_style", timeout)
        return (media_path, media_url, client.json_dumps(data))


NODE_CLASS_MAPPINGS = {
    "AppNZModels": AppNZModels,
    "AppNZRawRequest": AppNZRawRequest,
    "AppNZChat": AppNZChat,
    "AppNZImage": AppNZImage,
    "AppNZMedia": AppNZMedia,
    "AppNZSpeech": AppNZSpeech,
    "AppNZTranscribeAudio": AppNZTranscribeAudio,
    "AppNZVideoStyleTransfer": AppNZVideoStyleTransfer,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AppNZModels": "app.nz Models",
    "AppNZRawRequest": "app.nz Raw Request",
    "AppNZChat": "app.nz Chat",
    "AppNZImage": "app.nz Image",
    "AppNZMedia": "app.nz Media",
    "AppNZSpeech": "app.nz Speech",
    "AppNZTranscribeAudio": "app.nz Transcribe Audio",
    "AppNZVideoStyleTransfer": "app.nz Video Style Transfer",
}
