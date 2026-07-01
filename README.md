# app-comfy

ComfyUI custom nodes for the app.nz model gateway.

The nodes call app.nz with `APP_API_KEY` and can route to any app.nz model provider:
chat, image generation, video generation, video edits/style transfer, speech,
transcription, music, embeddings, and 3D generation. Every generation node includes
`params_json`, so provider-specific model settings pass through unchanged.

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/lee101/app-comfy.git
python -m pip install -r app-comfy/requirements.txt
```

Set an API key before starting ComfyUI:

```bash
export APP_API_KEY=<your-app-api-key>
```

For local machines that already keep secrets in `~/.secretbashrc`:

```bash
source ~/.secretbashrc
python main.py
```

Leave the node `api_key` field empty to use `APP_API_KEY`, `APPNZ_API_KEY`, or
`OPENPATHS_API_KEY` from the environment. Only paste a key into a workflow if you
are comfortable with that workflow storing it.

## Nodes

- `app.nz Models`: fetches `/api/gateway/models`, optionally filtered by provider,
  search query, or modality.
- `app.nz Raw Request`: generic gateway caller for chat, image, video, video edit,
  video extension, music, 3D, speech, transcription, embeddings, or a custom path.
- `app.nz Chat`: OpenAI-compatible `/v1/chat/completions`.
- `app.nz Image`: `/v1/images/generations`; returns a ComfyUI `IMAGE`.
- `app.nz Media`: `/v1/videos/generations`, `/v1/videos/edits`,
  `/v1/videos/extensions`, `/v1/music/generations`, or `/v1/3d/generations`;
  downloads returned media/model files into the ComfyUI output directory.
- `app.nz Speech`: `/v1/audio/speech`; saves returned audio into the output
  directory.
- `app.nz Transcribe Audio`: `/v1/audio/transcriptions`; reads an audio file path
  and returns text.
- `app.nz Video Style Transfer`: convenience wrapper around `/v1/videos/edits`
  with video and style image inputs.

## Passing model parameters

Use `params_json` for all model-specific settings. Values in `params_json` override
the basic node fields.

Video example:

```json
{
  "duration": "5",
  "aspect_ratio": "16:9",
  "resolution": "1080p",
  "generate_audio": true,
  "seed": 1234
}
```

Video style transfer example:

```json
{
  "video_urls": ["https://example.com/input.mp4"],
  "image_url": "https://example.com/style.png",
  "strength": 0.65,
  "fps": 24
}
```

3D example:

```json
{
  "image_url": "https://example.com/object.png",
  "texture": true,
  "mesh_format": "glb"
}
```

Speech example:

```json
{
  "voice": "Algieba",
  "language": "en",
  "response_format": "mp3"
}
```

## Raw transcription

`app.nz Raw Request` can call transcription too. Put the local file path in
`params_json`:

```json
{
  "file_path": "/path/to/audio.webm",
  "content_type": "audio/webm",
  "language": "en",
  "prompt": "Product names or uncommon words"
}
```

## Development

```bash
python -m unittest discover -s tests
```

Live smoke check, using your local secret environment:

```bash
source ~/.secretbashrc
python - <<'PY'
from appnz_client import list_models, DEFAULT_BASE_URL
data = list_models(DEFAULT_BASE_URL, query="tts")
print(data["total"])
PY
```
