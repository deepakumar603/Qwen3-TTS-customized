# Qwen3-TTS Customized

Local voice-clone server and web UI for Qwen3-TTS. The app loads a **Base** checkpoint, clones a voice from a short reference clip, and generates new speech. It runs fully locally and does not need DashScope.

Voice clone requires a Base model such as `Qwen/Qwen3-TTS-12Hz-0.6B-Base`. Clone only voices you have permission to use.

## Run locally

Use Python 3.12 in a fresh environment, then install this repo:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Start the API and UI:

```bash
qwen-tts-server --checkpoint Qwen/Qwen3-TTS-12Hz-0.6B-Base --host 127.0.0.1 --port 8000
```

On Apple Silicon, use MPS and `float32`:

```bash
qwen-tts-server --checkpoint Qwen/Qwen3-TTS-12Hz-0.6B-Base --device mps --dtype float32 --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Upload or record a reference clip, enter the transcript, type the target text, and generate speech. The first start downloads the model weights if they are not already cached.

### Server options

| Flag | Default | Description |
|---|---|---|
| `--checkpoint` | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | Base model id or local path |
| `--host` | `127.0.0.1` | Bind host |
| `--port` | `8000` | Bind port |
| `--device` | auto (`cuda:0`, `mps`, or `cpu`) | Device map |
| `--dtype` | `bfloat16` on CUDA, `float32` on MPS/CPU | Model dtype |
| `--voices-dir` | `voices` | Directory for saved clone prompts |

You can also set `QWEN_TTS_MODEL`, `QWEN_TTS_DEVICE`, `QWEN_TTS_DTYPE`, and `QWEN_TTS_VOICES_DIR`.

`qwen-tts-server --help` prints the same options.

## API

Base URL: `http://127.0.0.1:8000`

Successful clone/generate calls return `audio/wav`. Errors return JSON with a `detail` field.

### `GET /`

Serves the web UI.

### `GET /api/health`

Returns model status.

```json
{
  "ok": true,
  "checkpoint": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
  "device": "mps",
  "dtype": "float32",
  "model_type": "base",
  "languages": ["chinese", "english"]
}
```

### `GET /api/languages`

```json
{ "languages": ["chinese", "english", "french"] }
```

### `POST /api/clone`

Clone from reference audio and generate speech in one request. Send `multipart/form-data`.

| Field | Required | Description |
|---|---|---|
| `text` | yes | Target text to speak |
| `ref_audio` | yes | Reference audio file |
| `language` | no | Language name, or `Auto` (default) |
| `ref_text` | unless `x_vector_only` is true | Exact transcript of the reference clip |
| `x_vector_only` | no | `true`/`false`. If true, transcript is optional and quality is lower |

```bash
curl -X POST http://127.0.0.1:8000/api/clone \
  -F "text=Hello from the cloned voice." \
  -F "language=English" \
  -F "ref_text=This is the reference transcript." \
  -F "x_vector_only=false" \
  -F "ref_audio=@reference.wav" \
  --output cloned.wav
```

### `GET /api/voices`

List saved voices.

```json
{
  "voices": [
    {
      "id": "a1b2c3d4e5f6",
      "name": "My Voice",
      "created_at": "2026-12-20T18:00:00+00:00",
      "x_vector_only": false,
      "ref_text": "This is the reference transcript."
    }
  ]
}
```

### `POST /api/voices`

Save a reusable cloned voice prompt. Send `multipart/form-data`.

| Field | Required | Description |
|---|---|---|
| `name` | yes | Display name |
| `ref_audio` | yes | Reference audio file |
| `ref_text` | unless `x_vector_only` is true | Exact transcript of the reference clip |
| `x_vector_only` | no | `true`/`false` |

```bash
curl -X POST http://127.0.0.1:8000/api/voices \
  -F "name=My Voice" \
  -F "ref_text=This is the reference transcript." \
  -F "x_vector_only=false" \
  -F "ref_audio=@reference.wav"
```

Returns the saved voice metadata, including `id`.

### `POST /api/voices/{voice_id}/generate`

Generate speech from a saved voice. Send `multipart/form-data`.

| Field | Required | Description |
|---|---|---|
| `text` | yes | Target text to speak |
| `language` | no | Language name, or `Auto` (default) |

```bash
curl -X POST http://127.0.0.1:8000/api/voices/a1b2c3d4e5f6/generate \
  -F "text=Hello again from the saved voice." \
  -F "language=English" \
  --output saved-voice.wav
```

### `GET /api/voices/{voice_id}/download`

Download the saved clone prompt as a `.pt` file.

```bash
curl -L http://127.0.0.1:8000/api/voices/a1b2c3d4e5f6/download --output my-voice.pt
```

### `DELETE /api/voices/{voice_id}`

Delete a saved voice.

```bash
curl -X DELETE http://127.0.0.1:8000/api/voices/a1b2c3d4e5f6
```

```json
{ "ok": true, "id": "a1b2c3d4e5f6" }
```
