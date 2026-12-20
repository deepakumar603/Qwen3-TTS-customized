# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""
Local HTTP API and web UI for Qwen3-TTS voice clone and generation.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import threading
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from .inference.qwen3_tts_model import Qwen3TTSModel, VoiceClonePromptItem

WEB_DIR = Path(__file__).resolve().parent / "web"
DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
VOICES_DIR = Path(os.environ.get("QWEN_TTS_VOICES_DIR", "voices"))

_model: Optional[Qwen3TTSModel] = None
_model_lock = threading.Lock()
_runtime: Dict[str, Any] = {}


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _default_dtype(device: str) -> torch.dtype:
    if device.startswith("cuda"):
        return torch.bfloat16
    return torch.float32


def _dtype_from_name(name: str) -> torch.dtype:
    key = (name or "").strip().lower()
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[key]


def _normalize_audio(wav: np.ndarray) -> np.ndarray:
    x = np.asarray(wav)
    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        y = x.astype(np.float32) / max(abs(info.min), info.max)
    else:
        y = x.astype(np.float32)
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 1.0 + 1e-6:
            y = y / peak
    if y.ndim > 1:
        y = np.mean(y, axis=-1).astype(np.float32)
    return np.clip(y, -1.0, 1.0)


def _load_audio_bytes(data: bytes) -> Tuple[np.ndarray, int]:
    if not data:
        raise HTTPException(status_code=400, detail="Reference audio is empty.")
    try:
        wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    except Exception:
        wav, sr = librosa.load(io.BytesIO(data), sr=None, mono=True)
    return _normalize_audio(wav), int(sr)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _safe_filename(name: str, fallback: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in (name or "").strip())
    cleaned = cleaned.strip("._") or fallback
    return cleaned


def _wav_response(wav: np.ndarray, sr: int, filename: str = "output.wav") -> Response:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(wav, dtype=np.float32), int(sr), format="WAV")
    return Response(
        content=buf.getvalue(),
        media_type="audio/wav",
        headers={"Content-Disposition": f'attachment; filename="{_safe_filename(filename, "output.wav")}"'},
    )


def _require_model() -> Qwen3TTSModel:
    if _model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    model_type = getattr(_model.model, "tts_model_type", None)
    if model_type != "base":
        raise HTTPException(
            status_code=400,
            detail=f"Voice clone requires a Base model, loaded type is {model_type!r}.",
        )
    return _model


def _voice_paths(voice_id: str) -> Tuple[Path, Path]:
    safe_id = Path(voice_id).name
    return VOICES_DIR / f"{safe_id}.pt", VOICES_DIR / f"{safe_id}.json"


def _list_voices() -> List[Dict[str, Any]]:
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    voices = []
    for meta_path in sorted(VOICES_DIR.glob("*.json")):
        try:
            voices.append(json.loads(meta_path.read_text()))
        except Exception:
            continue
    voices.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    return voices


def _save_prompt_file(path: Path, items: List[VoiceClonePromptItem]) -> None:
    payload = {"items": [asdict(item) for item in items]}
    torch.save(payload, path)


def _load_prompt_file(path: Path) -> List[VoiceClonePromptItem]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "items" not in payload:
        raise HTTPException(status_code=400, detail="Invalid voice file.")
    items: List[VoiceClonePromptItem] = []
    for raw in payload["items"]:
        ref_code = raw.get("ref_code")
        if ref_code is not None and not torch.is_tensor(ref_code):
            ref_code = torch.tensor(ref_code)
        ref_spk = raw.get("ref_spk_embedding")
        if ref_spk is None:
            raise HTTPException(status_code=400, detail="Voice file is missing speaker embedding.")
        if not torch.is_tensor(ref_spk):
            ref_spk = torch.tensor(ref_spk)
        xvec_only = bool(raw.get("x_vector_only_mode", False))
        items.append(
            VoiceClonePromptItem(
                ref_code=ref_code,
                ref_spk_embedding=ref_spk,
                x_vector_only_mode=xvec_only,
                icl_mode=bool(raw.get("icl_mode", not xvec_only)),
                ref_text=raw.get("ref_text"),
            )
        )
    if not items:
        raise HTTPException(status_code=400, detail="Voice file is empty.")
    return items


def load_model(
    checkpoint: str,
    device: str,
    dtype: torch.dtype,
) -> Qwen3TTSModel:
    global _model
    _model = Qwen3TTSModel.from_pretrained(
        checkpoint,
        device_map=device,
        dtype=dtype,
    )
    _runtime.update(
        checkpoint=checkpoint,
        device=device,
        dtype=str(dtype).replace("torch.", ""),
        model_type=getattr(_model.model, "tts_model_type", None),
    )
    return _model


@asynccontextmanager
async def lifespan(app: FastAPI):
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    if _model is None:
        checkpoint = os.environ.get("QWEN_TTS_MODEL", DEFAULT_MODEL)
        device = os.environ.get("QWEN_TTS_DEVICE", _default_device())
        dtype_name = os.environ.get("QWEN_TTS_DTYPE")
        dtype = _dtype_from_name(dtype_name) if dtype_name else _default_dtype(device)
        load_model(checkpoint, device, dtype)
    yield


app = FastAPI(title="Qwen3-TTS Local API", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "ok": _model is not None,
        **_runtime,
        "languages": (_model.get_supported_languages() if _model is not None else None),
    }


@app.get("/api/languages")
def languages() -> Dict[str, Any]:
    model = _require_model()
    langs = model.get_supported_languages() or []
    return {"languages": langs}


@app.post("/api/clone")
async def clone_and_generate(
    text: str = Form(...),
    language: str = Form("Auto"),
    ref_text: str = Form(""),
    x_vector_only: str = Form("false"),
    ref_audio: UploadFile = File(...),
) -> Response:
    model = _require_model()
    target = (text or "").strip()
    if not target:
        raise HTTPException(status_code=400, detail="Target text is required.")
    transcript = (ref_text or "").strip()
    use_xvec = _as_bool(x_vector_only)
    if not use_xvec and not transcript:
        raise HTTPException(
            status_code=400,
            detail="Reference text is required unless x-vector only mode is enabled.",
        )

    wav, sr = _load_audio_bytes(await ref_audio.read())
    with _model_lock:
        wavs, out_sr = model.generate_voice_clone(
            text=target,
            language=language or "Auto",
            ref_audio=(wav, sr),
            ref_text=transcript or None,
            x_vector_only_mode=use_xvec,
        )
    return _wav_response(wavs[0], out_sr)


@app.get("/api/voices")
def list_voices() -> Dict[str, Any]:
    return {"voices": _list_voices()}


@app.post("/api/voices")
async def save_voice(
    name: str = Form(...),
    ref_text: str = Form(""),
    x_vector_only: str = Form("false"),
    ref_audio: UploadFile = File(...),
) -> Dict[str, Any]:
    model = _require_model()
    voice_name = (name or "").strip()
    if not voice_name:
        raise HTTPException(status_code=400, detail="Voice name is required.")
    transcript = (ref_text or "").strip()
    use_xvec = _as_bool(x_vector_only)
    if not use_xvec and not transcript:
        raise HTTPException(
            status_code=400,
            detail="Reference text is required unless x-vector only mode is enabled.",
        )

    wav, sr = _load_audio_bytes(await ref_audio.read())
    with _model_lock:
        items = model.create_voice_clone_prompt(
            ref_audio=(wav, sr),
            ref_text=transcript or None,
            x_vector_only_mode=use_xvec,
        )

    voice_id = uuid.uuid4().hex
    prompt_path, meta_path = _voice_paths(voice_id)
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    _save_prompt_file(prompt_path, items)
    meta = {
        "id": voice_id,
        "name": voice_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "x_vector_only": use_xvec,
        "ref_text": transcript or None,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


@app.get("/api/voices/{voice_id}/download")
def download_voice(voice_id: str) -> FileResponse:
    prompt_path, meta_path = _voice_paths(voice_id)
    if not prompt_path.exists() or not meta_path.exists():
        raise HTTPException(status_code=404, detail="Voice not found.")
    try:
        meta = json.loads(meta_path.read_text())
        voice_name = str(meta.get("name") or "cloned-voice")
    except Exception:
        voice_name = "cloned-voice"
    filename = f"{_safe_filename(voice_name, 'cloned-voice')}.pt"
    return FileResponse(
        path=prompt_path,
        media_type="application/octet-stream",
        filename=filename,
    )


@app.delete("/api/voices/{voice_id}")
def delete_voice(voice_id: str) -> Dict[str, Any]:
    prompt_path, meta_path = _voice_paths(voice_id)
    if not prompt_path.exists() and not meta_path.exists():
        raise HTTPException(status_code=404, detail="Voice not found.")
    if prompt_path.exists():
        prompt_path.unlink()
    if meta_path.exists():
        meta_path.unlink()
    return {"ok": True, "id": Path(voice_id).name}


@app.post("/api/voices/{voice_id}/generate")
async def generate_from_voice(
    voice_id: str,
    text: str = Form(...),
    language: str = Form("Auto"),
) -> Response:
    model = _require_model()
    target = (text or "").strip()
    if not target:
        raise HTTPException(status_code=400, detail="Target text is required.")
    prompt_path, meta_path = _voice_paths(voice_id)
    if not prompt_path.exists() or not meta_path.exists():
        raise HTTPException(status_code=404, detail="Voice not found.")

    items = _load_prompt_file(prompt_path)
    with _model_lock:
        wavs, out_sr = model.generate_voice_clone(
            text=target,
            language=language or "Auto",
            voice_clone_prompt=items,
        )
    return _wav_response(wavs[0], out_sr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwen-tts-server",
        description="Start the local Qwen3-TTS API and web UI.",
    )
    parser.add_argument(
        "-c",
        "--checkpoint",
        default=os.environ.get("QWEN_TTS_MODEL", DEFAULT_MODEL),
        help=f"Base model id or local path (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument("--device", default=None, help="Device map, e.g. mps, cpu, cuda:0.")
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["bfloat16", "float16", "float32"],
        help="Model dtype. Defaults to float32 on MPS/CPU and bfloat16 on CUDA.",
    )
    parser.add_argument(
        "--voices-dir",
        default=str(VOICES_DIR),
        help="Directory used to store saved clone prompts.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    global VOICES_DIR
    args = build_parser().parse_args(argv)
    device = args.device or _default_device()
    dtype = _dtype_from_name(args.dtype) if args.dtype else _default_dtype(device)
    VOICES_DIR = Path(args.voices_dir)

    os.environ["QWEN_TTS_MODEL"] = args.checkpoint
    os.environ["QWEN_TTS_DEVICE"] = device
    os.environ["QWEN_TTS_DTYPE"] = str(dtype).replace("torch.", "")
    os.environ["QWEN_TTS_VOICES_DIR"] = str(VOICES_DIR)

    load_model(args.checkpoint, device, dtype)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
