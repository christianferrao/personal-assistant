"""FastAPI endpoints for optional local voice transcription and synthesis."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from broco.config import Config
from broco.voice.config import VoiceConfig
from broco.voice.errors import VoiceError, VoiceNotInstalledError
from broco.voice.stt import FasterWhisperSTT, SpeechToText
from broco.voice.tts import PiperTTS, TextToSpeech

logger = logging.getLogger(__name__)

MAX_AUDIO_BYTES = 10 * 1024 * 1024
MAX_TTS_CHARS = 2000
ALLOWED_AUDIO_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "application/octet-stream",
}


class SpeakRequest(BaseModel):
    text: str


def _looks_like_wav(data: bytes) -> bool:
    return (
        len(data) > 44
        and data[:4] == b"RIFF"
        and data[8:12] == b"WAVE"
    )


def create_voice_router(
    config: Config,
    require_auth: Callable[[Request], Any],
    *,
    stt: SpeechToText | None = None,
    tts: TextToSpeech | None = None,
) -> APIRouter:
    voice_config = VoiceConfig.from_env()
    stt_provider: SpeechToText = stt if stt is not None else FasterWhisperSTT(voice_config)
    tts_provider: TextToSpeech = tts if tts is not None else PiperTTS(voice_config)
    router = APIRouter(prefix="/api/voice", tags=["voice"])

    @router.get("/status")
    def status(request: Request) -> dict[str, Any]:
        require_auth(request)
        return {
            "stt_available": bool(stt_provider.available),
            "tts_available": bool(tts_provider.available),
            "stt_model": voice_config.stt_model,
            "tts_model": voice_config.tts_model,
        }

    @router.post("/transcribe")
    async def transcribe(request: Request) -> dict[str, str]:
        require_auth(request)
        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type not in ALLOWED_AUDIO_TYPES:
            raise HTTPException(status_code=415, detail="expected audio/wav")
        audio = await request.body()
        if not audio:
            raise HTTPException(status_code=400, detail="empty audio")
        if len(audio) > MAX_AUDIO_BYTES:
            raise HTTPException(status_code=413, detail="audio is too large")
        if not _looks_like_wav(audio):
            raise HTTPException(status_code=400, detail="invalid WAV audio")
        try:
            text = await run_in_threadpool(stt_provider.transcribe, audio)
        except VoiceNotInstalledError as exc:
            logger.warning("voice transcription unavailable: %s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except VoiceError as exc:
            logger.warning("voice transcription failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("unexpected voice transcription error")
            raise HTTPException(status_code=500, detail="transcription failed") from exc
        return {"text": text}

    @router.post("/speak")
    async def speak(payload: SpeakRequest, request: Request) -> Response:
        require_auth(request)
        text = payload.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="text must not be empty")
        if len(text) > MAX_TTS_CHARS:
            raise HTTPException(status_code=400, detail="text is too long")
        try:
            audio = await run_in_threadpool(tts_provider.synthesize, text)
        except VoiceNotInstalledError as exc:
            logger.warning("voice synthesis unavailable: %s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except VoiceError as exc:
            logger.warning("voice synthesis failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("unexpected voice synthesis error")
            raise HTTPException(status_code=500, detail="speech synthesis failed") from exc
        return Response(content=audio, media_type="audio/wav")

    return router
