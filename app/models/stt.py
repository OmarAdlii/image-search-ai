import os
import io
import asyncio
import base64
from typing import Literal
import httpx
from utils.config import get_settings

settings = get_settings()
Language = Literal["ar", "en", "both"]

class AudioValidationError(Exception):
    pass

class STTService:
    """Singleton service for Speech-to-Text operations."""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        
        self._initialized = True

    # -------------------- Validation --------------------
    def validate_audio(self, audio_bytes: bytes, content_type: str, filename: str) -> None:
        if not audio_bytes:
            raise AudioValidationError("Audio file is empty.")

        if content_type and content_type not in settings.ALLOWED_AUDIO_TYPES:
            raise AudioValidationError(
                f"Unsupported content type '{content_type}'. "
                f"Allowed: {', '.join(sorted(settings.ALLOWED_AUDIO_TYPES))}"
            )

        if len(audio_bytes) > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
            raise AudioValidationError(
                f"File exceeds {settings.MAX_FILE_SIZE_MB / (1024 * 1024):.0f} MB limit."
            )

        audio_extensions = {
            ".mp3", ".wav", ".ogg", ".webm", ".flac",
            ".m4a", ".aac", ".opus", ".wma", ".amr",
        }
        ext = os.path.splitext(filename)[-1].lower()
        if ext and ext not in audio_extensions:
            raise AudioValidationError(
                f"File extension '{ext}' does not appear to be an audio file."
            )

    # -------------------- Internal transcription methods --------------------
    async def _transcribe_openai(
        self,
        audio_bytes: bytes,
        filename: str,
        language: str | None,
    ) -> str:
        if not settings.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set.")

        data = {"model": settings.STT_MODEL}
        if language:
            data["language"] = language

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {settings.OPENAI_API_KEY}"},
                data=data,
                files={"file": (filename, io.BytesIO(audio_bytes), "application/octet-stream")},
            )

        if response.status_code != 200:
            raise RuntimeError(f"OpenAI error {response.status_code}: {response.text}")

        return response.json().get("text", "")

    async def _transcribe_gemini(
        self,
        audio_bytes: bytes,
        filename: str,
        language: str | None,
    ) -> str:
        if not settings.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set.")

        mime_map = {
            ".mp3": "audio/mpeg", ".wav": "audio/wav", ".ogg": "audio/ogg",
            ".webm": "audio/webm", ".flac": "audio/flac", ".m4a": "audio/mp4",
            ".aac": "audio/aac", ".opus": "audio/opus",
        }
        ext = os.path.splitext(filename)[-1].lower()
        mime_type = mime_map.get(ext, "audio/wav")

        lang_instruction = ""
        if language == "ar":
            lang_instruction = "Transcribe in Arabic only."
        elif language == "en":
            lang_instruction = "Transcribe in English only."
        else:
            lang_instruction = "Transcribe preserving the original language."

        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "inline_data": {
                                "mime_type": mime_type,
                                "data": base64.b64encode(audio_bytes).decode("utf-8"),
                            }
                        },
                        {"text": f"Transcribe the audio exactly as spoken. {lang_instruction} Return only the transcript text with no additional commentary."},
                    ]
                }
            ]
        }

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{settings.STT_MODEL}:generateContent",
                params={"key": settings.GEMINI_API_KEY},
                json=payload,
            )

        if response.status_code != 200:
            raise RuntimeError(f"Gemini error {response.status_code}: {response.text}")

        candidates = response.json().get("candidates", [])
        if not candidates:
            return ""

        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()

    async def _transcribe_munsit(
        self,
        audio_bytes: bytes,
        filename: str,
    ) -> str:
        if not settings.MUNSIT_API_KEY:
            raise RuntimeError("MUNSIT_API_KEY is not set.")

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "https://api.munsit.com/api/v1/audio/transcribe",
                headers={"x-api-key": settings.MUNSIT_API_KEY},
                files={"file": (filename, io.BytesIO(audio_bytes), "application/octet-stream")},
            )

        if response.status_code not in (200, 201):
            raise RuntimeError(f"Munsit error {response.status_code}: {response.text}")

        return response.json().get("data", {}).get("transcription", "")

    async def _run_single(
        self,
        audio_bytes: bytes,
        filename: str,
        language: str | None,
    ) -> str:
        if settings.STT_PROVIDER == "openai":
            return await self._transcribe_openai(audio_bytes, filename, language)
        elif settings.STT_PROVIDER == "gemini":
            return await self._transcribe_gemini(audio_bytes, filename, language)
        elif settings.STT_PROVIDER == "munsit":
            return await self._transcribe_munsit(audio_bytes, filename)
        else:
            raise RuntimeError(f"Unknown provider '{settings.STT_PROVIDER}'. Choose: openai | gemini | munsit")

    # -------------------- Main public method --------------------
    async def speech_to_text(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        content_type: str = "",
        language: Language = settings.STT_LANGUAGE,
    ) -> dict:
        """
        Validates and transcribes audio bytes using the configured provider.

        Returns:
            {
                "provider": str,
                "model": str,
                "language": "ar" | "en" | "both",
                "text": str,            # present when language != "both"
                "arabic": str,          # present when language == "both"
                "english": str,         # present when language == "both"
            }
        """
        self.validate_audio(audio_bytes, content_type, filename)

        base_result = {"provider": settings.STT_PROVIDER, "model": settings.STT_MODEL, "language": language}

        if language == "both":
            if settings.STT_PROVIDER == "munsit":
                ar_task = self._transcribe_munsit(audio_bytes, filename)
                en_task = self._transcribe_openai(audio_bytes, filename, "en")
                arabic, english = await asyncio.gather(ar_task, en_task)
            else:
                ar_task = self._run_single(audio_bytes, filename, "ar")
                en_task = self._run_single(audio_bytes, filename, "en")
                arabic, english = await asyncio.gather(ar_task, en_task)

            return {**base_result, "arabic": arabic, "english": english}

        text = await self._run_single(audio_bytes, filename, language if settings.STT_PROVIDER != "munsit" else None)
        return {**base_result, "text": text}


stt_service = STTService()