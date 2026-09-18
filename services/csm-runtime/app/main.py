import asyncio
import base64
import io
import logging
import os
import time
import wave
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import numpy as np
import soundfile as sf
import torch
import torchaudio
from fastapi import FastAPI, HTTPException, status
from huggingface_hub import hf_hub_download, login
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    hf_token: str | None = None
    hf_home: str = "/models/hf"
    model_cache_dir: str = "/models/hf"
    csm_model_id: str = "sesame/csm-1b"
    no_torch_compile: int = 1
    csm_max_context_segments: int = 6
    max_audio_length_ms: int = 10_000
    allow_fallback_tts: int = 1
    tts_fallback_model_id: str = "facebook/mms-tts-eng"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
os.environ.setdefault("HF_HOME", settings.hf_home)
os.environ["NO_TORCH_COMPILE"] = str(settings.no_torch_compile)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [csm-runtime] %(message)s",
)
logger = logging.getLogger("csm-runtime")

app = FastAPI(title="Sesame Maya CSM Runtime", version="0.1.0")


class HealthPayload(BaseModel):
    status: Literal["ok"]
    service: str


class SynthesizeRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    text: str = Field(..., min_length=1, max_length=8000)
    style: Literal["maya_public_demo"] = "maya_public_demo"
    max_audio_length_ms: int | None = Field(default=None, ge=1000, le=30000)


class SynthesizeResponse(BaseModel):
    audio_wav_base64: str
    sample_rate: int
    duration_ms: float
    metrics: dict[str, int | float]


@dataclass
class SessionState:
    segments: list


GENERATOR = None
SEGMENT_TYPE = None
FALLBACK_TTS_MODEL = None
FALLBACK_TTS_TOKENIZER = None
READY = False
LOAD_ERROR: str | None = None
SAMPLE_RATE = 24000
LOAD_MS = 0
PROMPT_SEGMENTS = []
RUNTIME_MODE = "uninitialized"
ACTIVE_MODEL_ID = settings.csm_model_id
SESSIONS: dict[str, SessionState] = defaultdict(lambda: SessionState(segments=[]))
SESSIONS_LOCK = asyncio.Lock()


def _load_audio(audio_path: str, target_sample_rate: int) -> torch.Tensor:
    # Use soundfile to avoid runtime dependency on torchcodec/ffmpeg for decode.
    audio_array, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
    if audio_array.shape[1] > 1:
        audio_array = audio_array.mean(axis=1, keepdims=True)
    audio_tensor = torch.from_numpy(audio_array[:, 0])
    return torchaudio.functional.resample(audio_tensor, orig_freq=sample_rate, new_freq=target_sample_rate)


def _encode_wav_bytes(audio_tensor: torch.Tensor, sample_rate: int) -> bytes:
    # Avoid torchaudio.save() runtime dependency on torchcodec in newer torchaudio releases.
    audio = audio_tensor.detach().cpu().float().clamp(-1.0, 1.0)
    pcm16 = (audio.numpy() * 32767.0).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())
    return buffer.getvalue()


def _load_fallback_runtime(device: str, root_cause: Exception) -> None:
    global FALLBACK_TTS_MODEL, FALLBACK_TTS_TOKENIZER, READY, LOAD_ERROR, SAMPLE_RATE, RUNTIME_MODE, ACTIVE_MODEL_ID

    from transformers import AutoTokenizer, VitsModel

    tokenizer = AutoTokenizer.from_pretrained(
        settings.tts_fallback_model_id,
        token=settings.hf_token,
        cache_dir=settings.model_cache_dir,
    )
    fallback_device = device
    try:
        model = VitsModel.from_pretrained(
            settings.tts_fallback_model_id,
            token=settings.hf_token,
            cache_dir=settings.model_cache_dir,
        ).to(fallback_device)
    except Exception as move_exc:  # noqa: BLE001
        if fallback_device != "cpu":
            logger.warning(
                "fallback_tts_cuda_failed_retry_cpu err=%s",
                move_exc,
            )
            fallback_device = "cpu"
            model = VitsModel.from_pretrained(
                settings.tts_fallback_model_id,
                token=settings.hf_token,
                cache_dir=settings.model_cache_dir,
            ).to(fallback_device)
        else:
            raise
    model.eval()

    FALLBACK_TTS_TOKENIZER = tokenizer
    FALLBACK_TTS_MODEL = model
    SAMPLE_RATE = int(getattr(model.config, "sampling_rate", 16_000))
    ACTIVE_MODEL_ID = settings.tts_fallback_model_id
    RUNTIME_MODE = "fallback_vits"
    READY = True
    LOAD_ERROR = None
    logger.warning(
        "csm_unavailable_using_fallback fallback_model=%s device=%s reason=%s",
        settings.tts_fallback_model_id,
        fallback_device,
        root_cause,
    )


def _load_runtime() -> None:
    global GENERATOR, SEGMENT_TYPE, READY, LOAD_ERROR, SAMPLE_RATE, LOAD_MS, PROMPT_SEGMENTS
    global RUNTIME_MODE, ACTIVE_MODEL_ID

    start = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        if settings.hf_token:
            login(token=settings.hf_token, add_to_git_credential=False)
        try:
            from generator import Segment, load_csm_1b  # Imported after PYTHONPATH is ready.

            generator = load_csm_1b(device=device)

            prompt_a_path = hf_hub_download(
                repo_id=settings.csm_model_id,
                filename="prompts/conversational_a.wav",
                token=settings.hf_token,
                cache_dir=settings.model_cache_dir,
            )
            prompt_b_path = hf_hub_download(
                repo_id=settings.csm_model_id,
                filename="prompts/conversational_b.wav",
                token=settings.hf_token,
                cache_dir=settings.model_cache_dir,
            )

            prompt_a = Segment(
                text=(
                    "like revising for an exam I'd have to try and like keep up the momentum because I'd "
                    "start really early I'd be like okay I'm gonna start revising now"
                ),
                speaker=0,
                audio=_load_audio(prompt_a_path, generator.sample_rate),
            )
            prompt_b = Segment(
                text=(
                    "like a super Mario level. Like it's very like high detail. And like, once you get into "
                    "the park, it just like, everything looks like a computer game"
                ),
                speaker=1,
                audio=_load_audio(prompt_b_path, generator.sample_rate),
            )

            GENERATOR = generator
            SEGMENT_TYPE = Segment
            SAMPLE_RATE = generator.sample_rate
            PROMPT_SEGMENTS = [prompt_a, prompt_b]
            ACTIVE_MODEL_ID = settings.csm_model_id
            RUNTIME_MODE = "csm"
            READY = True
            LOAD_ERROR = None
            LOAD_MS = int((time.perf_counter() - start) * 1000)
            logger.info(
                "model_ready mode=%s model_id=%s device=%s sample_rate=%d load_ms=%d",
                RUNTIME_MODE,
                ACTIVE_MODEL_ID,
                device,
                SAMPLE_RATE,
                LOAD_MS,
            )
            return
        except Exception as primary_exc:  # noqa: BLE001
            if not settings.allow_fallback_tts:
                raise
            _load_fallback_runtime(device, primary_exc)
            LOAD_MS = int((time.perf_counter() - start) * 1000)
            logger.info(
                "model_ready mode=%s model_id=%s device=%s sample_rate=%d load_ms=%d",
                RUNTIME_MODE,
                ACTIVE_MODEL_ID,
                device,
                SAMPLE_RATE,
                LOAD_MS,
            )
    except Exception as exc:  # noqa: BLE001
        READY = False
        LOAD_ERROR = str(exc)
        logger.exception("runtime_load_failed")


@app.on_event("startup")
def startup_event() -> None:
    _load_runtime()


@app.get("/healthz", response_model=HealthPayload)
async def healthz() -> HealthPayload:
    return HealthPayload(status="ok", service="csm-runtime")


@app.get("/readyz")
async def readyz() -> dict:
    if not READY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"service": "csm-runtime", "ready": False, "error": LOAD_ERROR},
        )
    return {
        "service": "csm-runtime",
        "ready": True,
        "runtime_mode": RUNTIME_MODE,
        "model_id": ACTIVE_MODEL_ID,
        "sample_rate": SAMPLE_RATE,
        "load_ms": LOAD_MS,
    }


@app.post("/v1/synthesize", response_model=SynthesizeResponse)
async def synthesize(request: SynthesizeRequest) -> SynthesizeResponse:
    if not READY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"service": "csm-runtime", "ready": False, "error": LOAD_ERROR},
        )

    start = time.perf_counter()

    try:
        if RUNTIME_MODE == "csm":
            if GENERATOR is None or SEGMENT_TYPE is None:
                raise RuntimeError("csm runtime is not initialized")

            max_audio_length_ms = request.max_audio_length_ms or settings.max_audio_length_ms

            async with SESSIONS_LOCK:
                session_state = SESSIONS[request.session_id]
                rolling_context = session_state.segments[-settings.csm_max_context_segments :]

            context = PROMPT_SEGMENTS + rolling_context
            gen_start = time.perf_counter()
            audio_tensor = GENERATOR.generate(
                text=request.text,
                speaker=1,
                context=context,
                max_audio_length_ms=max_audio_length_ms,
            )
            generate_ms = int((time.perf_counter() - gen_start) * 1000)
            audio_cpu = audio_tensor.detach().cpu()

            segment = SEGMENT_TYPE(text=request.text, speaker=1, audio=audio_cpu)
            async with SESSIONS_LOCK:
                session_state = SESSIONS[request.session_id]
                session_state.segments.append(segment)
                max_store = max(settings.csm_max_context_segments * 3, settings.csm_max_context_segments)
                session_state.segments = session_state.segments[-max_store:]
        elif RUNTIME_MODE == "fallback_vits":
            if FALLBACK_TTS_MODEL is None or FALLBACK_TTS_TOKENIZER is None:
                raise RuntimeError("fallback runtime is not initialized")

            model_device = next(FALLBACK_TTS_MODEL.parameters()).device
            inputs = FALLBACK_TTS_TOKENIZER(request.text, return_tensors="pt")
            inputs = {k: v.to(model_device) for k, v in inputs.items()}

            gen_start = time.perf_counter()
            with torch.inference_mode():
                audio_tensor = FALLBACK_TTS_MODEL(**inputs).waveform.squeeze(0)
            generate_ms = int((time.perf_counter() - gen_start) * 1000)
            audio_cpu = audio_tensor.detach().cpu()
        else:
            raise RuntimeError(f"unknown runtime mode: {RUNTIME_MODE}")

        encode_start = time.perf_counter()
        wav_bytes = _encode_wav_bytes(audio_cpu, SAMPLE_RATE)
        audio_wav_base64 = base64.b64encode(wav_bytes).decode("ascii")
        encode_ms = int((time.perf_counter() - encode_start) * 1000)

        duration_ms = float(audio_cpu.shape[-1] / SAMPLE_RATE * 1000.0)
        total_ms = int((time.perf_counter() - start) * 1000)

        logger.info(
            "synthesize_ok mode=%s session=%s text_chars=%d duration_ms=%.1f total_ms=%d",
            RUNTIME_MODE,
            request.session_id,
            len(request.text),
            duration_ms,
            total_ms,
        )

        return SynthesizeResponse(
            audio_wav_base64=audio_wav_base64,
            sample_rate=SAMPLE_RATE,
            duration_ms=duration_ms,
            metrics={
                "generate_ms": generate_ms,
                "encode_ms": encode_ms,
                # Non-streaming generation: ttfb approximates full generation time.
                "ttfb_ms": generate_ms,
                "total_ms": total_ms,
            },
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("synthesize_failed session=%s", request.session_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"synthesis failed: {exc}",
        ) from exc


@app.post("/v1/session/{session_id}/reset")
async def reset_session(session_id: str) -> dict:
    async with SESSIONS_LOCK:
        SESSIONS.pop(session_id, None)
    logger.info("session_reset session=%s", session_id)
    return {"session_id": session_id, "reset": True}
