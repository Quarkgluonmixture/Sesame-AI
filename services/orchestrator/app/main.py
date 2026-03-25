import asyncio
import logging
import time
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    llm_runtime_url: str = "http://llm-runtime:8001"
    csm_runtime_url: str = "http://csm-runtime:8002"
    request_timeout_s: float = 120.0
    llm_request_timeout_s: float | None = None
    csm_request_timeout_s: float | None = None
    max_history_turns: int = 5
    default_style: str = "maya_public_demo"
    max_new_tokens: int = 220
    temperature: float = 0.7
    max_audio_length_ms: int = 10_000

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [orchestrator] %(message)s",
)
logger = logging.getLogger("orchestrator")

MAYA_PUBLIC_DEMO_PROMPT = (
    "You are Maya, a warm and emotionally intelligent conversational companion. "
    "Keep responses concise, natural, and empathetic. Avoid sounding robotic, salesy, "
    "or overly formal. Ask at most one light follow-up question when it helps continue "
    "the conversation. Keep language in English unless the user explicitly requests otherwise."
)


class HealthPayload(BaseModel):
    status: Literal["ok"]
    service: str


class ReadinessPayload(BaseModel):
    service: str
    llm_ready: bool
    csm_ready: bool


class MayaSpeakRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    user_text: str = Field(..., min_length=1, max_length=4000)
    style: Literal["maya_public_demo"] = "maya_public_demo"
    max_audio_length_ms: int | None = Field(default=None, ge=1000, le=30000)

    @field_validator("session_id")
    @classmethod
    def session_id_is_safe(cls, value: str) -> str:
        if any(c.isspace() for c in value):
            raise ValueError("session_id must not contain whitespace")
        return value


class MayaResetRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)


class MayaMetrics(BaseModel):
    ttfb_ms: int
    total_ms: int
    llm_ms: int
    csm_ms: int


class MayaSpeakResponse(BaseModel):
    assistant_text: str
    audio_wav_base64: str
    metrics: MayaMetrics


class LlmGenerateRequest(BaseModel):
    session_id: str
    messages: list[dict[str, str]]
    max_new_tokens: int
    temperature: float


class LlmGenerateResponse(BaseModel):
    text: str
    metrics: dict[str, int | float]


class CsmSynthesizeRequest(BaseModel):
    session_id: str
    text: str
    style: str
    max_audio_length_ms: int


class CsmSynthesizeResponse(BaseModel):
    audio_wav_base64: str
    sample_rate: int
    duration_ms: float
    metrics: dict[str, int | float]


class CsmResetResponse(BaseModel):
    session_id: str
    reset: bool


class SessionStore:
    def __init__(self, max_history_turns: int) -> None:
        self._max_history_turns = max_history_turns
        self._store: dict[str, list[dict[str, str]]] = {}
        self._lock = asyncio.Lock()

    async def get_history(self, session_id: str) -> list[dict[str, str]]:
        async with self._lock:
            return list(self._store.get(session_id, []))

    async def append_turn(self, session_id: str, user_text: str, assistant_text: str) -> None:
        async with self._lock:
            history = self._store.setdefault(session_id, [])
            history.append({"user": user_text, "assistant": assistant_text})
            if len(history) > self._max_history_turns:
                self._store[session_id] = history[-self._max_history_turns :]

    async def reset(self, session_id: str) -> None:
        async with self._lock:
            self._store.pop(session_id, None)


session_store = SessionStore(max_history_turns=settings.max_history_turns)

app = FastAPI(title="Sesame Maya Orchestrator", version="0.1.0")


def build_messages(history: list[dict[str, str]], user_text: str) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": MAYA_PUBLIC_DEMO_PROMPT}]
    for turn in history[-settings.max_history_turns :]:
        messages.append({"role": "user", "content": turn["user"]})
        messages.append({"role": "assistant", "content": turn["assistant"]})
    messages.append({"role": "user", "content": user_text})
    return messages


def _resolve_timeout_for(url: str) -> float:
    if "/v1/generate" in url and settings.llm_request_timeout_s is not None:
        return settings.llm_request_timeout_s
    if "/v1/synthesize" in url and settings.csm_request_timeout_s is not None:
        return settings.csm_request_timeout_s
    return settings.request_timeout_s


async def _post_json(url: str, payload: dict) -> dict:
    timeout_s = _resolve_timeout_for(url)
    timeout = httpx.Timeout(timeout_s)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(url, json=payload)
    except httpx.HTTPError as exc:
        logger.error("downstream_connection_failed url=%s timeout_s=%.1f err=%s", url, timeout_s, exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Downstream connection failed: {url}",
        ) from exc
    if response.status_code >= 500:
        logger.error(
            "downstream_server_error url=%s status=%d body=%s",
            url,
            response.status_code,
            response.text[:240],
        )
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Downstream server error: {url}")
    if response.status_code >= 400:
        logger.error(
            "downstream_request_rejected url=%s status=%d body=%s",
            url,
            response.status_code,
            response.text[:240],
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Downstream request rejected by {url} ({response.status_code})",
        )
    try:
        return response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Downstream returned non-JSON response: {url}",
        ) from exc


async def _probe_ready(base_url: str) -> bool:
    timeout = httpx.Timeout(3.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(f"{base_url}/readyz")
        return response.status_code == 200
    except httpx.HTTPError:
        return False


@app.get("/healthz", response_model=HealthPayload)
async def healthz() -> HealthPayload:
    return HealthPayload(status="ok", service="orchestrator")


@app.get("/readyz", response_model=ReadinessPayload)
async def readyz() -> ReadinessPayload:
    llm_ready, csm_ready = await asyncio.gather(
        _probe_ready(settings.llm_runtime_url),
        _probe_ready(settings.csm_runtime_url),
    )
    payload = ReadinessPayload(service="orchestrator", llm_ready=llm_ready, csm_ready=csm_ready)
    if not (llm_ready and csm_ready):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=payload.model_dump())
    return payload


@app.post("/v1/maya/speak", response_model=MayaSpeakResponse)
async def maya_speak(request: MayaSpeakRequest) -> MayaSpeakResponse:
    start = time.perf_counter()

    history = await session_store.get_history(request.session_id)
    messages = build_messages(history, request.user_text)

    llm_payload = LlmGenerateRequest(
        session_id=request.session_id,
        messages=messages,
        max_new_tokens=settings.max_new_tokens,
        temperature=settings.temperature,
    )

    llm_start = time.perf_counter()
    llm_json = await _post_json(f"{settings.llm_runtime_url}/v1/generate", llm_payload.model_dump())
    llm_elapsed_ms = int((time.perf_counter() - llm_start) * 1000)
    llm_response = LlmGenerateResponse.model_validate(llm_json)

    max_audio_length_ms = request.max_audio_length_ms or settings.max_audio_length_ms
    csm_payload = CsmSynthesizeRequest(
        session_id=request.session_id,
        text=llm_response.text,
        style=request.style,
        max_audio_length_ms=max_audio_length_ms,
    )

    csm_start = time.perf_counter()
    csm_json = await _post_json(f"{settings.csm_runtime_url}/v1/synthesize", csm_payload.model_dump())
    csm_elapsed_ms = int((time.perf_counter() - csm_start) * 1000)
    csm_response = CsmSynthesizeResponse.model_validate(csm_json)

    await session_store.append_turn(
        session_id=request.session_id,
        user_text=request.user_text,
        assistant_text=llm_response.text,
    )

    total_elapsed_ms = int((time.perf_counter() - start) * 1000)
    csm_ttfb_ms = int(csm_response.metrics.get("ttfb_ms", csm_elapsed_ms))

    logger.info(
        "request_ok session=%s user_chars=%d assistant_chars=%d total_ms=%d",
        request.session_id,
        len(request.user_text),
        len(llm_response.text),
        total_elapsed_ms,
    )

    return MayaSpeakResponse(
        assistant_text=llm_response.text,
        audio_wav_base64=csm_response.audio_wav_base64,
        metrics=MayaMetrics(
            ttfb_ms=llm_elapsed_ms + csm_ttfb_ms,
            total_ms=total_elapsed_ms,
            llm_ms=llm_elapsed_ms,
            csm_ms=csm_elapsed_ms,
        ),
    )


@app.post("/v1/maya/reset")
async def maya_reset(request: MayaResetRequest) -> dict:
    await session_store.reset(request.session_id)

    csm_reset_ok = False
    try:
        csm_response_json = await _post_json(
            f"{settings.csm_runtime_url}/v1/session/{request.session_id}/reset",
            {},
        )
        parsed = CsmResetResponse.model_validate(csm_response_json)
        csm_reset_ok = parsed.reset
    except HTTPException:
        csm_reset_ok = False

    logger.info("session_reset session=%s csm_reset_ok=%s", request.session_id, csm_reset_ok)
    return {"session_id": request.session_id, "reset": True, "csm_reset": csm_reset_ok}
