import logging
import os
import time
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException, status
from huggingface_hub import login
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from transformers import AutoModelForCausalLM, AutoTokenizer


class Settings(BaseSettings):
    hf_token: str | None = None
    hf_home: str = "/models/hf"
    model_cache_dir: str = "/models/hf"
    llm_model_id: str = "meta-llama/Llama-3.2-3B-Instruct"
    max_new_tokens: int = 220
    temperature: float = 0.7
    llm_torch_dtype: str = "auto"
    llm_device_map: str = "auto"
    allow_fallback_llm: int = 1
    llm_fallback_model_id: str = "HuggingFaceTB/SmolLM2-360M-Instruct"
    cpu_only_max_new_tokens: int = 80

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
os.environ.setdefault("HF_HOME", settings.hf_home)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [llm-runtime] %(message)s",
)
logger = logging.getLogger("llm-runtime")

app = FastAPI(title="Sesame Maya LLM Runtime", version="0.1.0")


class HealthPayload(BaseModel):
    status: Literal["ok"]
    service: str


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class GenerateRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    messages: list[Message] = Field(..., min_length=1)
    max_new_tokens: int | None = Field(default=None, ge=1, le=2048)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class GenerateResponse(BaseModel):
    text: str
    metrics: dict[str, int | float]


MODEL = None
TOKENIZER = None
READY = False
LOAD_ERROR: str | None = None
LOAD_MS = 0
ACTIVE_MODEL_ID = settings.llm_model_id
CUDA_AVAILABLE = torch.cuda.is_available()


def _resolve_dtype(dtype_name: str) -> torch.dtype | str:
    if dtype_name == "auto":
        return "auto"
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping.get(dtype_name, "auto")


def _load_model() -> None:
    global MODEL, TOKENIZER, READY, LOAD_ERROR, LOAD_MS, ACTIVE_MODEL_ID, CUDA_AVAILABLE

    start = time.perf_counter()
    dtype = _resolve_dtype(settings.llm_torch_dtype)
    CUDA_AVAILABLE = torch.cuda.is_available()

    def _load_model_for(model_id: str):
        TOKENIZER = AutoTokenizer.from_pretrained(
            model_id,
            token=settings.hf_token,
            cache_dir=settings.model_cache_dir,
        )
        MODEL = AutoModelForCausalLM.from_pretrained(
            model_id,
            token=settings.hf_token,
            cache_dir=settings.model_cache_dir,
            torch_dtype=dtype,
            device_map=settings.llm_device_map,
        )
        MODEL.eval()
        if TOKENIZER.pad_token is None:
            TOKENIZER.pad_token = TOKENIZER.eos_token
        return TOKENIZER, MODEL

    try:
        if settings.hf_token:
            login(token=settings.hf_token, add_to_git_credential=False)

        try:
            TOKENIZER, MODEL = _load_model_for(settings.llm_model_id)
            ACTIVE_MODEL_ID = settings.llm_model_id
        except Exception as primary_exc:  # noqa: BLE001
            if not settings.allow_fallback_llm:
                raise
            logger.warning(
                "primary_model_load_failed using_fallback primary=%s fallback=%s err=%s",
                settings.llm_model_id,
                settings.llm_fallback_model_id,
                primary_exc,
            )
            TOKENIZER, MODEL = _load_model_for(settings.llm_fallback_model_id)
            ACTIVE_MODEL_ID = settings.llm_fallback_model_id

        READY = True
        LOAD_ERROR = None
        LOAD_MS = int((time.perf_counter() - start) * 1000)
        logger.info(
            "model_ready model_id=%s load_ms=%d cuda_available=%s",
            ACTIVE_MODEL_ID,
            LOAD_MS,
            CUDA_AVAILABLE,
        )
    except Exception as exc:  # noqa: BLE001
        READY = False
        LOAD_ERROR = str(exc)
        logger.exception("model_load_failed")


@app.on_event("startup")
def startup_event() -> None:
    _load_model()


@app.get("/healthz", response_model=HealthPayload)
def healthz() -> HealthPayload:
    return HealthPayload(status="ok", service="llm-runtime")


@app.get("/readyz")
def readyz() -> dict:
    if not READY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"service": "llm-runtime", "ready": False, "error": LOAD_ERROR},
        )
    return {"service": "llm-runtime", "ready": True, "model_id": ACTIVE_MODEL_ID, "load_ms": LOAD_MS}


@app.post("/v1/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest) -> GenerateResponse:
    if not READY or MODEL is None or TOKENIZER is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"service": "llm-runtime", "ready": False, "error": LOAD_ERROR},
        )

    max_new_tokens = request.max_new_tokens or settings.max_new_tokens
    if not CUDA_AVAILABLE:
        max_new_tokens = min(max_new_tokens, settings.cpu_only_max_new_tokens)
    temperature = request.temperature if request.temperature is not None else settings.temperature

    messages = [m.model_dump() for m in request.messages]

    try:
        if hasattr(TOKENIZER, "apply_chat_template"):
            encoded = TOKENIZER.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
                tokenize=True,
            )
            input_ids = encoded
            attention_mask = torch.ones_like(input_ids)
        else:
            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
            encoded_inputs = TOKENIZER(prompt, return_tensors="pt")
            input_ids = encoded_inputs.input_ids
            attention_mask = encoded_inputs.get("attention_mask")

        first_device = next(MODEL.parameters()).device
        input_ids = input_ids.to(first_device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(first_device)

        gen_start = time.perf_counter()
        with torch.inference_mode():
            outputs = MODEL.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-6),
                top_p=0.95,
                pad_token_id=TOKENIZER.eos_token_id,
            )
        generate_ms = int((time.perf_counter() - gen_start) * 1000)

        new_tokens = outputs[0][input_ids.shape[-1] :]
        text = TOKENIZER.decode(new_tokens, skip_special_tokens=True).strip()

        if not text:
            text = "I am here with you. Could you share a bit more so I can help thoughtfully?"

        logger.info(
            "generate_ok session=%s input_tokens=%d output_tokens=%d generate_ms=%d",
            request.session_id,
            int(input_ids.shape[-1]),
            int(new_tokens.shape[-1]),
            generate_ms,
        )

        return GenerateResponse(
            text=text,
            metrics={
                "load_ms": LOAD_MS,
                "generate_ms": generate_ms,
                "input_tokens": int(input_ids.shape[-1]),
                "output_tokens": int(new_tokens.shape[-1]),
            },
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("generate_failed session=%s", request.session_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"generation failed: {exc}",
        ) from exc
