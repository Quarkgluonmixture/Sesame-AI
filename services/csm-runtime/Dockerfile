FROM nvcr.io/nvidia/cuda:13.0.1-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    ca-certificates \
    git \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CSM reference repo; imports rely on generator.py in repo root.
RUN git clone --depth 1 https://github.com/SesameAILabs/csm.git /opt/csm

COPY services/csm-runtime/requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --no-cache-dir --break-system-packages -r /tmp/requirements.txt \
    # Install CSM runtime dependencies explicitly to avoid ARM64 bitsandbytes resolver failure via moshi.
    && python3 -m pip install --no-cache-dir --break-system-packages \
      --extra-index-url https://download.pytorch.org/whl/cu130 \
      torch==2.11.0+cu130 \
      torchaudio==2.11.0+cu130 \
      torchcodec==0.11.0+cu130 \
      tokenizers==0.21.0 \
      transformers==4.49.0 \
      huggingface_hub==0.28.1 \
      einops==0.8.1 \
      torchtune==0.4.0 \
      torchao==0.9.0 \
      bitsandbytes==0.49.2 \
      git+https://github.com/SesameAILabs/silentcipher@master#egg=silentcipher \
    && python3 -m pip install --no-cache-dir --break-system-packages --no-deps moshi==0.2.2

COPY services/csm-runtime/app /app/app

ENV PYTHONPATH=/opt/csm:/app

CMD ["python3", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8002"]
