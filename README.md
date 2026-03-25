# Sesame Maya (DGX Spark, Docker Compose)

Single-node deployment for an equivalent "Maya-style" conversational stack:

- `orchestrator`: public API + session orchestration (`/v1/maya/speak`, `/v1/maya/reset`)
- `llm-runtime`: local Transformer text generation
- `csm-runtime`: Sesame CSM speech synthesis (`sesame/csm-1b`)

## Quick Start

1. Copy `.env` and fill your token:

```bash
cp .env.example .env
# edit .env and set HF_TOKEN
```

2. Validate host and Docker GPU runtime:

```bash
bash scripts/check_env.sh
```

3. Build and start:

```bash
docker compose build
docker compose up -d
```

4. Check readiness:

```bash
curl -s http://127.0.0.1:8000/readyz | jq
```

5. Smoke test:

```bash
python3 scripts/smoke_test.py --host http://127.0.0.1:8000 --session demo
```

6. Optional perf probe (30 sequential requests):

```bash
python3 scripts/perf_probe.py --host http://127.0.0.1:8000 --requests 30
```

## Notes

- This project intentionally binds all ports to `127.0.0.1` only.
- First startup can take a long time due to gated model downloads.
- You need access to both:
  - `meta-llama/Llama-3.2-3B-Instruct`
  - `sesame/csm-1b`
