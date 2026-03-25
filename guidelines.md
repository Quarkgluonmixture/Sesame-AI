# DGX Spark 部署 Sesame「等效 Maya 人格」运行手册（Docker Compose）

## 1. 目标与范围

目标（v1）：在 DGX Spark 上提供单机单会话可用服务，链路为：

- `文本输入 -> 本地 LLM 生成 Maya 风格文本 -> CSM 语音输出`

固定约束：

- 仅本机暴露（`127.0.0.1`）
- 外网可访问（用于拉取受限模型）
- 英文优先
- 可用性优先

说明：截至 **2026-03-25**，公开渠道可部署的 Sesame 语音模型基线为 `sesame/csm-1b`。本项目使用「公开模型 + 人格层」实现等效 Maya 风格，不宣称部署专有私有权重。

## 2. 组件与接口

服务拓扑：

- `orchestrator`（端口 `8000`）
- `llm-runtime`（端口 `8001`，内部调用）
- `csm-runtime`（端口 `8002`，内部调用）

对外 API：

- `POST /v1/maya/speak`
- `POST /v1/maya/reset`
- `GET /healthz`
- `GET /readyz`

`POST /v1/maya/speak` 请求：

```json
{
  "session_id": "demo-001",
  "user_text": "Hi Maya, can you help me plan my afternoon?",
  "style": "maya_public_demo",
  "max_audio_length_ms": 10000
}
```

`POST /v1/maya/speak` 响应：

```json
{
  "assistant_text": "...",
  "audio_wav_base64": "UklGR...",
  "metrics": {
    "ttfb_ms": 4312,
    "total_ms": 6710,
    "llm_ms": 1430,
    "csm_ms": 5280
  }
}
```

## 3. 前置检查（环境）

执行：

```bash
bash scripts/check_env.sh
```

要求：

- `docker` 与 `docker compose` 可用
- `nvidia-smi` 在宿主机可用
- 容器内 GPU 可见（`docker run --gpus=all ... nvidia-smi`）
- 你已具备并已接受受限模型许可：
  - `meta-llama/Llama-3.2-3B-Instruct`
  - `sesame/csm-1b`

## 4. 启动步骤

1. 准备环境变量

```bash
cp .env.example .env
# 编辑 .env，至少设置 HF_TOKEN
# 若 8000 端口已被占用，设置 HOST_ORCHESTRATOR_PORT=18000
```

2. 启动

```bash
docker compose build
docker compose up -d
```

3. 查看日志

```bash
docker compose logs -f llm-runtime
docker compose logs -f csm-runtime
docker compose logs -f orchestrator
```

4. 就绪检查

```bash
curl -s http://127.0.0.1:${HOST_ORCHESTRATOR_PORT:-8000}/healthz | jq
curl -s http://127.0.0.1:${HOST_ORCHESTRATOR_PORT:-8000}/readyz | jq
```

## 5. 验收（可用性与功能）

### 5.1 自动化烟测

```bash
python3 scripts/smoke_test.py --host http://127.0.0.1:${HOST_ORCHESTRATOR_PORT:-8000} --session smoke-1
```

通过标准：

- `readyz` 返回 200
- 连续 5 轮 `speak` 成功
- 每轮都有非空 `assistant_text`
- `audio_wav_base64` 可解码且非空音频
- `reset` 成功

### 5.2 指标验收（稳妥档）

目标：

- `TTFB < 8s`
- 10 秒目标语音总时长 `< 25s`
- 连续 30 次请求成功率 `>= 95%`

建议记录：

- `metrics.ttfb_ms`
- `metrics.total_ms`
- `metrics.llm_ms`
- `metrics.csm_ms`

可执行性能探针（30 次）：

```bash
python3 scripts/perf_probe.py --host http://127.0.0.1:${HOST_ORCHESTRATOR_PORT:-8000} --requests 30
```

说明：

- 若容器内 GPU 不可见，服务会自动进入 CPU fallback（LLM: `HuggingFaceTB/SmolLM2-360M-Instruct`，TTS: `facebook/mms-tts-eng`）。
- CPU fallback 可保证功能可用，但通常无法满足 `TTFB < 8s` 的性能档位；先以功能验收为准，GPU 恢复后再做性能验收。

## 6. 故障注入与排查

### 6.1 HF Token 无效/权限不足

现象：`llm-runtime` 或 `csm-runtime` 启动失败，`readyz` 返回 503。

排查：

- `docker compose logs llm-runtime`
- `docker compose logs csm-runtime`
- 确认模型页面许可已接受
- 确认 `.env` 中 `HF_TOKEN` 正确

### 6.2 GPU 不可见

现象：容器内推理极慢或报 CUDA 相关错误。

排查：

- 复跑 `bash scripts/check_env.sh`
- 检查 Docker NVIDIA Runtime
- 验证容器镜像与驱动兼容
- 容器内确认 PyTorch 为 CUDA 版（`torch.version.cuda` 不应为 `None`）
- 若 `nvidia-smi` 可用但 `torch.cuda.is_available()==False`，通常是安装了 CPU 版 torch，需重建镜像并使用 CUDA 版 wheel
- 若 `torch.cuda.is_available()==True` 但推理 OOM，先释放宿主机占用 GPU 的其他进程（例如本机 Ollama/其他 Python 作业）

### 6.3 OOM

现象：服务重启或 500，日志出现显存/内存不足。

缓解：

- 降低 `MAX_NEW_TOKENS`
- 缩短 `MAX_AUDIO_LENGTH_MS`
- 减少会话历史 `MAX_HISTORY_TURNS`
- 单会话运行，避免并发压测

### 6.4 下游服务重启

现象：`orchestrator` 调用 `llm/csm` 临时失败。

处理：

- `orchestrator` 不依赖本地缓存模型，等待下游恢复即可
- 恢复后可继续调用，无需重启 `orchestrator`

## 7. 回滚与恢复

回滚：

```bash
docker compose down
# 恢复到上一个可用镜像/代码版本
docker compose up -d
```

保留项：

- `./models/hf` 模型缓存卷默认保留，避免重复下载

灾难恢复（模型缓存损坏时）：

```bash
docker compose down
rm -rf ./models/hf/*
docker compose up -d
```

## 8. 安全与合规最小实践

- 所有端口仅绑定 `127.0.0.1`
- 不在日志中打印 `HF_TOKEN`
- 默认不打印原始用户文本正文（只记录长度与耗时）
- 若后续开放局域网访问，必须加鉴权、限流、TLS 与审计

## 9. 升级路径（私有 Maya 权重）

当你拿到私有 Maya 权重后：

- 只替换 `csm-runtime` 的模型装载层（模型 ID/加载逻辑）
- `orchestrator` 对外 API 保持不变
- 复跑第 5 节验收标准

## 10. 参考基线（latest 事实锚点）

- https://github.com/SesameAILabs/csm
- https://www.sesame.com/research/crossing_the_uncanny_valley_of_voice
- https://huggingface.co/api/models/sesame/csm-1b
- https://docs.nvidia.com/dgx/dgx-spark-porting-guide/overview.html
- https://docs.nvidia.com/dgx/dgx-spark/release-notes.html
